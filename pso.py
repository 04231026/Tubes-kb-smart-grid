# ======================================================================
# src/pso.py  -  Particle Swarm Optimization (hyperparameter)
# BAGIAN 7 (ditulis oleh Sel 15)
# 1 partikel = 1 kandidat [neuron1, neuron2, log10(learning rate), dropout]
# ======================================================================
import time

import numpy as np
import pandas as pd

from .nn import MLP, metrics_from_probs

PSO_BOUNDS = {                       # batas pencarian (ambang parameter)
    "h1": (16, 128),                 # neuron lapisan 1  (kelipatan 8)
    "h2": (8, 64),                   # neuron lapisan 2  (kelipatan 8)
    "log_lr": (-4.0, -2.0),          # learning rate 0,0001 .. 0,01 dicari dalam skala log10
    "dropout": (0.0, 0.5),
}
PSO_DEFAULT = dict(
    n_particles=12, iters=12,
    w=0.7298, c1=1.49618, c2=1.49618,      # koefisien konstriksi Clerc (nilai standar PSO)
    vmax_frac=0.2,                         # kecepatan maksimum = 20% lebar rentang
    fit_epochs=60, fit_patience=8, batch=64,
)


def decode_particle(x):
    """[RUMUS R14]  posisi kontinu -> parameter NN:
         neuron = round(x/8)*8 (dibatasi rentang) ;  learning_rate = 10^x ;  dropout = x (dibatasi)."""
    b = PSO_BOUNDS
    return {"h1": int(np.clip(round(x[0] / 8) * 8, *b["h1"])),
            "h2": int(np.clip(round(x[1] / 8) * 8, *b["h2"])),
            "lr": float(10 ** np.clip(x[2], *b["log_lr"])),
            "dropout": float(np.clip(x[3], *b["dropout"]))}


def pso_tune(D, feat_idx, cw, cfg=None, seed=42, verbose=True, label="PSO"):
    """Mencari hyperparameter terbaik untuk fitur feat_idx. Fitness = F1 pada VALIDATION."""
    cfg = {**PSO_DEFAULT, **(cfg or {})}
    rng = np.random.default_rng(seed)
    lb = np.array([PSO_BOUNDS[k][0] for k in ("h1", "h2", "log_lr", "dropout")], float)
    ub = np.array([PSO_BOUNDS[k][1] for k in ("h1", "h2", "log_lr", "dropout")], float)
    vmax = cfg["vmax_frac"] * (ub - lb)
    n, dim = cfg["n_particles"], 4
    cache = {}
    t0 = time.time()

    def fitness(x):
        p = decode_particle(x)
        key = (p["h1"], p["h2"], round(p["lr"], 7), round(p["dropout"], 4))
        if key not in cache:
            m = MLP(len(feat_idx), p["h1"], p["h2"], p["dropout"], p["lr"], seed=seed)
            m.fit(D["Z_tr"][:, feat_idx], D["y_tr"], D["Z_va"][:, feat_idx], D["y_va"], cw,
                  epochs=cfg["fit_epochs"], batch_size=cfg["batch"], patience=cfg["fit_patience"],
                  seed=seed, track_train=False)
            cache[key] = metrics_from_probs(D["y_va"], m.predict_proba(D["Z_va"][:, feat_idx]))["f1"]
        return cache[key]

    x = rng.uniform(lb, ub, (n, dim))
    v = np.zeros((n, dim))                          # partikel mulai diam
    pbest = x.copy()
    pbest_f = np.array([fitness(xi) for xi in x])   # pbest = posisi terbaik tiap partikel
    g = int(np.argmax(pbest_f))
    gbest, gbest_f = pbest[g].copy(), float(pbest_f[g])   # gbest = terbaik seluruh kawanan
    hist = []
    for it in range(1, cfg["iters"] + 1):
        for i in range(n):
            r1, r2 = rng.random(dim), rng.random(dim)
            # [RUMUS R13a]  kecepatan:  v = w*v + c1*r1*(pbest - x) + c2*r2*(gbest - x)
            v[i] = cfg["w"] * v[i] + cfg["c1"] * r1 * (pbest[i] - x[i]) + cfg["c2"] * r2 * (gbest - x[i])
            v[i] = np.clip(v[i], -vmax, vmax)        # batasi kecepatan
            # [RUMUS R13b]  posisi:    x = x + v   (lalu dipotong ke batas pencarian)
            x[i] = np.clip(x[i] + v[i], lb, ub)
            f = fitness(x[i])
            if f > pbest_f[i]:
                pbest[i], pbest_f[i] = x[i].copy(), f
                if f > gbest_f:
                    gbest, gbest_f = x[i].copy(), float(f)
        hist.append({"iteration": it, "gbest_fitness": gbest_f, "mean_pbest": float(pbest_f.mean()),
                     **decode_particle(gbest)})
        if verbose:
            print(f"{label} iter {it:02d} | gbest F1(val) {gbest_f:.4f} | {decode_particle(gbest)}")
    return {"params": decode_particle(gbest), "fitness": gbest_f, "history": pd.DataFrame(hist),
            "n_eval": len(cache), "secs": time.time() - t0, "cfg": cfg}
