# ======================================================================
# src/ga.py  -  Genetic Algorithm (seleksi fitur)
# BAGIAN 6 (ditulis oleh Sel 12)
# Kromosom = 12 bit (1 = fitur dipakai).  Fitness memakai data VALIDATION.
# ======================================================================
import time

import numpy as np
import pandas as pd

from .data import FEATURES
from .nn import MLP, metrics_from_probs

GA_DEFAULT = dict(
    pop=20,          # ukuran populasi
    gens=15,         # jumlah generasi  (kriteria berhenti)
    pc=0.8,          # peluang crossover (umumnya 0,6 - 0,95)
    pm=1 / 12,       # peluang mutasi per bit = 1/L  (aturan praktis; L = jumlah fitur)
    elite=1,         # individu terbaik yang disalin langsung
    tour=3,          # ukuran turnamen
    alpha=0.9,       # bobot F1 pada fitness (sisanya untuk bonus fitur sedikit)
    fit_epochs=40, fit_patience=6, batch=64,   # latihan singkat untuk menilai kromosom
    h1=64, h2=32, dropout=0.2,                 # NN penilai (arsitektur sama dengan baseline)
    lr=3e-3,                                   # lr lebih besar supaya 40 epoch sudah cukup terlatih
)


def ga_feature_selection(D, cw, cfg=None, seed=42, feature_names=FEATURES, verbose=True):
    """Mengembalikan dict: best_chromosome, feat_idx, feat_names, fitness, history, n_eval, secs."""
    cfg = {**GA_DEFAULT, **(cfg or {})}
    rng = np.random.default_rng(seed)
    L = len(feature_names)
    cache = {}
    t0 = time.time()

    def fitness(ch):
        """[RUMUS R11]  fitness = alpha * F1_validation + (1 - alpha) * (1 - k / L)
           k = jumlah fitur terpilih ; L = jumlah seluruh fitur."""
        key = tuple(int(g) for g in ch)
        if sum(key) == 0:
            return 0.0, 0.0
        if key not in cache:
            idx = np.where(np.array(key) == 1)[0]
            m = MLP(len(idx), cfg["h1"], cfg["h2"], cfg["dropout"], cfg["lr"], seed=seed)
            m.fit(D["Z_tr"][:, idx], D["y_tr"], D["Z_va"][:, idx], D["y_va"], cw,
                  epochs=cfg["fit_epochs"], batch_size=cfg["batch"], patience=cfg["fit_patience"],
                  seed=seed, track_train=False)
            f1 = metrics_from_probs(D["y_va"], m.predict_proba(D["Z_va"][:, idx]))["f1"]
            cache[key] = (cfg["alpha"] * f1 + (1 - cfg["alpha"]) * (1 - len(idx) / L), f1)
        return cache[key]

    def repair(ch):                       # kromosom tanpa fitur tidak boleh ada
        if ch.sum() == 0:
            ch[rng.integers(L)] = 1
        return ch

    def tournament(pop, fit):
        """[RUMUS R12a]  turnamen: ambil `tour` individu acak, yang fitness-nya tertinggi menang."""
        cand = rng.choice(len(pop), size=cfg["tour"], replace=False)
        return pop[cand[np.argmax(fit[cand])]].copy()

    def crossover(a, b):
        """[RUMUS R12b]  satu titik potong c (1..L-1):  anak1 = a[:c] + b[c:] ;  anak2 = b[:c] + a[c:]"""
        if rng.random() < cfg["pc"]:
            c = int(rng.integers(1, L))
            return np.concatenate([a[:c], b[c:]]), np.concatenate([b[:c], a[c:]])
        return a.copy(), b.copy()

    def mutate(ch):
        """[RUMUS R12c]  tiap bit dibalik (b -> 1-b) dengan peluang pm."""
        flip = rng.random(L) < cfg["pm"]
        ch = np.where(flip, 1 - ch, ch)
        return repair(ch)

    pop = [repair(rng.integers(0, 2, L)) for _ in range(cfg["pop"])]
    best_ch, best_fit, best_f1, hist = None, -1.0, 0.0, []
    for g in range(1, cfg["gens"] + 1):
        fit = np.array([fitness(c)[0] for c in pop])
        i = int(np.argmax(fit))
        if fit[i] > best_fit:
            best_fit, best_ch, best_f1 = float(fit[i]), pop[i].copy(), fitness(pop[i])[1]
        hist.append({"generation": g, "best_fitness": best_fit, "generation_best": float(fit[i]),
                     "mean_fitness": float(fit.mean()), "n_features": int(best_ch.sum()),
                     "best_f1_val": best_f1})
        if verbose:
            print(f"GA gen {g:02d} | fitness terbaik {best_fit:.4f} | rata-rata {fit.mean():.4f} | fitur {int(best_ch.sum())}")
        # elitisme + anak-anak
        order = np.argsort(fit)[::-1]
        nxt = [pop[j].copy() for j in order[:cfg["elite"]]]
        while len(nxt) < cfg["pop"]:
            c1, c2 = crossover(tournament(pop, fit), tournament(pop, fit))
            nxt.append(mutate(c1))
            if len(nxt) < cfg["pop"]:
                nxt.append(mutate(c2))
        pop = nxt
    idx = np.where(best_ch == 1)[0]
    return {"best_chromosome": best_ch.tolist(), "feat_idx": idx.tolist(),
            "feat_names": [feature_names[i] for i in idx], "fitness": best_fit,
            "f1_val": best_f1, "history": pd.DataFrame(hist), "n_eval": len(cache),
            "secs": time.time() - t0, "cfg": cfg}



def ga_alpha_sensitivity(D, cw, alphas=(0.9, 0.95, 1.0), cfg=None, seed=42):
    """Uji sensitivitas bobot fitness: jalankan GA dengan beberapa alpha.
       alpha = 1,0 berarti TANPA bonus fitur sedikit (hanya F1)."""
    rows = []
    for a in alphas:
        r = ga_feature_selection(D, cw, {**(cfg or {}), "alpha": a}, seed, verbose=False)
        rows.append({"alpha": a, "n_fitur": len(r["feat_idx"]), "fitur": ",".join(r["feat_names"]),
                     "fitness": r["fitness"], "f1_val": r["f1_val"], "n_eval": r["n_eval"], "detik": r["secs"]})
    return pd.DataFrame(rows)
