# ======================================================================
# src/pipeline.py  -  merakit empat model, Model E, multi-seed, simpan/muat, prediksi
# BAGIAN 8 (ditulis oleh Sel 17)
# ======================================================================
import copy
import json
import os
import platform
import sys
import time

import numpy as np
import pandas as pd

from .data import (FEATURES, TARGET, STAB, MODEL_KEYS, MODEL_NAMES, MODEL_E_NAME, BASE_PARAMS, PRESETS,
                   VALID_RANGES, clean_data, split_data, compute_class_weights, apply_scaler, validate_inputs)
from .nn import MLP, metrics_from_probs, metrics_from_labels, train_nn
from .ga import ga_feature_selection, ga_alpha_sensitivity
from .pso import pso_tune


def _finish(out, key, idx, params, search_secs):
    D, cw, seed = out["D"], out["cw"], out["seed"]
    m, hist, secs = train_nn(D, idx, params, cw, seed, **out["P"]["final"])
    p_va, p_te = m.predict_proba(D["Z_va"][:, idx]), m.predict_proba(D["Z_te"][:, idx])
    out["models"][key] = {
        "model": m, "feat_idx": list(map(int, idx)), "feat_names": [FEATURES[i] for i in idx],
        "params": params, "hist": hist, "train_secs": secs, "search_secs": search_secs,
        "epochs_run": m.epochs_run, "p_va": p_va, "p_te": p_te,
        "val": metrics_from_probs(D["y_va"], p_va), "test": metrics_from_probs(D["y_te"], p_te)}
    return out["models"][key]


def assemble_experiment(D, cw, seed, preset, ga, pso, ga_pso):
    """Melatih 4 model akhir (A-D) dari hasil GA & PSO yang sudah dicari."""
    all_idx = list(range(len(FEATURES)))
    out = {"seed": seed, "preset": preset, "P": PRESETS[preset], "D": D, "cw": cw, "models": {},
           "ga": ga, "pso": pso, "ga_pso": ga_pso}
    _finish(out, "baseline", all_idx, BASE_PARAMS, 0.0)
    _finish(out, "ga_nn", ga["feat_idx"], BASE_PARAMS, ga["secs"])
    _finish(out, "pso_nn", all_idx, pso["params"], pso["secs"])
    _finish(out, "ga_pso_nn", ga["feat_idx"], ga_pso["params"], ga_pso["secs"])
    return out


def run_experiment(df, seed=42, preset="cepat", verbose=True):
    """Menjalankan SEMUA tahap untuk satu seed: split -> GA -> PSO -> GA+PSO -> 4 model akhir."""
    P = PRESETS[preset]
    D = split_data(df, seed)
    cw = compute_class_weights(D["y_tr"])
    all_idx = list(range(len(FEATURES)))
    ga = ga_feature_selection(D, cw, P["ga"], seed, verbose=verbose)
    pso = pso_tune(D, all_idx, cw, P["pso"], seed, verbose, label="PSO")
    ga_pso = pso_tune(D, ga["feat_idx"], cw, P["pso"], seed, verbose, label="GA+PSO")
    return assemble_experiment(D, cw, seed, preset, ga, pso, ga_pso)
# ======================================================================
# MODEL E, EFEK AMBANG, PROFIL DAYA  (BAGIAN 9B, ditulis oleh Sel 25)
# Model E = Model D (GA + PSO + NN) + Fuzzy 4 kategori
# ======================================================================
from .fuzzy import apply_fuzzy_E, fit_fuzzy_E, choose_threshold, tau_mean_of


def decision_stage(out, purity=0.995):
    """Lapisan fuzzy (Model E): semua titik ditentukan dari VALIDATION, lalu dipakai ke validation dan test."""
    D = out["D"]
    P_va = np.column_stack([out["models"][k]["p_va"] for k in MODEL_KEYS])
    P_te = np.column_stack([out["models"][k]["p_te"] for k in MODEL_KEYS])
    tau_va, tau_te, tau_tr = tau_mean_of(D["X_va"]), tau_mean_of(D["X_te"]), tau_mean_of(D["X_tr"])
    layer = fit_fuzzy_E(D["y_va"], P_va, tau_va, tau_tr, purity)
    return layer, apply_fuzzy_E(P_va, tau_va, layer), apply_fuzzy_E(P_te, tau_te, layer)


def evaluate_E(y, res):
    """Metrik Model E. Karena keluarannya 4 kategori, ada tiga cara membaca Alert:
         Alert = tidak stabil (hati-hati), Alert = stabil, atau Alert dikecualikan (dilaporkan coverage-nya)."""
    y = np.asarray(y)
    cat, score = res["category"], res["risk_score"] / 100.0
    rows = [{"varian": "Alert = tidak stabil", "coverage": 1.0,
             **metrics_from_labels(y, res["pred_alert_unstable"], score)},
            {"varian": "Alert = stabil", "coverage": 1.0,
             **metrics_from_labels(y, res["pred_alert_stable"], score)}]
    m = cat != "Alert"
    rows.append({"varian": "Alert dikecualikan", "coverage": float(m.mean()),
                 **metrics_from_labels(y[m], res["pred_alert_stable"][m], score[m])})
    return pd.DataFrame(rows)


def threshold_effect(out, beta=2.0):
    """Efek ambang: tiap model dinilai pada t = 0,5 dan pada t* (dipilih di VALIDATION), hasil di TEST."""
    D, rows = out["D"], []
    for k in MODEL_KEYS:
        m = out["models"][k]
        t_star, _ = choose_threshold(D["y_va"], m["p_va"], beta)
        for modus, t in (("t=0.5", 0.5), ("t*", t_star)):
            rows.append({"model_key": k, "model": MODEL_NAMES[k], "threshold_mode": modus, "threshold": t,
                         "n_features": len(m["feat_idx"]), "search_secs": m["search_secs"],
                         "train_secs": m["train_secs"], "epochs_run": m["epochs_run"],
                         **metrics_from_probs(D["y_te"], m["p_te"], t)})
    return pd.DataFrame(rows)


# ------------------------------------------------ profil daya
TERCILE_LABELS = ["rendah", "sedang", "tinggi"]


def unstable_by_tercile(df):
    """[RUMUS R21]  % unstable per rentang = (jumlah baris unstable di rentang) / (jumlah baris di rentang) x 100
       Rentang = tiga kelompok sama besar (tercile) untuk: daya produksi p1, rata-rata tau, rata-rata g."""
    u = (df[TARGET] == "unstable").astype(float)
    faktor = {"Daya produksi (p1)": df["p1"],
              "Waktu reaksi rata-rata (tau)": df[["tau1", "tau2", "tau3", "tau4"]].mean(axis=1),
              "Elastisitas harga rata-rata (g)": df[["g1", "g2", "g3", "g4"]].mean(axis=1)}
    rows = []
    for nama, v in faktor.items():
        band = pd.qcut(v, 3, labels=TERCILE_LABELS)
        for lab in TERCILE_LABELS:
            m = (band == lab).to_numpy()
            rows.append({"faktor": nama, "rentang": lab, "batas_bawah": float(v[m].min()),
                         "batas_atas": float(v[m].max()), "jumlah": int(m.sum()),
                         "persen_unstable": float(u[m].mean() * 100)})
    return pd.DataFrame(rows)


def power_profile(values, df, tab=None):
    """Profil daya satu kondisi jaringan.
       [RUMUS R20]  konsumsi_i = -p_i (dibuat positif) ;  total_konsumsi = konsumsi_2 + konsumsi_3 + konsumsi_4
                    neraca = p1 - total_konsumsi (harus 0) ;  porsi_i = konsumsi_i / p1
       tab = hasil unstable_by_tercile(df) bila sudah dihitung (hemat waktu)."""
    v = dict(values)
    if "p1" not in v:
        v["p1"] = -(v["p2"] + v["p3"] + v["p4"])
    konsumsi = {k: -float(v[k]) for k in ("p2", "p3", "p4")}
    total, produksi = sum(konsumsi.values()), float(v["p1"])
    terbesar = max(konsumsi, key=konsumsi.get)
    edges = df["p1"].quantile([1 / 3, 2 / 3]).to_numpy()
    band = TERCILE_LABELS[int(np.searchsorted(edges, produksi, side="left"))]
    tab = unstable_by_tercile(df) if tab is None else tab
    rate = float(tab[(tab["faktor"] == "Daya produksi (p1)") & (tab["rentang"] == band)]["persen_unstable"].iloc[0])
    return {"produksi": produksi, "konsumsi": konsumsi, "total_konsumsi": total,
            "neraca": produksi - total, "porsi": {k: c / produksi for k, c in konsumsi.items()},
            "konsumen_terbesar": terbesar, "porsi_terbesar": konsumsi[terbesar] / produksi,
            "rentang_produksi": band, "persen_unstable_rentang": rate,
            "persen_unstable_semua": float((df[TARGET] == "unstable").mean() * 100)}


def prediction_table(y, stab, models_p, res, X=None):
    """Tabel hasil klasifikasi Model E + probabilitas tiap model + (bila X diberikan) angka daya p1..p4."""
    t = {"y": y, "stab": stab}
    for k in MODEL_KEYS:
        t["p_" + k] = models_p[k]
    t.update({"p_mean": res["p_mean"], "uncertainty": res["uncertainty"], "tau_mean": res["tau_mean"],
              "risk_score": res["risk_score"], "category": res["category"],
              "pred_alert_unstable": res["pred_alert_unstable"], "pred_alert_stable": res["pred_alert_stable"]})
    t = pd.DataFrame(t)
    if X is not None:
        X = np.asarray(X, float)
        for nama in ("p1", "p2", "p3", "p4"):
            t[nama] = X[:, FEATURES.index(nama)]
        t["total_konsumsi"] = -(t["p2"] + t["p3"] + t["p4"])
        t["porsi_terbesar"] = np.maximum.reduce([-t["p2"], -t["p3"], -t["p4"]]) / t["p1"]
    return t
# ======================================================================
# MULTI-SEED, SIMPAN & MUAT HASIL, PREDIKSI, WHAT-IF  (BAGIAN 10-11, ditulis oleh Sel 28)
# ======================================================================
from .fuzzy import fuzzy_rule_table, fuzzy_rule_coverage, fuzzy_extreme_scenarios, fuzzy_monotonic_check

METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc", "fn", "fp"]
LOWER_IS_BETTER = {"fn", "fp"}


def seed_table(out, layer, res_te):
    """Semua baris hasil satu seed: A-D pada t=0,5 dan t*, serta tiga varian Model E (data TEST)."""
    rows = []
    for r in threshold_effect(out).to_dict("records"):
        rows.append({"model": r["model"], "threshold_mode": r["threshold_mode"], "threshold": r["threshold"],
                     "n_features": r["n_features"], "coverage": 1.0, "search_secs": r["search_secs"],
                     "train_secs": r["train_secs"], "epochs_run": r["epochs_run"],
                     **{m: r[m] for m in METRICS}})
    d = out["models"]["ga_pso_nn"]
    for r in evaluate_E(out["D"]["y_te"], res_te).to_dict("records"):
        rows.append({"model": MODEL_E_NAME, "threshold_mode": "fuzzy: " + r["varian"], "threshold": np.nan,
                     "n_features": len(d["feat_idx"]), "coverage": r["coverage"],
                     "search_secs": d["search_secs"], "train_secs": d["train_secs"], "epochs_run": d["epochs_run"],
                     **{m: r[m] for m in METRICS}})
    return rows


def seed_details(out):
    """Catatan pencarian GA dan PSO untuk satu seed (riwayat, fitur, hyperparameter, evaluasi, waktu)."""
    s = out["seed"]
    ga, pso, gp = out["ga"], out["pso"], out["ga_pso"]
    search = [{"seed": s, "metode": "GA", "fitness": ga["fitness"], "n_eval": ga["n_eval"], "detik": ga["secs"],
               "fitur": ",".join(ga["feat_names"]), "kromosom": "".join(map(str, ga["best_chromosome"])),
               "h1": np.nan, "h2": np.nan, "lr": np.nan, "dropout": np.nan}]
    for nama, r in (("PSO (12 fitur)", pso), ("PSO (fitur GA)", gp)):
        search.append({"seed": s, "metode": nama, "fitness": r["fitness"], "n_eval": r["n_eval"], "detik": r["secs"],
                       "fitur": "", "kromosom": "", **r["params"]})
    tag = lambda df, **k: df.assign(seed=s, **k)
    return {"search": pd.DataFrame(search),
            "ga_history": tag(ga["history"]),
            "pso_history": pd.concat([tag(pso["history"], metode="PSO (12 fitur)"),
                                      tag(gp["history"], metode="PSO (fitur GA)")], ignore_index=True)}


def multi_seed(df, preset="cepat", seeds=None, verbose=False, reuse=None):
    """Ulangi SELURUH pipeline (split, GA, PSO, pelatihan, fuzzy) untuk beberapa seed.
       reuse = {seed: hasil_run_experiment} untuk seed yang sudah dijalankan (hemat waktu).
       Mengembalikan (tabel_hasil, detail) ; detail memuat riwayat GA/PSO, fitur, hyperparameter, waktu per seed."""
    rows, det = [], {"search": [], "ga_history": [], "pso_history": []}
    for s in (seeds or PRESETS[preset]["seeds"]):
        out = (reuse or {}).get(s) or run_experiment(df, s, preset, verbose=verbose)
        layer, _, res_te = decision_stage(out)
        for r in seed_table(out, layer, res_te):
            rows.append({"seed": s, **r})
        for k, v in seed_details(out).items():
            det[k].append(v)
        print(f"seed {s} selesai | fitur GA: {out['ga']['feat_names']}")
    return pd.DataFrame(rows), {k: pd.concat(v, ignore_index=True) for k, v in det.items()}


def summarize_multiseed(ms):
    """Ringkasan best / mean / std per model dan metrik. 'best' = nilai terbaik di antara seed
       (maksimum, kecuali fn dan fp: minimum)."""
    rows = []
    for (model, mode), g in ms.groupby(["model", "threshold_mode"], sort=False):
        for m in METRICS:
            v = g[m].astype(float)
            rows.append({"model": model, "threshold_mode": mode, "metric": m,
                         "best": v.min() if m in LOWER_IS_BETTER else v.max(), "mean": v.mean(),
                         "std": v.std(ddof=1) if len(v) > 1 else 0.0, "n_seed": len(v)})
    return pd.DataFrame(rows)


def feature_frequency(details):
    """Berapa kali tiap fitur terpilih GA di seluruh seed."""
    f = details["search"]
    f = f[f["metode"] == "GA"]
    cnt = {n: 0 for n in FEATURES}
    for s in f["fitur"]:
        for n in str(s).split(","):
            if n in cnt:
                cnt[n] += 1
    return pd.DataFrame({"fitur": list(cnt), "dipilih": list(cnt.values()), "dari_seed": len(f)})


# ------------------------------------------------------- simpan & muat
def _jsonable(o):
    if hasattr(o, "item"):
        return o.item()
    if hasattr(o, "tolist"):
        return o.tolist()
    return str(o)


def save_bundle(out_dir, out, layer, res_va, res_te, df_clean, cleaning_report,
                ms=None, details=None, extra_tables=None):
    """Simpan semua hasil ke out_dir (dipakai dashboard)."""
    os.makedirs(os.path.join(out_dir, "models"), exist_ok=True)
    D = out["D"]
    csv = lambda df, name: df.to_csv(os.path.join(out_dir, name), index=False)
    rows = []
    for k in MODEL_KEYS:
        r = out["models"][k]
        r["model"].save(os.path.join(out_dir, "models", k + ".npz"),
                        extra={"feat_idx": r["feat_idx"], "feat_names": r["feat_names"], "params": r["params"]})
        csv(r["hist"], f"history_{k}.csv")
        for split in ("val", "test"):
            rows.append({"model_key": k, "model": MODEL_NAMES[k], "split": split,
                         "n_features": len(r["feat_idx"]), "search_secs": r["search_secs"],
                         "train_secs": r["train_secs"], "epochs_run": r["epochs_run"], **r[split]})
    csv(pd.DataFrame(rows), "metrics.csv")
    te_eff = threshold_effect(out)
    csv(te_eff, "threshold_effect.csv")
    csv(pd.concat([evaluate_E(D["y_va"], res_va).assign(split="val"),
                   evaluate_E(D["y_te"], res_te).assign(split="test")]), "metrics_E.csv")
    csv(fuzzy_rule_table(layer), "fuzzy_rules.csv")
    csv(fuzzy_rule_coverage(), "fuzzy_coverage.csv")
    csv(fuzzy_extreme_scenarios(layer), "fuzzy_extreme.csv")
    csv(fuzzy_monotonic_check(layer), "fuzzy_monotonic.csv")
    csv(out["ga"]["history"], "ga_history.csv")
    csv(out["pso"]["history"], "pso_history.csv")
    csv(out["ga_pso"]["history"], "ga_pso_history.csv")

    pv = {k: out["models"][k]["p_va"] for k in MODEL_KEYS}
    pt = {k: out["models"][k]["p_te"] for k in MODEL_KEYS}
    csv(prediction_table(D["y_va"], D["stab_va"], pv, res_va, D["X_va"]), "val_predictions.csv")
    csv(prediction_table(D["y_te"], D["stab_te"], pt, res_te, D["X_te"]), "test_predictions.csv")
    csv(df_clean, "cleaned_data.csv")
    csv(cleaning_report, "cleaning_report.csv")
    if ms is not None:
        csv(ms, "multiseed.csv")
        csv(summarize_multiseed(ms), "multiseed_summary.csv")
    if details is not None:
        csv(details["search"], "search_per_seed.csv")
        csv(details["ga_history"], "ga_history_per_seed.csv")
        csv(details["pso_history"], "pso_history_per_seed.csv")
        csv(feature_frequency(details), "feature_frequency.csv")
    for nama, tbl in (extra_tables or {}).items():
        csv(tbl, nama + ".csv")

    t_star = {r["model_key"]: r["threshold"] for r in te_eff.to_dict("records") if r["threshold_mode"] == "t*"}
    cfg = {"features": FEATURES, "scaler": D["scaler"], "class_weights": out["cw"], "seed": out["seed"],
           "preset": out["preset"], "seeds": sorted(set(ms["seed"])) if ms is not None else [out["seed"]],
           "model_keys": MODEL_KEYS, "model_names": MODEL_NAMES, "model_e_name": MODEL_E_NAME,
           "layer": layer, "t_star": t_star,
           "split": {"train": len(D["y_tr"]), "val": len(D["y_va"]), "test": len(D["y_te"])},
           "ga": {k: out["ga"][k] for k in ("best_chromosome", "feat_names", "fitness", "f1_val", "n_eval", "secs", "cfg")},
           "pso": {k: out["pso"][k] for k in ("params", "fitness", "n_eval", "secs", "cfg")},
           "ga_pso": {k: out["ga_pso"][k] for k in ("params", "fitness", "n_eval", "secs", "cfg")},
           "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__}}
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, default=_jsonable)


def load_bundle(out_dir):
    """Muat hasil yang disimpan save_bundle (dipakai dashboard). File opsional -> None bila tidak ada."""
    def rd(n, wajib=True):
        p = os.path.join(out_dir, n + ".csv")
        if not os.path.exists(p):
            if wajib:
                raise FileNotFoundError(p)
            return None
        return pd.read_csv(p)

    with open(os.path.join(out_dir, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    B = {"config": cfg, "models": {}}
    for k in cfg["model_keys"]:
        B["models"][k] = MLP.load(os.path.join(out_dir, "models", k + ".npz"))
        B["hist_" + k] = rd(f"history_{k}")
    for n in ("metrics", "threshold_effect", "metrics_E", "fuzzy_rules", "fuzzy_coverage", "fuzzy_extreme", "fuzzy_monotonic",
              "ga_history", "pso_history", "ga_pso_history", "val_predictions", "test_predictions",
              "cleaned_data", "cleaning_report"):
        B[n] = rd(n)
    for n in ("multiseed", "multiseed_summary", "search_per_seed", "ga_history_per_seed",
              "pso_history_per_seed", "feature_frequency", "ga_alpha_sensitivity"):
        B[n] = rd(n, wajib=False)
    return B


# ------------------------------------------------------- prediksi
KEPUTUSAN = {"Secure": "Stabil", "Alert": "Perlu dicek", "Unstable": "Tidak stabil", "Critical": "Tidak stabil"}


def predict_batch(bundle, df_in):
    """Prediksi banyak baris (CSV): validasi input -> probabilitas 4 model -> fuzzy 4 kategori.
       Baris yang tidak valid tidak diprediksi dan diberi alasan."""
    cfg = bundle["config"]
    X, ok, alasan = validate_inputs(df_in)
    kolom = [f"p_{k}" for k in cfg["model_keys"]]
    hasil = pd.DataFrame(index=X.index)
    hasil["valid"] = ok.values
    hasil["alasan"] = alasan.values
    for c in kolom + ["p_mean", "uncertainty", "tau_mean", "risk_score"]:
        hasil[c] = np.nan
    hasil["category"] = ""
    hasil["keputusan"] = "Input tidak valid"
    if ok.any():
        Xv = X[ok.values].to_numpy(float)
        Z = apply_scaler(Xv, cfg["scaler"])
        P = np.column_stack([bundle["models"][k][0].predict_proba(Z[:, bundle["models"][k][1]["feat_idx"]])
                             for k in cfg["model_keys"]])
        res = apply_fuzzy_E(P, tau_mean_of(Xv), cfg["layer"])
        idx = hasil.index[ok.values]
        for j, c in enumerate(kolom):
            hasil.loc[idx, c] = P[:, j]
        for c in ("p_mean", "uncertainty", "tau_mean", "risk_score"):
            hasil.loc[idx, c] = res[c]
        hasil.loc[idx, "category"] = res["category"]
        hasil.loc[idx, "keputusan"] = [KEPUTUSAN[c] for c in res["category"]]
    return pd.concat([X.reset_index(drop=True).set_axis(hasil.index), hasil], axis=1)


def predict_row(bundle, values):
    """Prediksi satu kondisi jaringan. values = dict fitur (p1 otomatis = -(p2+p3+p4) bila tidak diisi).
       Mengembalikan (probabilitas_tiap_model, hasil_fuzzy)."""
    r = predict_batch(bundle, pd.DataFrame([dict(values)])).iloc[0]
    keys = bundle["config"]["model_keys"]
    probs = {k: float(r[f"p_{k}"]) for k in keys}
    res = {"valid": bool(r["valid"]), "alasan": r["alasan"], "p_mean": float(r["p_mean"]),
           "uncertainty": float(r["uncertainty"]), "tau_mean": float(r["tau_mean"]),
           "risk_score": float(r["risk_score"]), "category": str(r["category"]), "keputusan": r["keputusan"]}
    return probs, res


def whatif_sweep(bundle, base, param, grid):
    """Simulasi what-if: ubah satu parameter (param) sepanjang `grid`, parameter lain tetap (base)."""
    rows = []
    for g in grid:
        v = {k: x for k, x in base.items() if k != "p1"}
        v[param] = float(g)
        rows.append(v)
    r = predict_batch(bundle, pd.DataFrame(rows))
    r.insert(0, "nilai_param", list(grid))
    return r


def run_all(data_path, mode="cepat", out_dir="artifacts", seeds=None, verbose=True, extras=True):
    """Menjalankan SELURUH pipeline tanpa Colab (dipakai train.py)."""
    raw = pd.read_csv(data_path)
    df, laporan = clean_data(raw)
    P = PRESETS[mode]
    seeds = list(seeds or P["seeds"])
    out = run_experiment(df, seeds[0], mode, verbose=verbose)
    layer, res_va, res_te = decision_stage(out)
    ms, det = multi_seed(df, mode, seeds, reuse={seeds[0]: out})
    extra = {}
    if extras:
        extra["ga_alpha_sensitivity"] = ga_alpha_sensitivity(out["D"], out["cw"], cfg=P["ga"], seed=seeds[0])
    save_bundle(out_dir, out, layer, res_va, res_te, df, laporan, ms, det, extra)
    return out, layer
