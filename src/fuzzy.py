# ======================================================================
# src/fuzzy.py  -  Ambang batas (dari data VALIDATION) + Fuzzy Mamdani 4 kategori
# BAGIAN 9 (ditulis oleh Sel 20)
# Output "Grid risk": Secure - Alert - Unstable - Critical
# Input (semuanya kontinu):  probabilitas unstable Model D, ketidakpastian, rata-rata tau
# ======================================================================
import numpy as np
import pandas as pd

from .data import TAU_IDX
from .nn import fbeta, metrics_from_probs

RISK_LEVELS = ["Secure", "Alert", "Unstable", "Critical"]
P_LEVELS = ["rendah", "sedang", "tinggi"]
U_LEVELS = ["rendah", "tinggi"]
T_LEVELS = ["cepat", "sedang", "lambat"]

# Rule base (6 aturan ringkas). "*" = nilai apa pun (aturan tidak bergantung pada input itu).
# Dengan wildcard ini seluruh 3 x 2 x 3 = 18 kombinasi tercakup tepat satu aturan (diuji di fuzzy_rule_coverage).
#   (probabilitas, ketidakpastian, tau)  ->  risiko
RULES = [
    ("rendah", "rendah", "*", "Secure"),                      # model yakin stabil
    ("rendah", "tinggi", "*", "Alert"),                       # probabilitas rendah tapi model ragu
    ("sedang", "*", "*", "Alert"),                            # probabilitas di tengah
    ("tinggi", "tinggi", "*", "Alert"),                       # probabilitas tinggi tapi model ragu
    ("tinggi", "rendah", "cepat atau sedang", "Unstable"),    # yakin tidak stabil, reaksi tidak lambat
    ("tinggi", "rendah", "lambat", "Critical"),               # yakin tidak stabil dan reaksi lambat
]


# ------------------------------------------------ ambang dari data validation
def choose_threshold(y, p, beta=2.0):
    """[RUMUS R19]  ambang keputusan biner t*: pilih t (0,05..0,95) yang memaksimalkan F_beta di VALIDATION.
       beta = 2 -> kasus 'unstable' yang terlewat (FN) dihukum lebih berat daripada alarm palsu (FP)."""
    best_t, best_f = 0.5, -1.0
    for t in np.round(np.arange(0.05, 0.951, 0.01), 2):
        m = metrics_from_probs(y, p, t)
        f = fbeta(m["precision"], m["recall"], beta)
        if f > best_f + 1e-12 or (abs(f - best_f) <= 1e-12 and abs(t - 0.5) < abs(best_t - 0.5)):
            best_t, best_f = float(t), f
    return best_t, float(best_f)


def purity_cut(y, v, side, purity=0.995, min_n=20):
    """[RUMUS R18]  ambang kemurnian (purity):
         side='low'  : cari v terbesar sehingga >= `purity` dari sampel berskor <= v berkelas 0
         side='high' : cari v terkecil sehingga >= `purity` dari sampel berskor >= v berkelas 1
         kemurnian_k = (jumlah sampel kelas target di k sampel teratas) / k      (minimal min_n sampel)
       Dipakai dua cara: y = label (batas zona 'pasti') atau y = salah/benar prediksi (batas ketidakpastian)."""
    y, v = np.asarray(y), np.asarray(v, float)
    order = np.argsort(v if side == "low" else -v, kind="stable")
    target = 0 if side == "low" else 1
    k = np.arange(1, len(y) + 1)
    pur = np.cumsum(y[order] == target) / k
    ok = np.where((pur >= purity) & (k >= min_n))[0]
    return float(v[order][ok[-1]]) if len(ok) else None


# ------------------------------------------------ fungsi keanggotaan
def trapmf(x, a, b, c, d):
    """[RUMUS R15a]  trapesium: naik a->b, datar b..c, turun c->d.   a==b / c==d = bahu (langsung 1)."""
    x = np.asarray(x, float)
    left = (x >= a).astype(float) if b == a else np.clip((x - a) / (b - a), 0, 1)
    right = (x <= d).astype(float) if d == c else np.clip((d - x) / (d - c), 0, 1)
    return np.minimum(left, right)


def trimf(x, a, b, c):
    """[RUMUS R15b]  segitiga: naik a->b (puncak=1), turun b->c."""
    return trapmf(x, a, b, b, c)


def mf(x, params):
    return trapmf(x, *params) if len(params) == 4 else trimf(x, *params)


# ------------------------------------------------ penyusunan fuzzy
def tau_mean_of(X):
    """Rata-rata waktu reaksi tau1..tau4 (detik). X = tabel fitur mentah (kolom sesuai FEATURES)."""
    return np.asarray(X, float)[:, TAU_IDX].mean(axis=1)


def derive_prob_breakpoints(y_val, p_val, purity=0.995):
    """Titik fuzzy probabilitas dari validation:  p_low = batas zona 'pasti stable',
       p_high = batas zona 'pasti unstable'.  Di antaranya = zona abu-abu (sedang)."""
    pl = purity_cut(y_val, p_val, "low", purity)
    ph = purity_cut(y_val, p_val, "high", purity)
    pl = 0.2 if pl is None else float(np.clip(pl, 0.02, 0.9))
    ph = 0.8 if ph is None else float(np.clip(ph, 0.10, 0.98))
    if ph - pl < 0.10:                       # zona abu-abu minimal selebar 0,10
        mid = (pl + ph) / 2
        pl, ph = mid - 0.05, mid + 0.05
    return round(pl, 4), round(ph, 4)


def fit_fuzzy_E(y_val, P_val, tau_val, tau_train, purity=0.995, err_pure=0.999, err_cut=0.10):
    """Menentukan SEMUA titik fuzzy dari data. P_val = (N, 4) probabilitas tiap model (kolom terakhir = Model D).

       probabilitas  : p_low, p_high dari kemurnian di validation (R18)
       ketidakpastian: u = std probabilitas antar-model. u1 = batas terbesar dengan >= 99,9% prediksi D benar,
                       u2 = batas terkecil di atas mana >= 10% prediksi D salah (R18 pada salah/benar)
       tau           : tercile (1/3, 1/2, 2/3) rata-rata tau pada data TRAIN
       risiko 0-100  : empat himpunan dibagi rata"""
    P_val = np.asarray(P_val, float)
    y_val = np.asarray(y_val)
    pD, u = P_val[:, -1], P_val.std(axis=1)
    p_low, p_high = derive_prob_breakpoints(y_val, pD, purity)
    salah = ((pD >= 0.5).astype(int) != y_val).astype(int)
    u1 = purity_cut(salah, u, "low", err_pure)
    u2 = purity_cut(salah, u, "high", err_cut)
    u1 = float(np.quantile(u, 0.5)) if u1 is None else u1
    u2 = float(np.quantile(u, 0.9)) if u2 is None else u2
    u1 = float(np.clip(u1, 1e-3, 0.30))
    u2 = float(np.clip(max(u2, u1 + 0.02), 0.0, 0.45))
    q33, q50, q67 = [float(q) for q in np.quantile(tau_train, [1 / 3, 1 / 2, 2 / 3])]
    pc = (p_low + p_high) / 2.0
    fz = {
        "prob": {"rendah": [0, 0, p_low, pc], "sedang": [p_low, pc, p_high], "tinggi": [pc, p_high, 1, 1]},
        "unc": {"rendah": [0, 0, u1, u2], "tinggi": [u1, u2, 0.5, 0.5]},
        "tau": {"cepat": [0.5, 0.5, q33, q50], "sedang": [q33, q50, q67], "lambat": [q50, q67, 10, 10]},
        "risk": {"Secure": [0, 0, 12, 30], "Alert": [18, 38, 58], "Unstable": [46, 66, 84], "Critical": [72, 90, 100, 100]},
    }
    return {"version": 2, "purity": purity, "err_pure": err_pure, "err_cut": err_cut,
            "p_low": p_low, "p_high": p_high, "u1": u1, "u2": u2, "tau_edges": [q33, q50, q67], "fuzzy": fz}


def fuzzy_infer_E(p_D, unc, tau, fz, n_grid=1001):
    """Inferensi Mamdani untuk banyak sampel sekaligus -> skor risiko 0..100.
       [RUMUS R16]  AND = hasil kali (tiga input) ; OR = min(1, a + b) ;  aturan berkonsekuen sama = max ;
                    potong (clip) fungsi keluaran ;  agregasi = max ;
                    defuzzifikasi centroid:  skor = sum(u * mu(u)) / sum(mu(u))"""
    p_D, unc, tau = [np.atleast_1d(np.asarray(a, float)) for a in (p_D, unc, tau)]
    mu_p = {k: mf(p_D, v) for k, v in fz["prob"].items()}
    mu_u = {k: mf(unc, v) for k, v in fz["unc"].items()}
    mu_t = {k: mf(tau, v) for k, v in fz["tau"].items()}
    mu_t["cepat atau sedang"] = np.minimum(1.0, mu_t["cepat"] + mu_t["sedang"])   # OR = jumlah terbatas
    one = np.ones_like(p_D)
    term = lambda lv, mu: one if lv == "*" else mu[lv]
    kuat = {k: np.zeros_like(p_D) for k in RISK_LEVELS}
    for lp, lu, lt, out in RULES:
        w = term(lp, mu_p) * term(lu, mu_u) * term(lt, mu_t)          # AND = hasil kali
        kuat[out] = np.maximum(kuat[out], w)
    u = np.linspace(0, 100, n_grid)
    agg = np.zeros((len(p_D), n_grid))
    for k in RISK_LEVELS:
        agg = np.maximum(agg, np.minimum(kuat[k][:, None], mf(u, fz["risk"][k])[None, :]))
    den = agg.sum(axis=1)
    return np.where(den > 0, (agg * u).sum(axis=1) / np.where(den > 0, den, 1), 50.0)


def risk_category(score, fz):
    """Kategori = himpunan keluaran dengan derajat keanggotaan tertinggi pada skor (seri -> yang lebih berisiko)."""
    mu = np.column_stack([mf(np.atleast_1d(score), fz["risk"][k]) for k in RISK_LEVELS])
    return np.array(RISK_LEVELS)[3 - np.argmax(mu[:, ::-1], axis=1)]


def apply_fuzzy_E(P, tau_mean, layer):
    """Terapkan fuzzy ke probabilitas P (N, 4) dan rata-rata tau. Kolom terakhir P = Model D."""
    P = np.atleast_2d(np.asarray(P, float))
    p_D, unc = P[:, -1], P.std(axis=1)
    tau = np.atleast_1d(np.asarray(tau_mean, float))
    score = fuzzy_infer_E(p_D, unc, tau, layer["fuzzy"])
    cat = risk_category(score, layer["fuzzy"])
    return {"p_D": p_D, "p_mean": P.mean(axis=1), "uncertainty": unc, "tau_mean": tau,
            "risk_score": score, "category": cat,
            "pred_alert_unstable": (cat != "Secure").astype(int),           # Alert dianggap tidak stabil
            "pred_alert_stable": np.isin(cat, ["Unstable", "Critical"]).astype(int)}   # Alert dianggap stabil


# ------------------------------------------------ uji lapisan fuzzy
def fuzzy_rule_table(layer=None):
    """Tabel rule base (6 aturan ringkas)."""
    return pd.DataFrame([{"No": i, "JIKA probabilitas": p, "DAN ketidakpastian": u, "DAN tau rata-rata": t,
                          "MAKA risiko": out} for i, (p, u, t, out) in enumerate(RULES, 1)])


def fuzzy_rule_coverage():
    """Uji konsistensi: setiap kombinasi (3 x 2 x 3 = 18) harus dicakup TEPAT SATU aturan,
       sehingga tidak ada aturan yang bertabrakan dan tidak ada kombinasi yang tidak punya jawaban."""
    rows = []
    for p in P_LEVELS:
        for u in U_LEVELS:
            for t in T_LEVELS:
                cocok = [out for rp, ru, rt, out in RULES
                         if rp in ("*", p) and ru in ("*", u)
                         and (rt == "*" or rt == t or (rt == "cepat atau sedang" and t in ("cepat", "sedang")))]
                rows.append({"probabilitas": p, "ketidakpastian": u, "tau": t, "jumlah_aturan": len(cocok),
                             "risiko": cocok[0] if len(cocok) == 1 else "-", "konsisten": len(cocok) == 1})
    return pd.DataFrame(rows)


def fuzzy_extreme_scenarios(layer):
    """Skenario ekstrem: apakah keluarannya sesuai harapan?"""
    q = layer["tau_edges"]
    u_hi = 0.30
    sk = [("p = 0, ketidakpastian 0, tau minimum (0,5)", 0.0, 0.0, 0.5, "Secure"),
          ("p = 0, ketidakpastian 0, tau maksimum (10)", 0.0, 0.0, 10.0, "Secure"),
          ("p = 1, ketidakpastian 0, tau minimum (0,5)", 1.0, 0.0, 0.5, "Unstable"),
          ("p = 1, ketidakpastian 0, tau maksimum (10)", 1.0, 0.0, 10.0, "Critical"),
          ("p = 1, ketidakpastian tinggi, tau maksimum", 1.0, u_hi, 10.0, "Alert"),
          ("p = 0, ketidakpastian tinggi", 0.0, u_hi, q[1], "Alert"),
          ("p = 0,5, ketidakpastian 0, tau sedang", 0.5, 0.0, q[1], "Alert"),
          ("p = 0,5, ketidakpastian tinggi, tau sedang", 0.5, u_hi, q[1], "Alert")]
    pd_, un, ta = (np.array([s[i] for s in sk]) for i in (1, 2, 3))
    score = fuzzy_infer_E(pd_, un, ta, layer["fuzzy"])
    cat = risk_category(score, layer["fuzzy"])
    return pd.DataFrame({"skenario": [s[0] for s in sk], "p": pd_, "ketidakpastian": un, "tau": ta,
                         "skor": score, "kategori": cat, "harapan": [s[4] for s in sk],
                         "sesuai": [c == s[4] for c, s in zip(cat, sk)]})


def fuzzy_monotonic_check(layer, n=101, tol=1e-6):
    """Cek monotonisitas: bila probabilitas naik (input lain tetap), skor tidak boleh turun;
       bila tau naik (p tinggi, ketidakpastian 0), skor tidak boleh turun."""
    fz, q = layer["fuzzy"], layer["tau_edges"]
    ps = np.linspace(0, 1, n)
    rows = []
    for unc in (0.0, layer["u1"], (layer["u1"] + layer["u2"]) / 2, layer["u2"], 0.30):
        for tau in (0.5, q[1], 10.0):
            s = fuzzy_infer_E(ps, np.full(n, unc), np.full(n, tau), fz)
            turun = float(max(0.0, -np.diff(s).min()))
            rows.append({"uji": "p naik", "kondisi": f"ketidakpastian={unc:.3f}, tau={tau:.2f}",
                         "penurunan_terbesar": turun, "lulus": turun <= tol})
    taus = np.linspace(0.5, 10, n)
    for p in (0.0, 0.5, 1.0):
        s = fuzzy_infer_E(np.full(n, p), np.zeros(n), taus, fz)
        turun = float(max(0.0, -np.diff(s).min()))
        rows.append({"uji": "tau naik", "kondisi": f"p={p}, ketidakpastian=0",
                     "penurunan_terbesar": turun, "lulus": turun <= tol})
    return pd.DataFrame(rows)


def fuzzy_surface(layer, unc=0.0, n=41):
    """Permukaan skor risiko terhadap p (sumbu x) dan tau (sumbu y), ketidakpastian tetap."""
    ps, ts = np.linspace(0, 1, n), np.linspace(0.5, 10, n)
    PP, TT = np.meshgrid(ps, ts)
    s = fuzzy_infer_E(PP.ravel(), np.full(PP.size, unc), TT.ravel(), layer["fuzzy"])
    return ps, ts, s.reshape(PP.shape)
