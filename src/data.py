# ======================================================================
# src/data.py  -  konstanta, cleaning data, split, scaler, validasi input
# BAGIAN 1 (ditulis oleh Sel 3).  Setiap rumus bertanda [RUMUS Rn]  -> cari dengan Ctrl+F.
# ======================================================================
import numpy as np
import pandas as pd

# ---------------------------------------------------------------- konstanta
FEATURES = ["tau1", "tau2", "tau3", "tau4",
            "p1", "p2", "p3", "p4",
            "g1", "g2", "g3", "g4"]
TARGET = "stabf"                 # label teks: stable / unstable
STAB = "stab"                    # NILAI numerik kestabilan (bukan fitur, hanya referensi)
CLASSES = ["stable", "unstable"]  # stable = 0, unstable = 1
TAU_IDX = [0, 1, 2, 3]           # kolom tau1..tau4 pada FEATURES

# Rentang fisik yang didokumentasikan dataset UCI (dipakai untuk cleaning dan validasi input)
VALID_RANGES = {
    "tau1": (0.5, 10.0), "tau2": (0.5, 10.0), "tau3": (0.5, 10.0), "tau4": (0.5, 10.0),
    "p1": (1.5, 6.0),                       # p1 = -(p2+p3+p4), jadi 1,5 .. 6,0
    "p2": (-2.0, -0.5), "p3": (-2.0, -0.5), "p4": (-2.0, -0.5),
    "g1": (0.05, 1.0), "g2": (0.05, 1.0), "g3": (0.05, 1.0), "g4": (0.05, 1.0),
}

# ---------------------------------------------------------------- model & preset
MODEL_KEYS = ["baseline", "ga_nn", "pso_nn", "ga_pso_nn"]
MODEL_NAMES = {"baseline": "A. Baseline NN", "ga_nn": "B. GA + NN",
               "pso_nn": "C. PSO + NN", "ga_pso_nn": "D. GA + PSO + NN"}
MODEL_E_NAME = "E. GA + PSO + NN + Fuzzy"
BASE_PARAMS = {"h1": 64, "h2": 32, "lr": 1e-3, "dropout": 0.2}

PRESETS = {
    # "uji": hanya untuk mencoba apakah semuanya berjalan (1-3 menit); hasilnya BUKAN untuk laporan
    "uji": {"ga": dict(pop=4, gens=2), "pso": dict(n_particles=3, iters=2),
            "final": dict(epochs=25, patience=5), "seeds": [42, 7]},
    "cepat": {"ga": dict(pop=16, gens=10), "pso": dict(n_particles=8, iters=8),
              "final": dict(epochs=120, patience=12), "seeds": [42, 7, 123]},
    "lengkap": {"ga": dict(pop=20, gens=15), "pso": dict(n_particles=12, iters=12),
                "final": dict(epochs=200, patience=20), "seeds": [42, 7, 123, 2024, 99]},
}


# ======================================================================
# CLEANING DATA
# ======================================================================
def clean_data(df_raw):
    """Membersihkan data. Mengembalikan (df_bersih, laporan_cleaning).

    Urutan langkah:
      1. rapikan nama kolom & label teks
      2. buang label yang bukan 'stable'/'unstable'
      3. ubah ke angka; buang baris yang gagal diubah / kosong
      4. buang baris duplikat
      5. buang baris di luar rentang fisik
      6. buang baris yang labelnya TIDAK cocok dengan tanda 'stab'
      7. (hanya lapor) cek p1 = -(p2+p3+p4)
      8. (hanya lapor) outlier dengan aturan IQR
    """
    rows = []

    def log(langkah, n, tindakan):
        rows.append({"langkah": langkah, "baris_terdampak": int(n), "tindakan": tindakan})

    df = df_raw.copy()
    log("Baris awal", len(df), "-")

    # 1. nama kolom & label
    df.columns = [str(c).strip().lower() for c in df.columns]
    kurang = [c for c in FEATURES + [STAB, TARGET] if c not in df.columns]
    if kurang:
        raise ValueError(f"Kolom wajib tidak ditemukan: {kurang}")
    df = df[FEATURES + [STAB, TARGET]].copy()
    df[TARGET] = df[TARGET].astype(str).str.strip().str.lower()

    # 2. label valid
    salah = ~df[TARGET].isin(CLASSES)
    log("Label bukan stable/unstable", salah.sum(), "dibuang")
    df = df[~salah]

    # 3. angka & data kosong
    for c in FEATURES + [STAB]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    kosong = df.isna().any(axis=1)
    log("Nilai kosong / bukan angka", kosong.sum(), "dibuang")
    df = df[~kosong]

    # 4. duplikat
    dup = df.duplicated()
    log("Baris duplikat", dup.sum(), "dibuang")
    df = df[~dup]

    # 5. rentang fisik
    luar = pd.Series(False, index=df.index)
    for c, (lo, hi) in VALID_RANGES.items():
        luar |= (df[c] < lo - 1e-9) | (df[c] > hi + 1e-9)
    log("Di luar rentang fisik", luar.sum(), "dibuang")
    df = df[~luar]

    # 6. konsistensi label vs tanda 'stab'  (stab > 0  <=>  unstable)
    tak_cocok = (df[STAB] > 0) != (df[TARGET] == "unstable")
    log("Label tidak cocok dengan tanda stab", tak_cocok.sum(), "dibuang")
    df = df[~tak_cocok]

    # 7. redundansi p1  (hanya lapor)
    p1_beda = (df["p1"] + df["p2"] + df["p3"] + df["p4"]).abs() > 1e-6
    log("p1 != -(p2+p3+p4)", p1_beda.sum(), "dilaporkan saja")

    # 8. outlier IQR  (hanya lapor)
    # [RUMUS R1]  batas bawah = Q1 - 1,5*IQR ;  batas atas = Q3 + 1,5*IQR ; IQR = Q3 - Q1
    q1, q3 = df[FEATURES].quantile(0.25), df[FEATURES].quantile(0.75)
    iqr = q3 - q1
    outlier = ((df[FEATURES] < q1 - 1.5 * iqr) | (df[FEATURES] > q3 + 1.5 * iqr)).any(axis=1)
    log("Outlier (aturan IQR)", outlier.sum(), "dilaporkan saja (data simulasi, tidak dibuang)")

    log("Baris akhir", len(df), "dipakai untuk pemodelan")
    return df.reset_index(drop=True), pd.DataFrame(rows)
# ======================================================================
# SPLIT DATA, SCALER, BOBOT KELAS, VALIDASI INPUT  (BAGIAN 4, ditulis oleh Sel 7)
# ======================================================================
def split_data(df, seed=42):
    """Bagi 70% train / 15% validation / 15% test (stratified).

    Hanya 'stab' yang disimpan terpisah sebagai nilai referensi,
    BUKAN sebagai fitur (kalau jadi fitur = kebocoran data).
    """
    from sklearn.model_selection import train_test_split

    X = df[FEATURES].to_numpy(dtype=float)
    y = (df[TARGET] == "unstable").astype(int).to_numpy()
    stab = df[STAB].to_numpy(dtype=float)
    idx = np.arange(len(df))

    i_tr, i_tmp = train_test_split(idx, test_size=0.30, stratify=y, random_state=seed)
    # 50% dari sisa 30% = 15% dari total
    i_va, i_te = train_test_split(i_tmp, test_size=0.50, stratify=y[i_tmp], random_state=seed)

    D = {"idx_tr": i_tr, "idx_va": i_va, "idx_te": i_te}
    for nama, ii in (("tr", i_tr), ("va", i_va), ("te", i_te)):
        D["X_" + nama], D["y_" + nama], D["stab_" + nama] = X[ii], y[ii], stab[ii]

    # [RUMUS R2]  standardisasi:  z = (x - rata2_train) / simpangan_baku_train
    mean = D["X_tr"].mean(axis=0)
    std = D["X_tr"].std(axis=0)
    std[std == 0] = 1.0
    D["scaler"] = {"mean": mean.tolist(), "std": std.tolist()}
    for nama in ("tr", "va", "te"):
        D["Z_" + nama] = (D["X_" + nama] - mean) / std
    return D


def apply_scaler(X, scaler):
    """Terapkan aturan scaler (dari data train) ke data baru."""
    return (np.asarray(X, float) - np.array(scaler["mean"])) / np.array(scaler["std"])


def compute_class_weights(y):
    """[RUMUS R3]  bobot kelas c = N / (jumlah_kelas * n_c)  ->  kelas langka bobotnya besar."""
    y = np.asarray(y)
    n = len(y)
    return {0: float(n / (2.0 * np.sum(y == 0))), 1: float(n / (2.0 * np.sum(y == 1)))}


def validate_inputs(df_in):
    """Validasi tabel input (CSV) sebelum diprediksi.

    Kolom wajib: tau1-4, p2-p4, g1-4. Kolom p1 boleh tidak ada (dihitung -(p2+p3+p4)).
    Mengembalikan (X, ok, alasan):  X = tabel 12 fitur (float), ok = baris valid?, alasan = teks masalah.
    """
    d = df_in.copy()
    d.columns = [str(c).strip().lower() for c in d.columns]
    wajib = [c for c in FEATURES if c != "p1"]
    kurang = [c for c in wajib if c not in d.columns]
    if kurang:
        raise ValueError(f"Kolom wajib tidak ditemukan: {kurang}")
    for c in wajib + (["p1"] if "p1" in d.columns else []):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    if "p1" not in d.columns or d["p1"].isna().all():
        d["p1"] = -(d["p2"] + d["p3"] + d["p4"])
    X = d[FEATURES].astype(float)
    alasan = pd.Series("", index=X.index)
    for c, (lo, hi) in VALID_RANGES.items():
        kosong = X[c].isna()
        luar = (~kosong) & ((X[c] < lo - 1e-9) | (X[c] > hi + 1e-9))
        alasan = alasan.where(~kosong, alasan + f"{c} kosong; ")
        alasan = alasan.where(~luar, alasan + f"{c} di luar {lo} s/d {hi}; ")
    ok = alasan == ""
    return X, ok, alasan.str.strip("; ")
