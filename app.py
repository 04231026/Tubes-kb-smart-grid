"""
app.py - Dashboard Smart Grid Stability (Hybrid AI: GA + PSO + NN + Fuzzy)

Jalankan:   streamlit run app.py
Syarat   :  folder `src/` dan `artifacts/` (hasil notebook Colab atau train.py) ada di folder yang sama.
Delapan halaman: Overview, Dataset Explorer, GA Optimization, PSO Optimization,
                 Neural Network, Fuzzy Inference, Prediction / Simulation, Model Comparison.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import src as hc

st.set_page_config(page_title="Kestabilan Smart Grid", page_icon="⚡", layout="wide")

# ---------------------------------------------------------------- isi bagian ini
JUDUL = "Smart Grid Stability Assessment: Hybrid AI (GA + PSO + NN + Fuzzy)"
KELOMPOK = "Kelompok A2 | TE2514031 Tugas Besar Kecerdasan Buatan | Gasal 2026/2027"
ANGGOTA = [("Nama Anggota", "NIM", "Peran"),
           ("Aditya Raharja", "04231003", "Mengerjakan PSO dan evaluasi nilai eror RMSE,MAE, F1 dan R2)",
           ("Dirgantara Satria Putra", "04231024", "Mengerjakan MLP"),
           ("Dwi Vera Anggreani", "04231026", "Mengerjakan cleaning data, pembagian data, fitur GA dan streamlit"),
           ("M. Aji Kurniawan", "04231051", "Mengerjakan Fuzzy mamdani") 
          
          ]
# ----------------------------------------------------------------------------------

ART = Path(__file__).resolve().parent / "artifacts"

C_STABLE, C_MID, C_UNSTABLE, C_GREY = "#2F7F86", "#D9A21B", "#B8392E", "#6B7280"
RISK_COLOR = {"Secure": "#2F7F86", "Alert": "#D9A21B", "Unstable": "#E07B39", "Critical": "#B8392E"}
MODEL_COLORS = ["#6B7280", "#2F7F86", "#3F5FA8", "#B8392E", "#5B3F8C"]

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 110})


# ------------------------------------------------------------------ data
@st.cache_resource(show_spinner="Memuat model dan hasil...")
def get_bundle():
    return hc.load_bundle(str(ART))


@st.cache_data(show_spinner=False)
def get_tercile(df):
    return hc.unstable_by_tercile(df)


if not (ART / "config.json").exists():
    st.error("Folder `artifacts/` belum ada. Jalankan notebook Colab sampai selesai (atau `python train.py`), "
             "lalu letakkan folder `artifacts/` dan `src/` di folder yang sama dengan app.py.")
    st.stop()

B = get_bundle()
CFG = B["config"]
LAYER = CFG["layer"]
FZ = LAYER["fuzzy"]
KEYS = CFG["model_keys"]
NAMES = CFG["model_names"]
E_NAME = CFG.get("model_e_name", hc.MODEL_E_NAME)
MET = B["metrics"]
TEST = B["test_predictions"]
DF = B["cleaned_data"]
SUMM = B["multiseed_summary"]
SEARCH = B["search_per_seed"]


def show(fig):
    st.pyplot(fig)
    plt.close(fig)


def risk_bands():
    """Batas skor antar kategori (di mana derajat keanggotaan dua himpunan bersilang)."""
    s = np.linspace(0, 100, 1001)
    cat = hc.risk_category(s, FZ)
    out, awal = [], 0
    for i in range(1, len(s)):
        if cat[i] != cat[i - 1]:
            out.append((cat[i - 1], s[awal], s[i]))
            awal = i
    out.append((cat[-1], s[awal], 100.0))
    return out


# ------------------------------------------------------------ 1. Overview
def page_overview():
    st.title(JUDUL)
    st.caption(KELOMPOK)
    st.subheader("Anggota")
    st.dataframe(pd.DataFrame(ANGGOTA[1:], columns=list(ANGGOTA[0])), hide_index=True)
    st.subheader("Masalah")
    st.write("Pada jaringan listrik cerdas dengan harga dinamis, jaringan dapat menjadi tidak stabil bila partisipan "
             "bereaksi terlalu lambat atau terlalu peka terhadap harga. Sistem ini memprediksi apakah kondisi jaringan "
             "**stabil** atau **tidak stabil**, lalu memberi tingkat **Grid risk**: Secure, Alert, Unstable, atau Critical.")
    st.subheader("Dataset")
    st.write("*Electrical Grid Stability Simulated Data*, UCI Machine Learning Repository (ID 471): simulasi jaringan "
             "bintang empat node (satu produsen, tiga konsumen), 10.000 baris, 12 fitur "
             "(`tau1-4` waktu reaksi, `p1-4` daya, `g1-4` elastisitas harga). Label `stabf` diturunkan dari tanda `stab` "
             "(negatif = stabil, positif = tidak stabil).")
    st.subheader("Alur sistem")
    st.graphviz_chart("""
    digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#F3F5F7", color="#9CA3AF", fontname="Helvetica"];
      Data [label="Data UCI 471"]; Clean [label="Cleaning\\n+ EDA"]; Split [label="Split 70:15:15\\n+ scaler"];
      GA [label="GA\\nseleksi fitur", fillcolor="#DDEFF0"]; PSO [label="PSO\\nhyperparameter", fillcolor="#DDEFF0"];
      NN [label="Neural Network\\n(MLP)", fillcolor="#E4E9F5"]; Fuzzy [label="Fuzzy Mamdani\\nGrid risk", fillcolor="#EFE8F7"];
      Dash [label="Dashboard"];
      Data -> Clean -> Split -> GA -> PSO -> NN -> Fuzzy -> Dash; }
    """)
    st.subheader("Model yang dibandingkan")
    st.markdown("**A** Baseline NN | **B** GA + NN | **C** PSO + NN | **D** GA + PSO + NN | "
                "**E** GA + PSO + NN + Fuzzy (output Secure, Alert, Unstable, Critical)")
    eff = B["threshold_effect"]
    d = eff[(eff["model_key"] == "ga_pso_nn") & (eff["threshold_mode"] == "t=0.5")].iloc[0]
    e = B["metrics_E"]
    e = e[(e["split"] == "test") & (e["varian"] == "Alert dikecualikan")].iloc[0]
    c = st.columns(4)
    c[0].metric("Akurasi Model D (uji)", f"{d['accuracy']:.2%}")
    c[1].metric("Tidak stabil terlewat (D)", int(d["fn"]))
    c[2].metric("Model E: keputusan otomatis", f"{e['coverage']:.1%}", help="Kasus yang bukan Alert")
    c[3].metric("Model E: akurasi pada yang otomatis", f"{e['accuracy']:.2%}")
    st.caption(f"Data uji {CFG['split']['test']} baris, seed {CFG['seed']}, mode {CFG['preset']}. "
               "Hasil beberapa seed ada di halaman Model Comparison.")


# ------------------------------------------------------------ 2. Dataset Explorer
def page_dataset():
    st.title("Dataset Explorer")
    tabs = st.tabs(["Statistik dan data kosong", "Distribusi target", "Histogram fitur", "Korelasi",
                    "Daya dan stabilitas", "Cleaning"])
    cols = hc.FEATURES + ["stab"]
    with tabs[0]:
        st.write(f"{len(DF)} baris, {len(DF.columns)} kolom.")
        st.dataframe(DF[cols].describe().T.round(4))
        kosong = DF.isna().sum().rename("Data kosong").to_frame()
        st.write("**Data kosong per kolom** (total " + str(int(kosong["Data kosong"].sum())) + ")")
        st.dataframe(kosong.T)
    with tabs[1]:
        cnt = DF["stabf"].value_counts()
        fig, ax = plt.subplots(figsize=(5.5, 3))
        ax.bar(cnt.index, cnt.values, color=[C_UNSTABLE if i == "unstable" else C_STABLE for i in cnt.index])
        for i, v in enumerate(cnt.values):
            ax.text(i, v, f"{v} ({v / len(DF):.1%})", ha="center", va="bottom")
        ax.set_ylabel("Jumlah baris")
        ax.set_title("Kelas tidak seimbang")
        show(fig)
        st.info("Karena kelas tidak seimbang, model memakai bobot kelas dan dinilai dengan F1 serta recall, bukan akurasi saja.")
    with tabs[2]:
        mode = st.radio("Tampilan", ["Semua fitur", "Satu fitur"], horizontal=True)
        if mode == "Semua fitur":
            fig, axes = plt.subplots(3, 4, figsize=(14, 7.5))
            for a, f in zip(axes.ravel(), hc.FEATURES):
                for lab, col in (("stable", C_STABLE), ("unstable", C_UNSTABLE)):
                    a.hist(DF.loc[DF["stabf"] == lab, f], bins=25, alpha=0.6, color=col, label=lab)
                a.set_title(f, fontsize=10)
            axes[0, 0].legend(fontsize=8)
            fig.tight_layout()
            show(fig)
        else:
            f = st.selectbox("Pilih kolom", cols)
            fig, ax = plt.subplots(figsize=(7, 3.4))
            for lab, col in (("stable", C_STABLE), ("unstable", C_UNSTABLE)):
                ax.hist(DF.loc[DF["stabf"] == lab, f], bins=30, alpha=0.6, color=col, label=lab)
            ax.set_xlabel(f)
            ax.legend()
            show(fig)
    with tabs[3]:
        cm = DF[cols].corr().to_numpy()
        fig, ax = plt.subplots(figsize=(8, 6.5))
        im = ax.imshow(cm, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(len(cols)), cols, rotation=90)
        ax.set_yticks(range(len(cols)), cols)
        ax.grid(False)
        for i in range(len(cols)):
            for j in range(len(cols)):
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if abs(cm[i, j]) > 0.6 else "black")
        fig.colorbar(im, ax=ax, fraction=0.046)
        show(fig)
        st.caption("tau dan g berkorelasi dengan stab, p hampir tidak. p1 berkorelasi negatif kuat dengan p2-p4 karena p1 = -(p2+p3+p4).")
    with tabs[4]:
        tab = get_tercile(DF)
        semua = (DF["stabf"] == "unstable").mean() * 100
        c = st.columns(3)
        for col, (nama, g) in zip(c, tab.groupby("faktor", sort=False)):
            with col:
                fig, ax = plt.subplots(figsize=(3.8, 3.0))
                ax.bar(g["rentang"], g["persen_unstable"], color="#6B7C93")
                ax.axhline(semua, color=C_GREY, ls=":")
                for i, v in enumerate(g["persen_unstable"]):
                    ax.text(i, v + 1, f"{v:.0f}%", ha="center", fontsize=9)
                ax.set_ylim(0, 105)
                ax.set_title(nama, fontsize=9)
                ax.set_ylabel("% tidak stabil")
                show(fig)
        sebar = tab.groupby("faktor", sort=False)["persen_unstable"].agg(lambda x: x.max() - x.min())
        st.info(f"Selisih peluang tidak stabil antara rentang terendah dan tertinggi: daya produksi **{sebar.iloc[0]:.1f} poin**, "
                f"waktu reaksi **{sebar.iloc[1]:.1f} poin**, elastisitas harga **{sebar.iloc[2]:.1f} poin**. "
                "Pada data ini daya hampir tidak menentukan stabilitas.")
    with tabs[5]:
        st.dataframe(B["cleaning_report"].rename(columns={"langkah": "Langkah", "baris_terdampak": "Baris terdampak",
                                                          "tindakan": "Tindakan"}), hide_index=True)
        st.info("Kolom **stab** tidak dipakai sebagai fitur: tandanya langsung menentukan label (kebocoran data). "
                "Kolom ini hanya dipakai sebagai nilai pembanding.")


# ------------------------------------------------------------ 3. GA
def page_ga():
    st.title("GA Optimization")
    ga = CFG["ga"]
    cfg = ga["cfg"]
    st.write(f"**Fitness** = {cfg['alpha']} x F1 validasi + {1 - cfg['alpha']:.1f} x (1 - jumlah fitur / 12). "
             "Fitness dihitung dari data validasi, bukan data uji.")
    st.dataframe(pd.DataFrame([
        ["Populasi", cfg["pop"]], ["Generasi (kriteria berhenti)", cfg["gens"]],
        ["Crossover (satu titik)", cfg["pc"]], ["Mutasi per bit (1/L)", round(cfg["pm"], 4)],
        ["Elitisme", cfg["elite"]], ["Ukuran turnamen", cfg["tour"]], ["alpha", cfg["alpha"]],
        ["Penilai fitness", f"MLP {cfg['h1']}-{cfg['h2']}, lr {cfg['lr']}, {cfg['fit_epochs']} epoch"]],
        columns=["Parameter", "Nilai"]), hide_index=True)
    st.subheader("Kromosom dan fitur terpilih (seed utama)")
    bits = ga["best_chromosome"]
    st.code("".join(map(str, bits)) + "   (urutan: " + " ".join(hc.FEATURES) + ")")
    st.dataframe(pd.DataFrame({"Fitur": hc.FEATURES, "Bit": bits,
                               "Keputusan": ["Dipakai" if b else "Dibuang" for b in bits]}).T)
    st.write(f"Fitness terbaik **{ga['fitness']:.4f}**, F1 validasi **{ga['f1_val']:.4f}**, "
             f"{ga['n_eval']} kromosom dinilai dalam {ga['secs']:.0f} detik.")
    st.subheader("Konvergensi")
    h = B["ga_history"]
    hs = B["ga_history_per_seed"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
    ax[0].plot(h["generation"], h["best_fitness"], marker="o", color=C_STABLE, label="terbaik")
    ax[0].plot(h["generation"], h["mean_fitness"], marker="s", ls="--", color=C_GREY, label="rata-rata populasi")
    ax[0].set_title("Seed utama")
    ax[0].set_xlabel("Generasi")
    ax[0].set_ylabel("Fitness")
    ax[0].legend(fontsize=8)
    if hs is not None:
        for s, g in hs.groupby("seed"):
            ax[1].plot(g["generation"], g["best_fitness"], marker="o", label=f"seed {s}")
        ax[1].legend(fontsize=8)
    ax[1].set_title("Per seed")
    ax[1].set_xlabel("Generasi")
    show(fig)
    if SEARCH is not None:
        st.subheader("Hasil GA tiap seed")
        g = SEARCH[SEARCH["metode"] == "GA"][["seed", "fitness", "n_eval", "detik", "fitur", "kromosom"]]
        st.dataframe(g.style.format({"fitness": "{:.4f}", "detik": "{:.1f}"}), hide_index=True)
    if B["feature_frequency"] is not None:
        st.subheader("Seberapa sering fitur terpilih")
        ff = B["feature_frequency"]
        fig, ax = plt.subplots(figsize=(7, 2.8))
        ax.bar(ff["fitur"], ff["dipilih"], color=C_STABLE)
        ax.set_ylabel(f"dipilih (dari {int(ff['dari_seed'].iloc[0])} seed)")
        ax.tick_params(axis="x", rotation=60)
        show(fig)
    if B["ga_alpha_sensitivity"] is not None:
        st.subheader("Sensitivitas bobot fitness (alpha)")
        st.dataframe(B["ga_alpha_sensitivity"].style.format({"fitness": "{:.4f}", "f1_val": "{:.4f}", "detik": "{:.1f}"}),
                     hide_index=True)
        st.caption("alpha = 1,0 berarti tanpa bonus fitur sedikit.")


# ------------------------------------------------------------ 4. PSO
def page_pso():
    st.title("PSO Optimization")
    b = hc.PSO_BOUNDS
    st.subheader("Ruang pencarian")
    st.dataframe(pd.DataFrame([["Neuron lapisan 1", b["h1"][0], b["h1"][1], "kelipatan 8"],
                               ["Neuron lapisan 2", b["h2"][0], b["h2"][1], "kelipatan 8"],
                               ["Learning rate", f"10^{b['log_lr'][0]:g}", f"10^{b['log_lr'][1]:g}", "dicari dalam skala log"],
                               ["Dropout", b["dropout"][0], b["dropout"][1], ""]],
                              columns=["Dimensi", "Batas bawah", "Batas atas", "Catatan"]), hide_index=True)
    c = CFG["pso"]["cfg"]
    st.subheader("Konfigurasi kawanan")
    st.dataframe(pd.DataFrame([["Partikel", c["n_particles"]], ["Iterasi (kriteria berhenti)", c["iters"]],
                               ["W (inersia)", c["w"]], ["C1 (kognitif)", c["c1"]], ["C2 (sosial)", c["c2"]],
                               ["vmax (fraksi rentang)", c["vmax_frac"]],
                               ["Pelatihan per percobaan", f"maks {c['fit_epochs']} epoch, patience {c['fit_patience']}"]],
                              columns=["Parameter", "Nilai"]), hide_index=True)
    st.subheader("Kurva gbest")
    ph = B["pso_history_per_seed"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
    for a, (mtd, h0) in zip(ax, (("PSO (12 fitur)", B["pso_history"]), ("PSO (fitur GA)", B["ga_pso_history"]))):
        a.plot(h0["iteration"], h0["gbest_fitness"], marker="o", color="black", lw=2, label="seed utama")
        if ph is not None:
            for s, g in ph[ph["metode"] == mtd].groupby("seed"):
                a.plot(g["iteration"], g["gbest_fitness"], marker=".", alpha=0.7, label=f"seed {s}")
        a.set_title(mtd)
        a.set_xlabel("Iterasi")
        a.set_ylabel("F1 validasi (gbest)")
        a.legend(fontsize=7)
    show(fig)
    st.subheader("Hyperparameter terbaik")
    rows = []
    for k, lab in (("pso_nn", "C. PSO + NN (12 fitur)"), ("ga_pso_nn", "D. GA + PSO + NN (fitur GA)")):
        p = B["models"][k][1]["params"]
        rows.append([lab, p["h1"], p["h2"], f"{p['lr']:.5f}", f"{p['dropout']:.3f}"])
    st.dataframe(pd.DataFrame(rows, columns=["Model (seed utama)", "Neuron 1", "Neuron 2", "Learning rate", "Dropout"]),
                 hide_index=True)
    if SEARCH is not None:
        st.write("**Tiap seed** (hyperparameter, fitness, jumlah evaluasi, waktu)")
        g = SEARCH[SEARCH["metode"] != "GA"][["seed", "metode", "h1", "h2", "lr", "dropout", "fitness", "n_eval", "detik"]]
        st.dataframe(g.style.format({"lr": "{:.5f}", "dropout": "{:.3f}", "fitness": "{:.4f}", "detik": "{:.1f}"}),
                     hide_index=True)


# ------------------------------------------------------------ 5. Neural Network
def confusion_fig(row, title):
    cm = np.array([[row["tn"], row["fp"]], [row["fn"], row["tp"]]])
    fig, ax = plt.subplots(figsize=(3.3, 3))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], ["stable", "unstable"])
    ax.set_yticks([0, 1], ["stable", "unstable"])
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual")
    ax.set_title(title, fontsize=9)
    ax.grid(False)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    return fig


def page_nn():
    st.title("Neural Network")
    st.write("Neural Network (MLP) ditulis dari nol dengan NumPy: forward, dropout, loss cross-entropy berbobot, "
             "backpropagation, dan Adam, dengan EarlyStopping pada loss validasi.")
    st.graphviz_chart("""
    digraph N { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#F3F5F7", color="#9CA3AF", fontname="Helvetica"];
      I [label="Input\\n(8 atau 12 fitur)"]; D1 [label="Dense h1\\nReLU"]; DR [label="Dropout"]; D2 [label="Dense h2\\nReLU"];
      O [label="Dense 1\\nSigmoid\\n(probabilitas unstable)"]; I -> D1 -> DR -> D2 -> O; }
    """)
    rows = []
    for k in KEYS:
        m, extra = B["models"][k]
        p = extra["params"]
        n_in = len(extra["feat_idx"])
        rows.append({"Model": NAMES[k], "Fitur": n_in, "Neuron 1": p["h1"], "Neuron 2": p["h2"],
                     "Learning rate": p["lr"], "Dropout": p["dropout"],
                     "Jumlah parameter": n_in * p["h1"] + p["h1"] + p["h1"] * p["h2"] + p["h2"] + p["h2"] + 1,
                     "Epoch": int(MET[(MET["model_key"] == k) & (MET["split"] == "test")]["epochs_run"].iloc[0])})
    st.subheader("Arsitektur dan parameter")
    st.dataframe(pd.DataFrame(rows).style.format({"Learning rate": "{:.5f}", "Dropout": "{:.3f}"}), hide_index=True)
    st.subheader("Kurva latih dan validasi")
    pilih = st.selectbox("Model", KEYS, format_func=lambda k: NAMES[k])
    h = B["hist_" + pilih]
    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(5, 3.2))
        ax.plot(h["epoch"], h["loss"], label="latih", color=C_GREY)
        ax.plot(h["epoch"], h["val_loss"], label="validasi", color=C_UNSTABLE)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.legend()
        show(fig)
    with c2:
        fig, ax = plt.subplots(figsize=(5, 3.2))
        ax.plot(h["epoch"], h["accuracy"], label="latih", color=C_GREY)
        ax.plot(h["epoch"], h["val_accuracy"], label="validasi", color=C_STABLE)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Akurasi")
        ax.legend()
        show(fig)
    st.subheader("Metrik (ambang 0,5)")
    t = MET[["model", "split", "accuracy", "precision", "recall", "f1", "roc_auc", "fn", "fp"]]
    st.dataframe(t.style.format({c: "{:.4f}" for c in ("accuracy", "precision", "recall", "f1", "roc_auc")}),
                 hide_index=True)
    st.subheader("Confusion matrix (data uji)")
    cols = st.columns(4)
    for c, k in zip(cols, KEYS):
        row = MET[(MET["model_key"] == k) & (MET["split"] == "test")].iloc[0]
        with c:
            show(confusion_fig(row, NAMES[k]))


# ------------------------------------------------------------ 6. Fuzzy
def page_fuzzy():
    st.title("Fuzzy Inference")
    st.write("Grid risk dihitung dengan fuzzy Mamdani dari **tiga input kontinu**. Semua titik batas ditentukan dari "
             "**data validasi**, bukan data uji.")
    st.subheader("Variabel dan himpunan")
    st.dataframe(pd.DataFrame([
        ["Probabilitas unstable", "Input", "Keluaran Model D (GA + PSO + NN)", "rendah, sedang, tinggi",
         f"p_low = {LAYER['p_low']:.3f}, p_high = {LAYER['p_high']:.3f} (kemurnian {LAYER['purity']:.1%} di validasi)"],
        ["Ketidakpastian", "Input", "Simpangan baku probabilitas keempat model", "rendah, tinggi",
         f"u1 = {LAYER['u1']:.3f} (99,9% prediksi D benar), u2 = {LAYER['u2']:.3f} (>= 10% prediksi D salah)"],
        ["Rata-rata tau (detik)", "Input", "Rata-rata tau1-tau4", "cepat, sedang, lambat",
         "tercile data latih: " + ", ".join(f"{v:.2f}" for v in LAYER["tau_edges"])],
        ["Grid risk (0-100)", "Output", "Skor hasil defuzzifikasi centroid", "Secure, Alert, Unstable, Critical",
         "empat himpunan dibagi rata"]], columns=["Variabel", "Jenis", "Sumber", "Himpunan", "Titik batas"]),
        hide_index=True)
    st.subheader("Fungsi keanggotaan")
    c = st.columns(4)
    cp = {"rendah": C_STABLE, "sedang": C_MID, "tinggi": C_UNSTABLE, "cepat": C_STABLE, "lambat": C_UNSTABLE}
    for col, (judul, grup, xs) in zip(c, (("Probabilitas", "prob", np.linspace(0, 1, 501)),
                                          ("Ketidakpastian", "unc", np.linspace(0, 0.5, 501)),
                                          ("Rata-rata tau", "tau", np.linspace(0.5, 10, 501)),
                                          ("Grid risk", "risk", np.linspace(0, 100, 501)))):
        with col:
            fig, ax = plt.subplots(figsize=(4.0, 2.8))
            for lv, params in FZ[grup].items():
                ax.plot(xs, hc.mf(xs, params), color=RISK_COLOR.get(lv, cp.get(lv, C_GREY)), label=lv)
            ax.set_title(judul, fontsize=10)
            ax.legend(fontsize=7)
            show(fig)
    st.subheader("Rule base")
    st.dataframe(B["fuzzy_rules"], hide_index=True)
    cov = B["fuzzy_coverage"]
    st.write(f"Uji konsistensi: **{int(cov['konsisten'].sum())} dari {len(cov)}** kombinasi (3 x 2 x 3) tercakup tepat satu aturan.")
    st.write("Operator: AND = hasil kali, OR = min(1, a + b), aturan berkonsekuen sama digabung dengan max, "
             "agregasi max, defuzzifikasi centroid. Kategori = himpunan keluaran dengan derajat keanggotaan tertinggi pada skor.")
    st.subheader("Uji skenario ekstrem")
    ext = B["fuzzy_extreme"]
    st.dataframe(ext.style.format({"p": "{:.2f}", "ketidakpastian": "{:.2f}", "tau": "{:.2f}", "skor": "{:.1f}"}),
                 hide_index=True)
    st.write(f"Skenario sesuai harapan: **{int(ext['sesuai'].sum())} dari {len(ext)}**.")
    st.subheader("Uji monotonisitas")
    mono = B["fuzzy_monotonic"]
    st.write(f"**{int(mono['lulus'].sum())} dari {len(mono)}** uji lulus. Bila probabilitas atau tau naik dan input lain tetap, "
             f"skor tidak boleh turun (penurunan terbesar {mono['penurunan_terbesar'].max():.2g}).")
    with st.expander("Lihat semua uji"):
        st.dataframe(mono, hide_index=True)
    st.subheader("Permukaan skor risiko")
    unc = st.slider("Ketidakpastian", 0.0, 0.5, 0.0, step=0.05)
    ps, ts, S = hc.fuzzy_surface(LAYER, unc=unc)
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    cs = ax.contourf(ps, ts, S, levels=20, cmap="RdYlGn_r")
    fig.colorbar(cs, ax=ax)
    ax.set_xlabel("probabilitas unstable")
    ax.set_ylabel("rata-rata tau (detik)")
    show(fig)
    st.subheader("Hasil pada data uji")
    g = TEST.groupby("category").agg(Jumlah=("y", "size"), Persen_unstable=("y", "mean"),
                                      Rata2_stab=("stab", "mean")).reindex(hc.RISK_LEVELS)
    st.dataframe(g.style.format({"Persen_unstable": "{:.1%}", "Rata2_stab": "{:+.4f}"}))
    st.caption("Secure berisi stable dengan stab negatif. Unstable dan Critical berisi unstable dengan stab positif, "
               "Critical paling besar. Alert berisi campuran dengan stab mendekati 0 (kasus dekat batas).")


# ------------------------------------------------------------ 7. Prediction / Simulation
def gauge(score):
    fig, ax = plt.subplots(figsize=(7, 1.1))
    for nama, a, b in risk_bands():
        ax.barh(0, b - a, left=a, color=RISK_COLOR[nama], height=0.5)
        ax.text((a + b) / 2, -0.38, nama, ha="center", va="top", fontsize=8)
    ax.plot([score, score], [-0.32, 0.32], color="black", lw=3)
    ax.text(score, 0.42, f"{score:.1f}", ha="center", va="bottom", fontsize=10)
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.8, 0.9)
    ax.set_yticks([])
    ax.set_xticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    return fig


def set_contoh(jenis):
    sub = DF[DF["stabf"] == jenis]
    baris = sub.iloc[int(len(sub) * 0.37)]
    for f in hc.FEATURES:
        if f != "p1":
            st.session_state["in_" + f] = float(round(baris[f], 3))


PENJELASAN = {"Secure": "Model-model sepakat bahwa kondisi ini stabil.",
              "Alert": "Zona abu-abu: probabilitas menengah atau model tidak sepakat. Sebaiknya diperiksa manual.",
              "Unstable": "Model-model yakin kondisi ini tidak stabil.",
              "Critical": "Model-model yakin tidak stabil dan waktu reaksi rata-rata lambat: risiko tertinggi."}


def input_manual():
    nilai = {}
    cols = st.columns(3)
    grup = {"Waktu reaksi (detik)": ["tau1", "tau2", "tau3", "tau4"], "Daya konsumen": ["p2", "p3", "p4"],
            "Elastisitas harga": ["g1", "g2", "g3", "g4"]}
    for col, (judul, fs) in zip(cols, grup.items()):
        with col:
            st.markdown(f"**{judul}**")
            for f in fs:
                lo, hi = hc.VALID_RANGES[f]
                key = "in_" + f
                if key not in st.session_state:
                    st.session_state[key] = round((lo + hi) / 2, 3)
                nilai[f] = st.slider(f, float(lo), float(hi), step=0.01, key=key)
    nilai["p1"] = -(nilai["p2"] + nilai["p3"] + nilai["p4"])
    st.caption(f"p1 dihitung otomatis: -(p2 + p3 + p4) = {nilai['p1']:.3f}")
    probs, res = hc.predict_row(B, nilai)
    st.subheader("Hasil")
    cat = res["category"]
    st.markdown(f"<h3 style='color:{RISK_COLOR[cat]};margin:0'>{cat} ({res['keputusan']})</h3>", unsafe_allow_html=True)
    show(gauge(res["risk_score"]))
    m = st.columns(4)
    m[0].metric("Skor Grid risk", f"{res['risk_score']:.1f}")
    m[1].metric("Probabilitas Model D", f"{probs['ga_pso_nn']:.1%}")
    m[2].metric("Ketidakpastian", f"{res['uncertainty']:.3f}", help="Simpangan baku probabilitas keempat model")
    m[3].metric("Rata-rata tau", f"{res['tau_mean']:.2f} dtk")
    st.info(PENJELASAN[cat])
    fig, ax = plt.subplots(figsize=(7, 2.4))
    ax.barh([NAMES[k] for k in KEYS], [probs[k] for k in KEYS], color=MODEL_COLORS[:4])
    ax.axvline(0.5, color=C_GREY, ls=":")
    ax.set_xlim(0, 1)
    ax.set_xlabel("Probabilitas tidak stabil")
    ax.invert_yaxis()
    show(fig)
    st.subheader("Profil daya")
    prof = hc.power_profile(nilai, DF, get_tercile(DF))
    d = st.columns(4)
    d[0].metric("Daya produksi (p1)", f"{prof['produksi']:.2f}")
    d[1].metric("Total konsumsi", f"{prof['total_konsumsi']:.2f}", help="|p2| + |p3| + |p4|; sama dengan produksi.")
    d[2].metric("Konsumen terbesar", f"{prof['konsumen_terbesar']} ({prof['porsi_terbesar']:.0%})")
    d[3].metric("Rentang produksi", prof["rentang_produksi"].capitalize())
    st.caption(f"Pada data, {prof['persen_unstable_rentang']:.1f}% kondisi dengan rentang produksi {prof['rentang_produksi']} "
               f"tidak stabil (rata-rata seluruh data {prof['persen_unstable_semua']:.1f}%). Daya sendiri hampir tidak "
               "menentukan stabilitas.")
    return nilai


def input_csv():
    st.write("Unggah CSV dengan kolom `tau1-tau4`, `p2-p4`, `g1-g4` (`p1` boleh dikosongkan, dihitung otomatis). "
             "Setiap baris divalidasi terhadap rentang fisik dataset.")
    contoh = DF[hc.FEATURES].head(5).round(4)
    st.download_button("Unduh contoh CSV", contoh.to_csv(index=False).encode("utf-8"), file_name="contoh_input.csv")
    f = st.file_uploader("Pilih file CSV", type=["csv"])
    if f is None:
        st.info("Belum ada file.")
        return
    try:
        df_in = pd.read_csv(f)
        hasil = hc.predict_batch(B, df_in)
    except Exception as e:
        st.error(f"File tidak dapat diproses: {e}")
        return
    n_ok = int(hasil["valid"].sum())
    st.write(f"**{n_ok} dari {len(hasil)}** baris valid.")
    if n_ok < len(hasil):
        st.warning("Baris tidak valid tidak diprediksi; lihat kolom `alasan`.")
    tampil = hasil[["valid", "alasan", "p_ga_pso_nn", "uncertainty", "tau_mean", "risk_score", "category", "keputusan"]]
    st.dataframe(tampil.style.format({"p_ga_pso_nn": "{:.3f}", "uncertainty": "{:.3f}", "tau_mean": "{:.2f}",
                                      "risk_score": "{:.1f}"}))
    st.write("Ringkasan kategori:")
    st.dataframe(hasil["category"].replace("", "tidak valid").value_counts().to_frame("jumlah"))
    st.download_button("Unduh hasil CSV", hasil.to_csv(index=False).encode("utf-8"), file_name="hasil_prediksi.csv")


def input_whatif(nilai):
    st.write("Geser satu parameter, parameter lain tetap seperti pada tab *Input manual*. "
             "Grafik menunjukkan probabilitas Model D dan Grid risk.")
    param = st.selectbox("Parameter yang digeser", ["tau1", "tau2", "tau3", "tau4", "g1", "g2", "g3", "g4", "p2", "p3", "p4"])
    lo, hi = hc.VALID_RANGES[param]
    a, b = st.slider("Rentang", float(lo), float(hi), (float(lo), float(hi)), step=0.05)
    dasar = {k: v for k, v in nilai.items() if k != "p1"}
    wi = hc.whatif_sweep(B, dasar, param, np.linspace(a, b, 40))
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    ax[0].plot(wi["nilai_param"], wi["p_ga_pso_nn"], color=C_UNSTABLE)
    ax[0].set_xlabel(param)
    ax[0].set_ylabel("probabilitas unstable (Model D)")
    ax[0].set_ylim(0, 1)
    for nama, x0, x1 in risk_bands():
        ax[1].axhspan(x0, x1, color=RISK_COLOR[nama], alpha=0.12)
    ax[1].plot(wi["nilai_param"], wi["risk_score"], color="black")
    ax[1].set_xlabel(param)
    ax[1].set_ylabel("skor Grid risk")
    ax[1].set_ylim(0, 100)
    show(fig)
    st.dataframe(wi[["nilai_param", "p_ga_pso_nn", "uncertainty", "risk_score", "category"]].iloc[::5]
                 .style.format({"nilai_param": "{:.2f}", "p_ga_pso_nn": "{:.3f}", "uncertainty": "{:.3f}",
                                "risk_score": "{:.1f}"}), hide_index=True)


def page_prediksi():
    st.title("Prediction / Simulation")
    t1, t2, t3 = st.tabs(["Input manual", "Unggah CSV", "What-if"])
    with t1:
        c1, c2, _ = st.columns([1, 1, 4])
        c1.button("Contoh stabil", on_click=set_contoh, args=("stable",))
        c2.button("Contoh tidak stabil", on_click=set_contoh, args=("unstable",))
        nilai = input_manual()
    with t2:
        input_csv()
    with t3:
        input_whatif(nilai)


# ------------------------------------------------------------ 8. Model Comparison
def fmt_row(g, metric):
    r = g[g["metric"] == metric]
    if r.empty:
        return ""
    r = r.iloc[0]
    if metric in ("fn", "fp"):
        return f"{r['mean']:.1f} ± {r['std']:.1f} (best {r['best']:.0f})"
    return f"{r['mean']:.4f} ± {r['std']:.4f} (best {r['best']:.4f})"


def page_compare():
    st.title("Model Comparison")
    st.write("A. Baseline NN | B. GA + NN | C. PSO + NN | D. GA + PSO + NN | **E. GA + PSO + NN + Fuzzy**. "
             "Nilai adalah rata-rata ± simpangan baku di seluruh seed, dengan nilai terbaik (best) di dalam kurung.")
    tabs = st.tabs(["Perbandingan A-E", "Efek ambang", "Waktu dan hyperparameter", "Seed utama"])
    with tabs[0]:
        if SUMM is None:
            st.info("Ringkasan beberapa seed belum ada.")
        else:
            n = int(SUMM["n_seed"].max())
            st.write(f"Jumlah seed: **{n}**")
            modes = ["t=0.5"] + [m for m in SUMM["threshold_mode"].unique() if m.startswith("fuzzy")]
            rows = []
            for (model, mode), g in SUMM.groupby(["model", "threshold_mode"], sort=False):
                if mode not in modes:
                    continue
                rows.append({"Model": model, "Cara membaca": "ambang 0,5" if mode == "t=0.5" else mode.replace("fuzzy: ", ""),
                             **{lab: fmt_row(g, m) for lab, m in (("Akurasi", "accuracy"), ("Precision", "precision"),
                                                                  ("Recall", "recall"), ("F1", "f1"), ("ROC-AUC", "roc_auc"),
                                                                  ("Tidak stabil terlewat", "fn"), ("Alarm palsu", "fp"))}})
            st.dataframe(pd.DataFrame(rows), hide_index=True)
            metrik = st.selectbox("Grafik metrik", ["f1", "recall", "accuracy", "precision", "fn", "fp"])
            sub = SUMM[(SUMM["metric"] == metrik) & (SUMM["threshold_mode"].isin(modes))]
            fig, ax = plt.subplots(figsize=(9, 3.6))
            ringkas = {"fuzzy: Alert = tidak stabil": "Alert=tidak stabil", "fuzzy: Alert = stabil": "Alert=stabil",
                       "fuzzy: Alert dikecualikan": "tanpa Alert"}
            lab = [f"E ({ringkas.get(mo, mo)})" if m.startswith("E") else m for m, mo in zip(sub["model"], sub["threshold_mode"])]
            cols = [MODEL_COLORS[min(ord(m[0]) - 65, 4)] for m in sub["model"]]
            ax.bar(range(len(sub)), sub["mean"], yerr=sub["std"], color=cols, capsize=3)
            ax.scatter(range(len(sub)), sub["best"], color="black", marker="_", s=250, label="best")
            ax.set_xticks(range(len(sub)), lab, rotation=25, ha="right", fontsize=8)
            ax.set_ylabel(metrik)
            if metrik not in ("fn", "fp"):
                bawah = max(0.0, float((sub["mean"] - sub["std"]).min()) - 0.03)
                ax.set_ylim(bawah, 1.0)
                ax.set_title(f"Sumbu y dipotong: {bawah:.2f} - 1,00", fontsize=9)
            ax.legend()
            show(fig)
            st.caption("Model E memiliki tiga cara membaca kategori Alert; 'Alert dikecualikan' hanya menilai kasus non-Alert "
                       "(lihat coverage di tab Seed utama).")
    with tabs[1]:
        st.write("Setiap model A-D dinilai pada ambang 0,5 dan pada **t\\*** (dipilih memakai F2 di data validasi). "
                 "Kenaikan recall pada t\\* datang dari ambang, bukan dari fuzzy.")
        eff = B["threshold_effect"]
        st.dataframe(eff[["model", "threshold_mode", "threshold", "accuracy", "precision", "recall", "f1", "fn", "fp"]]
                     .style.format({c: "{:.4f}" for c in ("threshold", "accuracy", "precision", "recall", "f1")}),
                     hide_index=True)
        if SUMM is not None:
            st.write("**Rata-rata di seluruh seed**")
            s = SUMM[(SUMM["threshold_mode"].isin(["t=0.5", "t*"])) & (SUMM["metric"].isin(["recall", "precision", "fn", "fp"]))]
            p = s.pivot_table(index=["model", "threshold_mode"], columns="metric", values="mean", sort=False)
            st.dataframe(p.style.format("{:.4f}"))
    with tabs[2]:
        t = MET[MET["split"] == "test"][["model", "n_features", "epochs_run", "search_secs", "train_secs"]].copy()
        t["Hyperparameter (h1, h2, lr, dropout)"] = [
            "{h1}, {h2}, {lr:.5f}, {dropout:.3f}".format(**B["models"][k][1]["params"]) for k in KEYS]
        t.columns = ["Model", "Fitur", "Epoch", "Waktu cari (dtk)", "Waktu latih (dtk)", "Hyperparameter (h1, h2, lr, dropout)"]
        st.dataframe(t.style.format({"Waktu cari (dtk)": "{:.1f}", "Waktu latih (dtk)": "{:.1f}"}), hide_index=True)
        st.caption("Model E memakai model D; fuzzy hanya menambah perhitungan yang sangat singkat.")
        if SEARCH is not None:
            st.write("**Waktu pencarian dan evaluasi tiap seed**")
            st.dataframe(SEARCH[["seed", "metode", "n_eval", "detik"]].style.format({"detik": "{:.1f}"}), hide_index=True)
    with tabs[3]:
        eff = B["threshold_effect"]
        a = eff[eff["threshold_mode"] == "t=0.5"][["model", "accuracy", "precision", "recall", "f1", "roc_auc", "fn", "fp"]]
        st.write("**A-D pada ambang 0,5**")
        st.dataframe(a.style.format({c: "{:.4f}" for c in ("accuracy", "precision", "recall", "f1", "roc_auc")}), hide_index=True)
        e = B["metrics_E"]
        e = e[e["split"] == "test"][["varian", "coverage", "accuracy", "precision", "recall", "f1", "roc_auc", "fn", "fp"]]
        st.write("**Model E** (tiga cara membaca Alert)")
        st.dataframe(e.style.format({c: "{:.4f}" for c in ("coverage", "accuracy", "precision", "recall", "f1", "roc_auc")}),
                     hide_index=True)


# ------------------------------------------------------------ navigasi
HALAMAN = {"Overview": page_overview, "Dataset Explorer": page_dataset, "GA Optimization": page_ga,
           "PSO Optimization": page_pso, "Neural Network": page_nn, "Fuzzy Inference": page_fuzzy,
           "Prediction / Simulation": page_prediksi, "Model Comparison": page_compare}
pilih = st.sidebar.radio("Halaman", list(HALAMAN))
HALAMAN[pilih]()
