# Smart Grid Stability Assessment – Hybrid AI (GA + PSO + Neural Network + Fuzzy)

Kelompok A2 | TE2514031 Tugas Besar Kecerdasan Buatan | Gasal 2026/2027

Memprediksi kestabilan jaringan listrik cerdas (`stable` / `unstable`) dan memberi tingkat **Grid risk**
(Secure, Alert, Unstable, Critical). Dataset: *Electrical Grid Stability Simulated Data*,
UCI Machine Learning Repository (ID 471), 10.000 baris. Letakkan file `Data_for_UCI_named.csv` di folder `data/`
(unduh dari halaman dataset UCI).

## Model

| Kode | Model |
|---|---|
| A | Baseline NN |
| B | GA + NN |
| C | PSO + NN |
| D | GA + PSO + NN |
| E | **GA + PSO + NN + Fuzzy** (probabilitas Model D masuk ke FIS 4 kategori) |

Neural Network (MLP) ditulis dari nol dengan NumPy. FIS Mamdani memakai tiga input kontinu: probabilitas
unstable Model D, ketidakpastian (simpangan baku probabilitas antar-model), dan rata-rata tau.

## Struktur

```
.
├── app.py                 # Dashboard Streamlit (8 halaman)
├── train.py               # menjalankan seluruh pipeline tanpa Colab
├── src/
│   ├── data.py            # konstanta, cleaning, split, scaler, validasi input
│   ├── nn.py              # MLP dari nol, metrik
│   ├── ga.py              # Genetic Algorithm (seleksi fitur)
│   ├── pso.py             # Particle Swarm Optimization (hyperparameter)
│   ├── fuzzy.py           # ambang batas + FIS Mamdani 4 kategori + uji fuzzy
│   └── pipeline.py        # Model E, multi-seed, simpan/muat, predict_batch, what-if
├── data/                  # Data_for_UCI_named.csv
├── artifacts/             # model (.npz), config.json, CSV hasil
├── notebooks/             # notebook Colab (simpan dengan output)
├── requirements.txt
└── README.md
```

## Cara menjalankan

```bash
pip install -r requirements.txt
python train.py --data data/Data_for_UCI_named.csv --mode lengkap     # latih (atau pakai notebook Colab)
streamlit run app.py                                                   # dashboard
```

Mode: `uji` (1-3 menit, hanya mencoba), `cepat` (sekitar 10-15 menit), `lengkap` (5 seed, untuk angka laporan).
Alternatif: jalankan notebook di Google Colab, unduh `paket_dashboard.zip`, lalu ekstrak `src/` dan `artifacts/` di sini.

## Deploy (Streamlit Community Cloud)

1. Unggah semua berkas (termasuk `artifacts/`; ukurannya kecil) ke repositori GitHub publik.
2. Buat aplikasi di Streamlit Community Cloud dengan file utama `app.py`.
3. Buka URL di jendela Incognito untuk memastikan dapat diakses tanpa izin.
4. Pastikan repositori bebas password, token, atau file rahasia (`.gitignore` sudah mengecualikan `.env` dan
   `.streamlit/secrets.toml`). Versi library yang dipakai tercatat di `artifacts/config.json`; kunci versi di
   `requirements.txt` dengan `pip freeze` setelah deploy berhasil.

## Catatan metodologi

- Kolom `stab` **tidak** dipakai sebagai fitur (tandanya menentukan label). Ia hanya dipakai sebagai nilai pembanding.
- GA, PSO, dan semua ambang batas fuzzy memakai data **validation**; data **test** hanya untuk penilaian akhir.
- Efek ambang dipisahkan: model A-D dinilai pada t = 0,5 dan pada t* (dipilih memakai F2 di validation).
- Hasil dilaporkan sebagai best, mean, dan std pada beberapa seed; riwayat GA/PSO, fitur, hyperparameter, dan waktu
  dicatat per seed.

## Anggota dan peran

| Nama | NIM | Peran |
|---|---|---|
| _isi_ | _isi_ | _isi_ |
