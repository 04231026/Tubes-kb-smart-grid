"""
train.py - menjalankan SELURUH pipeline tanpa Colab.

Contoh:
    python train.py --data data/Data_for_UCI_named.csv --mode cepat --out artifacts
    python train.py --data data/Data_for_UCI_named.csv --mode lengkap      # untuk angka laporan
    python train.py --data data/Data_for_UCI_named.csv --mode uji          # hanya mencoba (1-3 menit)

Hasilnya (model, ambang, metrik, riwayat GA/PSO per seed, prediksi) disimpan di folder --out
dan dibaca oleh dashboard (streamlit run app.py).
"""
import argparse
import time

from src import PRESETS, run_all


def main():
    ap = argparse.ArgumentParser(description="Latih seluruh pipeline Smart Grid Stability.")
    ap.add_argument("--data", default="data/Data_for_UCI_named.csv", help="lokasi file CSV dataset")
    ap.add_argument("--mode", default="cepat", choices=list(PRESETS), help="uji | cepat | lengkap")
    ap.add_argument("--out", default="artifacts", help="folder hasil")
    ap.add_argument("--seeds", type=int, nargs="*", default=None, help="daftar seed (bawaan: sesuai mode)")
    ap.add_argument("--no-alpha", action="store_true", help="lewati uji sensitivitas alpha GA (lebih cepat)")
    a = ap.parse_args()

    t0 = time.time()
    run_all(a.data, a.mode, a.out, a.seeds, verbose=True, extras=not a.no_alpha)
    print(f"\nSelesai dalam {(time.time() - t0) / 60:.1f} menit. Hasil tersimpan di '{a.out}/'.")
    print("Jalankan dashboard dengan:  streamlit run app.py")


if __name__ == "__main__":
    main()
