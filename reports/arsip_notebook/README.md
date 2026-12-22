# Arsip notebook milestone

Notebook setiap milestone. Milestone 1, 3, dan 4 adalah versi asli yang tidak diubah:

- `main.ipynb`: Milestone 1 (UTS)
- `milestone3_feature_engineering.ipynb`: Milestone 3
- `milestone4_advanced_model.ipynb`: Milestone 4
- `milestone5_diagnostic_analysis.ipynb`: Milestone 5
- `milestone6_hyperparameter_tuning.ipynb`: Milestone 6, gabungan `notebooks/07` dan `08`
- `milestone7_explainability_reproducibility.ipynb`: Milestone 7, salinan `notebooks/09`

Notebook Milestone 6 dan 7 memakai `src/` dan menyimpan hasil ke `experiments/`, `results/`, dan `models/` di folder utama.
Jika kodenya diubah, ubah juga notebook asalnya di `notebooks/`.

Untuk menjalankan Milestone 1–5, salin `data/raw/Student_Performance.csv` ke folder ini.

Angka di `notebooks/01`–`09` memakai RepeatedKFold 5×5 untuk semua model. Milestone 1 memakai satu putaran 5-fold,
jadi skor validasinya sedikit berbeda (contoh: Linear Regression 2,0375 dan 2,0370).
