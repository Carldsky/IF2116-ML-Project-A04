# IF2116 ML Project A04 – Prediksi Performance Index Mahasiswa

**Kelompok:** Performa Mahasiswa
**Anggota:** Edwin Valentino Tarigan (231111207), Steven David Malau (231111408), Eric Chandra (231110581)

Proyek regresi dengan classical machine learning untuk memperkirakan Performance Index (10–100) dari jam belajar, nilai
sebelumnya, jam tidur, jumlah latihan soal, dan keikutsertaan ekstrakurikuler.

## Hasil utama
Model final: **Linear Regression dengan 5 fitur asli**.

| Model | RMSE validasi silang | RMSE data uji | MAE data uji | R² data uji |
|---|---|---|---|---|
| Baseline: rata-rata | 19,187 | 19,301 | 16,253 | −0,001 |
| Baseline: hanya Previous Scores | 7,726 | 7,817 | 6,709 | 0,836 |
| **Linear Regression (final)** | **2,037** | **2,075** | **1,647** | **0,988** |

- Previous Scores dan Hours Studied adalah fitur yang paling berpengaruh.
- Fitur turunan, model yang lebih kompleks, dan tuning tidak menghasilkan model yang lebih baik daripada Linear Regression.
- RMSE model berada di dalam selang perkiraan noise data (1,87–2,07), jadi ruang perbaikannya kecil.
- Data uji pernah dipakai untuk melaporkan skor di Milestone 1. Pemilihan model hanya memakai validasi silang.

## Struktur
```
├── docs/             gambaran proyek, rumusan masalah, deskripsi dataset, referensi
├── data/             raw (asli), processed (latih/uji), external (kosong)
├── notebooks/        01–09, dijalankan berurutan
├── src/              modul yang dipakai semua notebook
├── experiments/      konfigurasi, ringkasan, dan RMSE per fold setiap eksperimen
├── results/          figures, tables, evaluation, error_analysis
├── models/           model final (.joblib) dan model_config.json
├── reports/          laporan tiap milestone, laporan final, arsip notebook lama
└── reproducibility/  versi library, random state, konfigurasi, cara menjalankan
```

## Menjalankan
```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace notebooks/0*.ipynb
```
Total sekitar 10 menit. Rinciannya ada di [`reproducibility/run_instructions.md`](reproducibility/run_instructions.md).

## Daftar eksperimen
| ID | Isi | Folder |
|---|---|---|
| E01–E02 | Baseline | `experiments/baseline` |
| E03–E08 | Model kandidat, parameter awal | `experiments/candidate_models` |
| E..-A sampai E..-D | Empat set fitur untuk lima model | `experiments/feature_experiments` |
| L1–L3 | Spline, fitur sebagai kategori, stacking (B1, B2, C di Milestone 4) | `experiments/feature_experiments/representasi_lanjutan` |
| T1–T6 | Model dengan tuning, nested CV (T5 dan T6 = B3 dan B4 di Milestone 4) | `experiments/hyperparameter_tuning` |

Dataset: [Student Performance (Multiple Linear Regression), Kaggle](https://www.kaggle.com/datasets/nikhil7280/student-performance-multiple-linear-regression)
