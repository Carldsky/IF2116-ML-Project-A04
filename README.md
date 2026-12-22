# IF2116 ML Project A04 – Prediksi Performance Index Mahasiswa

**Kelompok:** Performa Mahasiswa
**Kelas:** IF A Pagi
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
- Prediksi tidak andal jika salah satu dari kedua fitur itu kosong. Fungsi `periksa_input` menandai kasus seperti ini.
- Fitur turunan, model yang lebih kompleks, dan tuning tidak menghasilkan model yang lebih baik daripada Linear Regression.
- RMSE model berada di dalam selang perkiraan noise data (1,87–2,07), jadi ruang perbaikannya kecil.
- Data uji pernah dipakai untuk melaporkan skor di Milestone 1. Pemilihan model hanya memakai validasi silang.

## Milestone
| Milestone | Isi | Notebook | Laporan |
|---|---|---|---|
| M1 (UTS) | Data understanding, EDA, baseline, kandidat | `01`–`05`, arsip `main.ipynb` | `reports/M2` |
| M3 | Feature engineering dan selection | `03`, `06`, arsip | `reports/M3` |
| M4 | Model dan representasi lanjutan | `06`, arsip | `reports/M4` |
| M5 | Evaluasi diagnostik | arsip `milestone5_diagnostic_analysis.ipynb` | `reports/M5` |
| M6 | Hyperparameter tuning dan pemilihan model | `07`, `08`, arsip `milestone6_hyperparameter_tuning.ipynb` | `reports/M6` |
| M7 | Interpretasi, robustness, reproducibility | `09`, arsip `milestone7_explainability_reproducibility.ipynb` | `reports/M7` |
| Presentasi | Presentation report dan slide | – | `reports/final_report` |

Milestone 2 tidak memiliki tugas eksperimen terpisah, sehingga folder `reports/M2` berisi laporan Milestone 1.

## Struktur
```
├── docs/             gambaran proyek, rumusan masalah, deskripsi dataset, referensi
├── data/             raw (asli), processed (latih/uji), external (kosong)
├── notebooks/        01–09, dijalankan berurutan
├── src/              modul yang dipakai semua notebook
├── experiments/      konfigurasi, ringkasan, dan RMSE per fold setiap eksperimen
├── results/          figures, tables, evaluation, error_analysis
├── models/           model final (.joblib) dan model_config.json
├── reports/          laporan M2–M7, presentation report, slide, arsip notebook per milestone
└── reproducibility/  versi library, random state, konfigurasi, cara menjalankan
```

## Menjalankan
```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace notebooks/0*.ipynb
```
Total sekitar 12 menit. Rinciannya ada di [`reproducibility/run_instructions.md`](reproducibility/run_instructions.md).

## Daftar eksperimen
| ID | Isi | Folder |
|---|---|---|
| E01–E02 | Baseline | `experiments/baseline` |
| E03–E08 | Model kandidat, parameter awal | `experiments/candidate_models` |
| E..-A sampai E..-D | Empat set fitur untuk lima model | `experiments/feature_experiments` |
| L1–L3 | Spline, fitur sebagai kategori, stacking (B1, B2, C di Milestone 4) | `experiments/feature_experiments/representasi_lanjutan` |
| T1–T5 | Tuning Ridge, KNN, Random Forest, HistGradientBoosting, dan SVR (30 trial per model) | `experiments/hyperparameter_tuning` |

Dataset: [Student Performance (Multiple Linear Regression), Kaggle](https://www.kaggle.com/datasets/nikhil7280/student-performance-multiple-linear-regression)
