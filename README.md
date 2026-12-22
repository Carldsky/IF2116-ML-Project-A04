## Project-ID : A04
## Nama Kelompok : Performa Mahasiswa
## Anggota :
### Edwin Valentino Tarigan 231111207
### Steven David Malau 231111408
### Eric Chandra 231110581

Rumusan Masalah : Capaian akademik biasanya baru diketahui setelah ujian, padahal pada saat itu sudah terlambat untuk memberi pendampingan. Data seperti jam belajar, nilai sebelumnya, jam tidur, dan jumlah latihan soal sebenarnya sudah tersedia lebih awal. Pertanyaannya adalah seberapa akurat data tersebut dapat dipakai untuk memperkirakan capaian akhir.

Tujuan Proyek : 
1.	Membangun model regresi yang galat prediksinya lebih kecil secara bermakna daripada baseline.
2.	Mengidentifikasi fitur yang paling berpengaruh terhadap Performance Index.
3.	Menyiapkan alur eksperimen yang dapat direproduksi sebagai dasar final project UAS.

# Milestone 1 (UTS) – Prediksi Performance Index Mahasiswa

Proyek regresi dengan classical machine learning untuk memprediksi **Performance Index** (skala 10–100) dari kebiasaan belajar mahasiswa.

## Dataset

- Nama: Student Performance (Multiple Linear Regression)
- Sumber: https://www.kaggle.com/datasets/nikhil7280/student-performance-multiple-linear-regression
- File: `Student_Performance.csv` (10.000 baris, 6 kolom)
- Jika file tidak disertakan, unduh dari tautan di atas lalu letakkan di folder yang sama dengan `main.ipynb`.

## Struktur folder

```
Prediksi_Performance_Index_Mahasiswa/
├── main.ipynb                         # Milestone 1 (UTS): seluruh eksperimen (bagian 0–13)
├── milestone3_feature_engineering.ipynb  # Milestone 3: feature analysis, engineering, selection
├── milestone4_advanced_model.ipynb       # Milestone 4: model dan representasi lanjutan
├── Student_Performance.csv    # dataset
├── requirements.txt
├── README.md
└── outputs/                   # dibuat otomatis saat main.ipynb dijalankan
    ├── figures/               # 9 grafik EDA dan evaluasi
    ├── tabel_hasil_eksperimen.csv
    ├── log_eksperimen.csv
    ├── ... (CSV ringkasan lainnya)
    ├── milestone3/            # hasil Milestone 3 (tabel 01–11 + 6 grafik)
    └── milestone4/            # hasil Milestone 4 (tabel 01–09 + 3 grafik)
```

## Cara menjalankan

**Jupyter / VS Code**

```bash
pip install -r requirements.txt
jupyter notebook
```

Waktu eksekusi sekitar 30 detik untuk `main.ipynb` dan sekitar 4 menit untuk notebook Milestone 3, dan sekitar 10–15 menit untuk notebook Milestone 4. Notebook Milestone 3 dan 4 membaca beberapa file hasil milestone sebelumnya di `outputs/`, jadi folder `outputs/` jangan dihapus. Seluruh hasil memakai `random_state = 42`, sehingga angka akan sama setiap kali dijalankan dengan versi library yang sama (lihat `outputs/versi_lingkungan.txt`).

## Pemetaan laporan ke kode dan artefak

| Bagian laporan | Bagian di `main.ipynb` | Artefak di `outputs/` |
|---|---|---|
| B. Dataset & data understanding | 1, 2 | `ringkasan_kualitas_data.csv`, `cek_rentang_nilai.csv` |
| C. EDA | 4 | `eda_*.csv`, `figures/01`–`06` |
| D. Preprocessing & pencegahan leakage | 2, 3, 5 | `info_pembagian_data.csv` |
| E. Feature engineering | 6 | baris E09–E11 di `tabel_hasil_eksperimen.csv` |
| F. Baseline & model kandidat | 7 | `tabel_hasil_eksperimen.csv` |
| G. Desain evaluasi | 3, 8, 9 | `hasil_validasi_silang.csv` |
| H. Hasil & analisis | 9, 10, 11 | `tabel_hasil_eksperimen.csv`, `ringkasan_residual.csv`, `koefisien_linear_regression.csv`, `permutation_importance.csv`, `figures/07`–`09` |
| I. Catatan eksperimen | 12 | `log_eksperimen.csv` |

## Daftar eksperimen

| ID | Model | Jenis |
|---|---|---|
| E01 | Dummy Regressor (mean) | Baseline |
| E02 | Linear Regression, hanya Previous Scores | Baseline |
| E03 | Linear Regression | Kandidat |
| E04 | Ridge Regression | Kandidat |
| E05 | KNN Regressor | Kandidat |
| E06 | Decision Tree | Kandidat |
| E07 | Random Forest | Kandidat |
| E08 | Gradient Boosting | Kandidat |
| E09 | Linear Regression + fitur interaksi & rasio | Feature engineering |
| E10 | Linear Regression + polinomial derajat 2 | Feature engineering |
| E11 | Random Forest + fitur interaksi & rasio | Feature engineering |

# Milestone 3 – Feature Analysis, Feature Engineering, dan Feature Selection

Notebook: `milestone3_feature_engineering.ipynb` · Hasil: `outputs/milestone3/`

Data latih, pembagian data (`random_state = 42`), dan model kandidat sama dengan Milestone 1. Data uji **tidak dipakai** di Milestone 3 dan disimpan untuk evaluasi final.

## Desain eksperimen

| Eksperimen | Set fitur | Jumlah fitur |
|---|---|---|
| A – Original | 5 fitur asli | 5 |
| B – Engineered | Fitur asli + Hours_x_PrevScores, Papers_per_Hour, Hours_Squared, PrevScores_Squared | 9 |
| C – Selected | Fitur asli → correlation-based selection | 2 |
| D – Engineered + Selected | Fitur B → correlation-based selection | 4 |

- Model: Linear Regression, Ridge, KNN, Random Forest, Gradient Boosting (parameter sama dengan Milestone 1)
- Validasi: RepeatedKFold 5-fold × 5 ulangan pada data latih, fold sama untuk semua eksperimen
- Metrik: RMSE (utama), MAE, R², jumlah fitur, waktu latih; uji berpasangan *corrected resampled t-test*
- Feature engineering dan feature selection berada di dalam `Pipeline` (tanpa data leakage)

## Hasil utama (RMSE validasi silang)

| Model | A | B | C | D |
|---|---|---|---|---|
| Linear Regression | **2,0370** | 2,0382 | 2,2098 | 2,1773 |
| Ridge | **2,0370** | 2,0383 | 2,2098 | 2,1773 |
| KNN | 3,0030 | 2,7234 | **2,3798** | 2,4882 |
| Random Forest | 2,3511 | **2,3294** | 2,4168 | 2,4840 |
| Gradient Boosting | **2,1139** | 2,1493 | 2,2632 | 2,2422 |

Keputusan: fitur asli (A) + Linear Regression dibawa ke tahap berikutnya.

## Pemetaan laporan Milestone 3 ke notebook dan artefak

| Bagian laporan | Bagian notebook | Artefak di `outputs/milestone3/` |
|---|---|---|
| 1–2. Overview & review eksperimen sebelumnya | M3-1 | `01_review_milestone1.csv` |
| 3. Dataset & karakteristik fitur | M3-2a | `02_profil_fitur.csv`, `figures/01_distribusi_fitur.png` |
| 4. Feature analysis | M3-2b, M3-2c | `03_relevansi_fitur.csv`, `04_masalah_fitur.csv`, `figures/02_relevansi_fitur.png` |
| 5. Feature engineering (sebelum/sesudah) | M3-3 | `05_dokumentasi_feature_engineering.csv`, `figures/03_korelasi_fitur_engineering.png` |
| 6. Feature selection | M3-4, M3-4b | `06_hasil_feature_selection.csv`, `07_kurva_selectkbest.csv`, `figures/04_kurva_selectkbest.png` |
| 7–8. Desain & eksperimen perbandingan | M3-5, M3-5b | `08_hasil_eksperimen_ABCD.csv`, `08b_rmse_per_fold.csv`, `09_uji_berpasangan_vs_A.csv`, `figures/05`–`06` |
| 9–10. Hasil & keputusan | M3-6 | `10_set_fitur_terbaik_per_model.csv` |
| Catatan eksperimen | M3-6 | `11_log_eksperimen_m3.csv`, `versi_lingkungan.txt` |

# Milestone 4 – Advanced Model Development

Notebook: `milestone4_advanced_model.ipynb` · Hasil: `outputs/milestone4/`

Membandingkan model terbaik sebelumnya dengan model dan representasi data baru, memakai data latih, pembagian fold, dan metrik yang sama dengan Milestone 3. Data uji **belum dipakai** dan disimpan untuk evaluasi final di P12.

## Desain eksperimen

| ID | Pendekatan | Jenis |
|---|---|---|
| A | Linear Regression, 5 fitur asli | Model terbaik sebelumnya (baseline) |
| B1 | Spline kubik + Ridge | Representasi baru |
| B2 | Fitur diskret sebagai kategori (one-hot) + Ridge | Representasi baru |
| B3 | HistGradientBoosting (tuned) | Model lanjutan |
| B4 | SVR kernel RBF (tuned) | Model lanjutan |
| C | Stacking Linear Regression + HistGradientBoosting | Kombinasi model |

- Validasi: nested CV, dengan luar RepeatedKFold 5×5 (fold sama dengan Milestone 3) dan dalam GridSearchCV 3-fold untuk tuning
- Metrik: RMSE (utama), MAE, R²; konsistensi dengan uji berpasangan *corrected resampled t-test*; kompleksitas dengan jumlah kolom, ukuran model, dan waktu latih

## Hasil utama (RMSE validasi silang)

| ID | Pendekatan | RMSE | Selisih vs A | Fold lebih baik dari A |
|---|---|---|---|---|
| **A** | **Linear Regression, 5 fitur asli** | **2,0370** | – | – |
| C | Stacking LR + HGB | 2,0372 | +0,0002 (p = 0,77) | 17/25 |
| B2 | Fitur diskret sebagai kategori + Ridge | 2,0405 | +0,0035 | 0/25 |
| B1 | Spline + Ridge | 2,0406 | +0,0036 | 0/25 |
| B4 | SVR RBF (tuned) | 2,0530 | +0,0160 | 0/25 |
| B3 | HistGradientBoosting (tuned) | 2,1024 | +0,0654 | 0/25 |

Rekomendasi untuk P12: Linear Regression dengan 5 fitur asli sebagai model final, dengan stacking (C) sebagai pembanding.

## Pemetaan laporan Milestone 4 ke notebook dan artefak

| Bagian laporan | Bagian notebook | Artefak di `outputs/milestone4/` |
|---|---|---|
| 1–2. Keterbatasan & kebutuhan pengembangan | M4-1 | `01_keterbatasan_model_sebelumnya.csv` |
| 3. Dokumentasi model dan representasi | M4-2 | – |
| 4–5. Desain & hasil perbandingan | M4-3, M4-4 | `02_hasil_eksperimen.csv`, `02b_rmse_per_fold.csv`, `03_parameter_terpilih.csv`, `04_uji_berpasangan_vs_A.csv`, `figures/01`–`02` |
| 6. Konsistensi & kompleksitas | M4-4, M4-5 | `04_uji_berpasangan_vs_A.csv`, `05_kompleksitas_model.csv`, `05b_bobot_stacking.csv` |
| 7. Residual per kelompok | M4-6 | `06_residual_per_previous_scores.csv`, `07_residual_per_hours_studied.csv`, `figures/03_residual_per_kelompok.png` |
| 8–10. Analisis & rekomendasi P12 | M4-7 | `08_tabel_perbandingan_akhir.csv` |
| Catatan eksperimen | M4-7 | `09_log_eksperimen_m4.csv`, `versi_lingkungan.txt` |
