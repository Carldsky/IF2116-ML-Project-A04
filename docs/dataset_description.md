# Dataset Description

- Nama: Student Performance (Multiple Linear Regression)
- Sumber: https://www.kaggle.com/datasets/nikhil7280/student-performance-multiple-linear-regression
- File: `data/raw/Student_Performance.csv`, 10.000 baris, 6 kolom, tanpa missing value

| Kolom | Tipe | Rentang | Keterangan |
|---|---|---|---|
| Hours Studied | bilangan bulat | 1–9 | Jam belajar |
| Previous Scores | bilangan bulat | 40–99 | Nilai ujian sebelumnya |
| Extracurricular Activities | kategori | Yes/No | Ikut kegiatan ekstrakurikuler |
| Sleep Hours | bilangan bulat | 4–9 | Jam tidur per hari |
| Sample Question Papers Practiced | bilangan bulat | 0–9 | Jumlah latihan soal |
| Performance Index (target) | bilangan bulat | 10–100 | Indeks capaian akademik |

Setelah 127 duplikat persis dihapus, tersisa 9.873 baris: 7.898 data latih dan 1.975 data uji (`random_state = 42`).

## Catatan
Setiap fitur tersebar hampir merata, antarfitur hampir tidak berkorelasi, dan hubungannya dengan target hampir linear
sempurna. Pola ini jarang ditemui pada data mahasiswa nyata, sehingga hasil proyek tidak dapat langsung
digeneralisasi ke mahasiswa sebenarnya.
