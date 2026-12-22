# Problem Formulation

## Masalah
Capaian akademik biasanya baru diketahui setelah ujian, padahal pada saat itu sudah terlambat untuk memberi pendampingan.
Data seperti jam belajar, nilai sebelumnya, jam tidur, dan jumlah latihan soal sudah tersedia lebih awal.

## Tujuan
1. Membangun model regresi yang galat prediksinya lebih kecil secara bermakna daripada baseline.
2. Mengidentifikasi fitur yang paling berpengaruh terhadap Performance Index.
3. Menyiapkan alur eksperimen yang dapat direproduksi.

## Pertanyaan proyek
1. Seberapa akurat Performance Index dapat diperkirakan dari data yang tersedia sebelum ujian?
2. Fitur mana yang paling berpengaruh terhadap prediksi?
3. Apakah fitur turunan, model yang lebih kompleks, atau tuning memberi perbaikan yang berarti dibanding model linear?

## Formulasi
Regresi. Masukan: 4 fitur numerik dan 1 fitur kategorikal. Keluaran: Performance Index (10–100). Metrik utama: RMSE.
