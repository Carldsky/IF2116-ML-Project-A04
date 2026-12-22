# Cara Menjalankan

## 1. Persiapan
```bash
git clone https://github.com/Carldsky/Prediksi_Performance_Index_Mahasiswa.git
cd Prediksi_Performance_Index_Mahasiswa
python -m venv .venv
# Windows: .venv\Scripts\activate     Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```
Untuk angka yang persis sama, pakai versi library di `environment.txt`. Berkas `linear_regression.joblib` juga sebaiknya
dibuka dengan versi scikit-learn yang sama.

## 2. Menjalankan eksperimen
Buka folder `notebooks/` lalu jalankan notebook **berurutan dari 01 sampai 09** (Run All). Lewat terminal:
```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/0*.ipynb
```

| Notebook | Perkiraan waktu (2 core CPU) | Keluaran |
|---|---|---|
| 01–04 | kurang dari 1 menit | `results/tables`, `results/figures`, `data/processed`, `experiments/baseline` |
| 05 | sekitar 1 menit | `experiments/candidate_models` |
| 06 | sekitar 3 menit | `experiments/feature_experiments` |
| 07 | sekitar 6–7 menit | `experiments/hyperparameter_tuning` |
| 08 | sekitar 15 detik | `experiments/model_comparison` |
| 09 | sekitar 20 detik | `results/evaluation`, `results/error_analysis`, `models/` |

Notebook 07–09 membaca hasil notebook sebelumnya, jadi urutannya tidak boleh dibalik.

## 3. Memakai model final
Jalankan dari folder utama repository:
```python
import joblib, pandas as pd
model = joblib.load("models/final_model/linear_regression.joblib")
data = pd.DataFrame([{"Hours Studied": 7, "Previous Scores": 80, "Sleep Hours": 7,
                      "Sample Question Papers Practiced": 5, "Extracurricular Activities": "Yes"}])
print(model.predict(data))   # sekitar 72,3
```

Untuk memeriksa input sebelum prediksi, pakai `periksa_input` di `src/evaluation.py`. Fungsi ini menandai Previous Scores atau
Hours Studied yang kosong dan nilai di luar rentang data latih.
