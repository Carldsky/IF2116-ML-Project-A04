# Random State

Semua proses acak memakai `RANDOM_STATE = 42` (didefinisikan di `src/data_preprocessing.py`).

| Proses | Lokasi |
|---|---|
| Pembagian data 80:20 | `data_preprocessing.split` |
| RepeatedKFold 5×5 (luar) | `evaluation.outer_cv` |
| KFold 5-fold (tuning), Random Search, Optuna | `models.TUNING_CV`, `evaluation.search` |
| KFold 3-fold (spline dan kategori) | `models._tuned` |
| Decision Tree, Random Forest, Gradient Boosting, HistGradientBoosting | `models.py` |
| Bootstrap data uji (2.000 ulangan) | `evaluation.bootstrap_ci` |
| Permutation importance dan learning curve | `notebooks/09_final_model_evaluation.ipynb` |
| Gangguan input (robustness) | `notebooks/09_final_model_evaluation.ipynb` |
| Simulasi duplikat | `notebooks/01_data_understanding.ipynb` |

Linear Regression, Ridge, KNN, dan SVR tidak memiliki unsur acak pada konfigurasi yang dipakai.
