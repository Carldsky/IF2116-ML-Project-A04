"""Validasi silang, uji berpasangan, bootstrap, dan penyimpanan hasil eksperimen."""
import json
from collections import Counter

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, RepeatedKFold, cross_validate

from .data_preprocessing import EXP_DIR, RANDOM_STATE

N_SPLITS, N_REPEATS = 5, 5
SCORING = {"RMSE": "neg_root_mean_squared_error", "MAE": "neg_mean_absolute_error", "R2": "r2"}


def outer_cv():
    return RepeatedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=RANDOM_STATE)


def run_experiments(daftar, X, y, n_jobs=2):
    """daftar: {ID: (nama, estimator)}. Mengembalikan ringkasan, RMSE per fold, dan parameter terpilih."""
    ringkas, fold, param = [], [], []
    for eid, (nama, est) in daftar.items():
        grid = isinstance(est, GridSearchCV)
        s = cross_validate(est, X, y, cv=outer_cv(), scoring=SCORING, return_train_score=True,
                           return_estimator=grid, n_jobs=n_jobs)
        r = -s["test_RMSE"]
        ringkas.append({"ID": eid, "Model": nama, "CV RMSE": r.mean(), "CV RMSE std": r.std(),
                        "CV MAE": -s["test_MAE"].mean(), "CV R2": s["test_R2"].mean(),
                        "Train RMSE": -s["train_RMSE"].mean(), "Waktu latih (detik/fold)": s["fit_time"].mean()})
        fold += [{"ID": eid, "Fold": i, "RMSE": v} for i, v in enumerate(r)]
        if grid:
            pilihan = Counter(json.dumps({k.split("__")[-1]: v for k, v in e.best_params_.items()})
                              for e in s["estimator"])
            param += [{"ID": eid, "Model": nama, "Parameter": p, "Dipilih (dari 25 fold)": n}
                      for p, n in pilihan.most_common()]
        print(f"{eid} {nama:42s} RMSE = {r.mean():.4f} ± {r.std():.4f}", flush=True)
    return pd.DataFrame(ringkas), pd.DataFrame(fold), pd.DataFrame(param)


def save_experiment(folder, ringkas, fold, param=None, config=None):
    d = EXP_DIR / folder
    d.mkdir(parents=True, exist_ok=True)
    ringkas.round(4).to_csv(d / "hasil.csv", index=False)
    fold.round(6).to_csv(d / "rmse_per_fold.csv", index=False)
    if param is not None and len(param):
        param.to_csv(d / "parameter_terpilih.csv", index=False)
    if config is not None:
        (d / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")


def corrected_ttest(a, b, n_total):
    """Corrected resampled t-test (Nadeau & Bengio, 2003) untuk selisih b - a pada fold yang sama."""
    d = np.asarray(b) - np.asarray(a)
    n_test = n_total // N_SPLITS
    se = np.sqrt((1 / len(d) + n_test / (n_total - n_test)) * d.var(ddof=1))
    t = d.mean() / se if se > 0 else 0.0
    return {"Selisih RMSE": d.mean(), "Fold lebih baik": int((d < 0).sum()), "t": t,
            "p": 2 * stats.t.sf(abs(t), df=len(d) - 1)}


def metrics(y, pred):
    return {"MAE": mean_absolute_error(y, pred), "RMSE": root_mean_squared_error(y, pred),
            "R2": r2_score(y, pred)}


def bootstrap_ci(y, pred, n=2000):
    """Selang kepercayaan 95% (persentil) dari pengambilan ulang baris data uji."""
    rng = np.random.default_rng(RANDOM_STATE)
    y, pred = np.asarray(y), np.asarray(pred)
    s = pd.DataFrame([metrics(y[i], pred[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(n))])
    return s.quantile([0.025, 0.975])
