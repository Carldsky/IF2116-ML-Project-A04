"""Definisi semua model, search space, dan eksperimen."""
import numpy as np
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (GradientBoostingRegressor, HistGradientBoostingRegressor,
                              RandomForestRegressor, StackingRegressor)
from sklearn.linear_model import LinearRegression, Ridge, RidgeCV
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from .data_preprocessing import (NUMERIC, RANDOM_STATE, categorical_preprocessor, spline_preprocessor,
                                 standard_preprocessor)
from .feature_engineering import NEW_FEATURES, add_features
from .feature_selection import CorrelationSelector

INNER_SPLITS = 3


def _p(model, prep=None):
    return Pipeline([("prep", prep or standard_preprocessor()), ("model", model)])


def baselines():
    satu = ColumnTransformer([("ps", "passthrough", ["Previous Scores"])])
    return {"E01": ("Dummy (rata-rata)", _p(DummyRegressor())),
            "E02": ("Linear Regression, hanya Previous Scores", _p(LinearRegression(), satu))}


def candidates():
    """Model kandidat dengan parameter awal yang sama seperti Milestone 1."""
    rs = RANDOM_STATE
    return {"E03": ("Linear Regression", _p(LinearRegression())),
            "E04": ("Ridge", _p(Ridge(alpha=1.0))),
            "E05": ("KNN", _p(KNeighborsRegressor(n_neighbors=10))),
            "E06": ("Decision Tree", _p(DecisionTreeRegressor(max_depth=8, random_state=rs))),
            "E07": ("Random Forest", _p(RandomForestRegressor(n_estimators=200, random_state=rs))),
            "E08": ("Gradient Boosting", _p(GradientBoostingRegressor(random_state=rs)))}


def feature_set_pipeline(feature_set, model):
    """A: asli, B: + fitur turunan, C: asli lalu seleksi, D: turunan lalu seleksi."""
    langkah = []
    if feature_set in "BD":
        langkah.append(("fe", FunctionTransformer(add_features)))
    langkah.append(("prep", standard_preprocessor(NUMERIC + NEW_FEATURES if feature_set in "BD" else NUMERIC)))
    if feature_set in "CD":
        langkah.append(("sel", CorrelationSelector()))
    return Pipeline(langkah + [("model", model)])


def _tuned(pipe, grid):
    inner = KFold(n_splits=INNER_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    return GridSearchCV(pipe, grid, cv=inner, scoring="neg_root_mean_squared_error", n_jobs=1)


def advanced():
    """Representasi baru dan kombinasi model (B1, B2, dan C pada Milestone 4)."""
    hgb = HistGradientBoostingRegressor(learning_rate=0.1, max_leaf_nodes=15, max_iter=300,
                                        random_state=RANDOM_STATE)
    return {
        "L1": ("Spline + Ridge", _tuned(_p(Ridge(), spline_preprocessor()),
               {"prep__spl__spline__n_knots": [3, 4, 5], "model__alpha": [0.1, 1.0, 10.0]})),
        "L2": ("Fitur diskret sebagai kategori + Ridge", _tuned(_p(Ridge(), categorical_preprocessor()),
               {"model__alpha": [0.1, 1.0, 10.0]})),
        "L3": ("Stacking LR + HistGB", _p(StackingRegressor(
               [("lr", LinearRegression()), ("hgb", hgb)], final_estimator=RidgeCV(), cv=5)))}


# ---------- Milestone 6: hyperparameter tuning ----------
N_TRIAL = 30          # anggaran percobaan yang sama untuk setiap kandidat
TUNING_CV = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

_HGB = lambda **k: HistGradientBoostingRegressor(random_state=RANDOM_STATE, early_stopping=False, **k)
_RF = lambda **k: RandomForestRegressor(random_state=RANDOM_STATE, **k)

SEARCH_SPACE = {
    "T1": {"model": "Ridge", "metode": "Grid Search", "buat": lambda **k: Ridge(**k),
           "ruang": {"alpha": np.logspace(-3, 3, 30).tolist()}},
    "T2": {"model": "KNN", "metode": "Grid Search", "buat": lambda **k: KNeighborsRegressor(**k),
           "ruang": {"n_neighbors": [5, 10, 15, 20, 30], "weights": ["uniform", "distance"], "p": [1, 2, 3]}},
    "T3": {"model": "Random Forest", "metode": "Random Search", "buat": _RF,
           "ruang": {"n_estimators": [100, 200, 300], "max_depth": [8, 10, 12, 15, 20, None],
                     "min_samples_leaf": stats.randint(1, 21), "max_features": stats.uniform(0.4, 0.6)}},
    "T4": {"model": "HistGradientBoosting", "metode": "Optuna (TPE)", "buat": _HGB,
           "ruang": {"learning_rate": ("log", 0.01, 0.3), "max_leaf_nodes": ("int", 3, 31), "max_iter": ("int", 100, 600),
                     "min_samples_leaf": ("int", 5, 100), "l2_regularization": ("log", 1e-3, 10.0)}},
    "T5": {"model": "SVR (RBF)", "metode": "Optuna (TPE)", "buat": lambda **k: SVR(kernel="rbf", **k),
           "ruang": {"C": ("log", 1.0, 300.0), "gamma": ("log", 1e-3, 0.5), "epsilon": ("float", 0.1, 2.0)}},
}


def tuned_pipeline(eid, params):
    """Pipeline kandidat dengan parameter tertentu."""
    return _p(SEARCH_SPACE[eid]["buat"](**params))


def final_model():
    return _p(LinearRegression())
