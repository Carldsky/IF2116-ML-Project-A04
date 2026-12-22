"""Definisi semua model dan eksperimen."""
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


def tuning():
    """Model yang di-tuning dengan GridSearchCV 3-fold di dalam setiap fold latih (nested CV)."""
    rs = RANDOM_STATE
    return {
        "T1": ("Ridge (tuned)", _tuned(_p(Ridge()), {"model__alpha": [0.01, 0.1, 1.0, 10.0, 100.0]})),
        "T2": ("KNN (tuned)", _tuned(_p(KNeighborsRegressor()),
               {"model__n_neighbors": [5, 10, 20, 40], "model__weights": ["uniform", "distance"]})),
        "T3": ("Decision Tree (tuned)", _tuned(_p(DecisionTreeRegressor(random_state=rs)),
               {"model__max_depth": [6, 8, 10, 12], "model__min_samples_leaf": [1, 5, 10, 20]})),
        "T4": ("Random Forest (tuned)", _tuned(_p(RandomForestRegressor(n_estimators=100, random_state=rs)),
               {"model__min_samples_leaf": [1, 5, 10], "model__max_features": [0.6, 1.0]})),
        "T5": ("HistGradientBoosting (tuned)", _tuned(
               _p(HistGradientBoostingRegressor(max_iter=300, random_state=rs)),
               {"model__learning_rate": [0.05, 0.1], "model__max_leaf_nodes": [7, 15, 31]})),
        "T6": ("SVR RBF (tuned)", _tuned(_p(SVR(kernel="rbf", epsilon=1.0)),
               {"model__C": [10, 100], "model__gamma": ["scale", 0.05]}))}


def final_model():
    return _p(LinearRegression())
