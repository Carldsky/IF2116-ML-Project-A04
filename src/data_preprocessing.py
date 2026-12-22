"""Pembacaan, pembersihan, pembagian data, dan preprocessor."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RAW_FILE = ROOT / "data" / "raw" / "Student_Performance.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
EXP_DIR = ROOT / "experiments"
RESULTS_DIR = ROOT / "results"
MODEL_DIR = ROOT / "models"

RANDOM_STATE = 42
TEST_SIZE = 0.20

TARGET = "Performance Index"
NUMERIC = ["Hours Studied", "Previous Scores", "Sleep Hours", "Sample Question Papers Practiced"]
DISCRETE = ["Hours Studied", "Sleep Hours", "Sample Question Papers Practiced"]
CATEGORICAL = ["Extracurricular Activities"]
FEATURES = NUMERIC + CATEGORICAL

EXPECTED_RANGE = {
    "Hours Studied": (1, 9), "Previous Scores": (40, 99), "Sleep Hours": (4, 9),
    "Sample Question Papers Practiced": (0, 9), "Performance Index": (10, 100),
}


def load_raw():
    if not RAW_FILE.exists():
        raise FileNotFoundError(f"Dataset tidak ditemukan: {RAW_FILE}. Lihat data/README.md.")
    return pd.read_csv(RAW_FILE)


def clean(df):
    """Hapus duplikat persis SEBELUM split agar baris kembar tidak masuk ke latih dan uji sekaligus."""
    return df.drop_duplicates().reset_index(drop=True)


def split(df):
    """Pembagian 80:20, identik dengan Milestone 1, 3, dan 4."""
    return train_test_split(df[FEATURES], df[TARGET], test_size=TEST_SIZE, random_state=RANDOM_STATE)


def load_split():
    return split(clean(load_raw()))


def estimate_noise(df):
    """Simpangan baku target di antara baris berfitur identik (pooled), dengan selang kepercayaan 95%."""
    g = df.groupby(FEATURES)[TARGET]
    kembar = g.transform("size") > 1
    sisa = (df[TARGET] - g.transform("mean"))[kembar]
    n_grup = df[kembar].groupby(FEATURES).ngroups
    dof = int(kembar.sum()) - n_grup
    ss = float((sisa ** 2).sum())
    return {"Kelompok": n_grup, "Baris": int(kembar.sum()), "Std noise": np.sqrt(ss / dof),
            "Batas bawah 95%": np.sqrt(ss / stats.chi2.ppf(0.975, dof)),
            "Batas atas 95%": np.sqrt(ss / stats.chi2.ppf(0.025, dof))}


def _cat():
    return Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                     ("oh", OneHotEncoder(drop="if_binary", handle_unknown="ignore"))])


def _num():
    return Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])


def standard_preprocessor(numeric=None):
    return ColumnTransformer([("num", _num(), numeric or NUMERIC), ("cat", _cat(), CATEGORICAL)])


def spline_preprocessor():
    spl = Pipeline([("imp", SimpleImputer(strategy="median")),
                    ("spline", SplineTransformer(degree=3, knots="uniform"))])
    return ColumnTransformer([("spl", spl, NUMERIC), ("cat", _cat(), CATEGORICAL)])


def categorical_preprocessor():
    disk = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                     ("oh", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("disk", disk, DISCRETE), ("prev", _num(), ["Previous Scores"]),
                              ("cat", _cat(), CATEGORICAL)])
