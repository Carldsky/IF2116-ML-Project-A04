"""Seleksi fitur berbasis korelasi, dipakai di dalam pipeline (dipelajari dari fold latih saja)."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class CorrelationSelector(TransformerMixin, BaseEstimator):
    """Buang fitur redundan (|r| antarfitur > redundancy), lalu fitur lemah (|r| target < relevance)."""

    def __init__(self, redundancy=0.90, relevance=0.05):
        self.redundancy = redundancy
        self.relevance = relevance

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        r_y = np.array([abs(np.corrcoef(X[:, j], y)[0, 1]) for j in range(X.shape[1])])
        r_xx = np.abs(np.corrcoef(X, rowvar=False))
        keep = np.ones(X.shape[1], dtype=bool)
        for j in np.argsort(-r_y):  # fitur terkuat diperiksa lebih dulu
            if not keep[j]:
                continue
            for k in range(X.shape[1]):
                if k != j and keep[k] and r_xx[j, k] > self.redundancy and r_y[k] <= r_y[j]:
                    keep[k] = False
        self.support_ = keep & (r_y >= self.relevance)
        self.r_target_ = r_y
        return self

    def transform(self, X):
        return np.asarray(X)[:, self.support_]
