"""Combined data-driven and clinician-driven feature selection (Fig. 1 of the paper).

Data-driven step - Laplacian score
    The Laplacian score (He, Cai & Niyogi, NeurIPS 2005) measures how well a
    feature preserves the local neighbourhood structure of the data:

        L_r = (f~_r' L f~_r) / (f~_r' D f~_r)        (lower = more structure preserved)

    on a k-nearest-neighbour graph with heat-kernel weights.  The original analysis
    computed it with scikit-feature (Li et al., 2017;
    https://github.com/jundongl/scikit-feature, GPL-2.0).  This module is an
    independent NumPy implementation of the published formula (no scikit-feature
    code is included) that uses the same graph settings: a Euclidean kNN graph
    (k = 10), heat-kernel weights ``exp(-d / (2 t^2))`` with ``t`` equal to the
    number of features, symmetrised by taking the maximum.  The paper reports
    ``1 - L_r`` ("Laplacian importance"); features with importance >= 0.85 are kept,
    plus the top 2 features of every clinical domain.

Clinician-driven step
    Features chosen by at least ``min_votes`` clinicians in an investigator survey
    are added if the data-driven step did not already select them.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import pairwise_distances

__all__ = ["heat_kernel_knn_graph", "laplacian_score", "laplacian_importance", "data_driven_selection",
           "clinician_selection"]


def heat_kernel_knn_graph(X: np.ndarray, k: int = 10, t: float | None = None) -> sparse.csr_matrix:
    """Symmetric kNN affinity matrix with heat-kernel weights (scikit-feature ``construct_W``)."""
    X = np.asarray(X, float)
    n = len(X)
    t = float(X.shape[1]) if t is None else t
    D = pairwise_distances(X)
    idx = np.argsort(D, axis=1)[:, : k + 1]                 # includes the point itself
    rows = np.repeat(np.arange(n), k + 1)
    vals = np.exp(-np.take_along_axis(D, idx, axis=1).ravel() / (2 * t * t))
    W = sparse.csr_matrix((vals, (rows, idx.ravel())), shape=(n, n))
    return W.maximum(W.T)


def laplacian_score(X: np.ndarray, W: sparse.spmatrix | None = None, k: int = 10) -> np.ndarray:
    """Laplacian score of every column of ``X`` (lower = better)."""
    X = np.asarray(X, float)
    W = heat_kernel_knn_graph(X, k) if W is None else W
    d = np.asarray(W.sum(axis=1)).ravel()
    dX = d @ X
    D_prime = (X * (d[:, None] * X)).sum(0) - dX ** 2 / d.sum()
    W_prime = (X * (W @ X)).sum(0) - dX ** 2 / d.sum()
    D_prime = np.where(D_prime < 1e-12, 1e4, D_prime)
    return 1 - W_prime / D_prime


def laplacian_importance(X: pd.DataFrame, k: int = 10) -> pd.Series:
    """``1 - Laplacian score`` per feature (higher = preserves structure better)."""
    Xs = (X - X.mean()) / X.std().replace(0, 1)
    return pd.Series(1 - laplacian_score(Xs.to_numpy(), k=k), index=X.columns, name="laplacian_importance")


def data_driven_selection(importance: pd.Series, domains: Mapping[str, str], threshold: float = 0.85,
                          per_domain: int = 2) -> pd.DataFrame:
    """Keep features with importance >= ``threshold`` plus the top ``per_domain`` of each domain.

    Returns a table with each feature's domain, importance and why it was selected.
    """
    t = importance.to_frame().assign(domain=importance.index.map(domains))
    t["rank_in_domain"] = t.groupby("domain")["laplacian_importance"].rank(ascending=False, method="first")
    t["above_threshold"] = t["laplacian_importance"] >= threshold
    t["top_in_domain"] = t["rank_in_domain"] <= per_domain
    t["selected"] = t["above_threshold"] | t["top_in_domain"]
    return t.sort_values(["domain", "rank_in_domain"])


def clinician_selection(votes: pd.Series, min_votes: int = 25) -> list[str]:
    """Features chosen by at least ``min_votes`` survey respondents."""
    return votes[votes >= min_votes].sort_values(ascending=False).index.tolist()
