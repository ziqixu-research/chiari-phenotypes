"""K-modes phenotyping, choice of k, stability and cluster profiling.

* :func:`fit_kmodes` - K-modes (Huang, 1998) via the ``kmodes`` package
  (https://github.com/nicodv/kmodes) with Huang initialisation, as in the paper.
* :func:`choose_k` - Davies-Bouldin, Calinski-Harabasz and silhouette scores for
  k = 2..10.  The silhouette uses the Hamming distance, i.e. the simple-matching
  dissimilarity that K-modes itself minimises.
* :func:`agglomerative_agreement` - agreement (ARI) with Ward agglomerative
  clustering, an alternative algorithm.
* :func:`bootstrap_stability` - refit K-modes on bootstrap resamples and compare
  with the original assignment of the resampled patients (adjusted Rand index);
  the paper used 10,000 resamples.
* :func:`cluster_profiles` / :func:`anova_by_cluster` - standardised feature means
  per cluster and one-way ANOVA across clusters.
* :func:`match_clusters` - align cluster labels between the internal and external
  cohorts by matching their profiles (Hungarian algorithm).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from kmodes.kmodes import KModes
from scipy.optimize import linear_sum_assignment
from scipy.stats import f_oneway
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score,
                             silhouette_score)

__all__ = ["fit_kmodes", "choose_k", "agglomerative_agreement", "bootstrap_stability", "cluster_profiles",
           "anova_by_cluster", "match_clusters", "relabel"]


def fit_kmodes(X: pd.DataFrame, k: int = 3, init: str = "Huang", n_init: int = 5,
               random_state: int = 0) -> np.ndarray:
    """Cluster labels from K-modes (settings of the original analysis)."""
    km = KModes(n_clusters=k, init=init, n_init=n_init, random_state=random_state, verbose=0)
    return km.fit_predict(np.asarray(X))


def choose_k(X: pd.DataFrame, ks=range(2, 11), **kmodes_kw) -> pd.DataFrame:
    """Internal validity indices for each k (lower DB, higher CH and silhouette are better)."""
    Xv = np.asarray(X)
    rows = []
    for k in ks:
        lab = fit_kmodes(X, k, **kmodes_kw)
        rows.append({"k": k,
                     "davies_bouldin": davies_bouldin_score(Xv, lab),
                     "calinski_harabasz": calinski_harabasz_score(Xv, lab),
                     "silhouette": silhouette_score(Xv, lab, metric="hamming")})
    return pd.DataFrame(rows).set_index("k")


def agglomerative_agreement(X: pd.DataFrame, labels: np.ndarray, k: int = 3) -> float:
    """ARI between K-modes labels and Ward agglomerative clustering on standardised features."""
    Xs = (X - X.mean()) / X.std().replace(0, 1)
    agg = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(Xs.to_numpy())
    return adjusted_rand_score(labels, agg)


def bootstrap_stability(X: pd.DataFrame, labels: np.ndarray, k: int = 3, n_iter: int = 10_000,
                        n_init: int = 5, random_state: int = 0, n_jobs: int = -1) -> np.ndarray:
    """ARI between original labels and labels refit on each bootstrap resample."""
    Xv = np.asarray(X)
    rng = np.random.default_rng(random_state)
    draws = [rng.integers(0, len(Xv), len(Xv)) for _ in range(n_iter)]

    def one(i, idx):
        new = KModes(n_clusters=k, init="Huang", n_init=n_init, random_state=i, verbose=0).fit_predict(Xv[idx])
        return adjusted_rand_score(labels[idx], new)

    return np.array(Parallel(n_jobs=n_jobs)(delayed(one)(i, idx) for i, idx in enumerate(draws)))


def cluster_profiles(X: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """Mean of each standardised feature per cluster (rows = clusters)."""
    Xs = (X - X.mean()) / X.std().replace(0, 1)
    return Xs.groupby(np.asarray(labels)).mean()


def anova_by_cluster(X: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """One-way ANOVA of every standardised feature across clusters."""
    Xs = (X - X.mean()) / X.std().replace(0, 1)
    labels = np.asarray(labels)
    rows = {}
    for c in X.columns:
        groups = [Xs.loc[labels == g, c].to_numpy() for g in np.unique(labels)]
        F, p = f_oneway(*groups)
        rows[c] = {"F": F, "p": p}
    return pd.DataFrame(rows).T.sort_values("p")


def match_clusters(reference: pd.DataFrame, other: pd.DataFrame) -> dict:
    """Map each cluster in ``other`` to the closest cluster in ``reference`` (by profile distance)."""
    cols = reference.columns.intersection(other.columns)
    cost = np.linalg.norm(reference[cols].to_numpy()[:, None] - other[cols].to_numpy()[None], axis=2)
    r, c = linear_sum_assignment(cost)
    return {other.index[j]: reference.index[i] for i, j in zip(r, c)}


def relabel(labels: np.ndarray, mapping: dict) -> np.ndarray:
    return np.vectorize(mapping.get)(labels)
