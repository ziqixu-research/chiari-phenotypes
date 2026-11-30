"""End-to-end phenotyping pipeline: internal discovery, external replication."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer

from .clustering import anova_by_cluster, cluster_profiles, fit_kmodes, match_clusters, relabel
from .preprocessing import eligibility_filter, impute_mode, quartile_categorize
from .selection import clinician_selection, data_driven_selection, laplacian_importance

__all__ = ["PhenotypingResult", "select_features", "prepare", "run_cohort"]


def select_features(internal: pd.DataFrame, domains: dict, continuous: list, survey_votes: pd.Series,
                    threshold: float = 0.85, per_domain: int = 2, min_votes: int = 25):
    """Eligibility filter -> Laplacian importance -> domain rule -> add clinician picks.

    Uses the internal cohort only.  Returns ``(features, selection_table, filter_report)``.
    """
    eligible, report = eligibility_filter(internal)
    cont = [c for c in continuous if c in eligible]
    cat, _ = quartile_categorize(eligible, cont)
    imputed = pd.DataFrame(KNNImputer(n_neighbors=5).fit_transform(cat), index=cat.index, columns=cat.columns)
    importance = laplacian_importance(imputed)
    table = data_driven_selection(importance, domains, threshold, per_domain)
    data_driven = table.index[table["selected"]].tolist()
    clinician = [f for f in clinician_selection(survey_votes, min_votes) if f in eligible]
    features = data_driven + [f for f in clinician if f not in data_driven]
    table["clinician_survey"] = table.index.isin(clinician)
    return features, table, report


def prepare(df: pd.DataFrame, features: list, continuous: list) -> pd.DataFrame:
    """Quartile-code continuous features (cut points from this cohort) and mode-impute."""
    cat, _ = quartile_categorize(df[features], [c for c in continuous if c in features])
    return impute_mode(cat)


@dataclass
class PhenotypingResult:
    X: pd.DataFrame            # categorical model input
    labels: np.ndarray         # cluster label per patient
    profiles: pd.DataFrame     # standardised feature means per cluster
    anova: pd.DataFrame        # F and p per feature


def run_cohort(df: pd.DataFrame, features: list, continuous: list, k: int = 3,
               reference: PhenotypingResult | None = None) -> PhenotypingResult:
    """Cluster one cohort.  If ``reference`` is given (the internal result), cluster
    labels are renumbered to match the reference clusters with the closest profiles."""
    X = prepare(df, features, continuous)
    labels = fit_kmodes(X, k)
    profiles = cluster_profiles(X, labels)
    if reference is not None:
        mapping = match_clusters(reference.profiles, profiles)
        labels = relabel(labels, mapping)
        profiles = cluster_profiles(X, labels)
    return PhenotypingResult(X, labels, profiles, anova_by_cluster(X, labels))
