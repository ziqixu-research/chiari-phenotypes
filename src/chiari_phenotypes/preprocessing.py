"""Cohort split and feature preparation (Methods: Study Population, Feature Selection).

* :func:`split_sites_by_volume` - split a multicentre registry *by enrolment site*
  into internal (discovery) and external (validation) cohorts with comparable
  centre volumes, so no site contributes to both.
* :func:`eligibility_filter` - remove features with > 80% missing values, a
  positive rate < 5% (binary features), or |Pearson r| > 0.95 with an earlier feature.
* :func:`quartile_categorize` - convert continuous features to quartile categories
  (0-3) so every feature is categorical, as required by K-modes.
* :func:`impute_mode` - fill remaining missing values with each column's mode.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import pandas as pd

__all__ = ["split_sites_by_volume", "eligibility_filter", "quartile_categorize", "impute_mode",
           "is_binary"]


def split_sites_by_volume(sites: pd.Series, random_state: int = 0) -> tuple[list, list]:
    """Assign whole sites to internal / external cohorts with balanced centre volumes.

    Sites are ranked by enrolment volume and assigned in pairs: within each pair
    of similarly sized sites, one goes to each cohort at random.  Returns
    ``(internal_sites, external_sites)``.
    """
    rng = np.random.default_rng(random_state)
    ranked = sites.value_counts().index.tolist()
    internal, external = [], []
    for i in range(0, len(ranked), 2):
        pair = ranked[i:i + 2]
        rng.shuffle(pair)
        internal.append(pair[0])
        if len(pair) > 1:
            external.append(pair[1])
    return internal, external


def is_binary(s: pd.Series) -> bool:
    return set(pd.unique(s.dropna())) <= {0, 1}


def eligibility_filter(df: pd.DataFrame, max_missing: float = 0.8, min_positive: float = 0.05,
                       max_corr: float = 0.95) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Drop ineligible features; returns ``(filtered_df, report)`` where ``report``
    gives the reason each dropped feature was removed."""
    reasons = {}
    for c in df.columns:
        s = df[c]
        if s.isna().mean() > max_missing:
            reasons[c] = f"missing > {max_missing:.0%}"
        elif is_binary(s) and s.mean() < min_positive:
            reasons[c] = f"positive rate < {min_positive:.0%}"
    keep = [c for c in df.columns if c not in reasons]
    corr = df[keep].corr().abs()
    for j, c in enumerate(keep):
        if c in reasons:
            continue
        for prev in keep[:j]:
            if prev not in reasons and corr.loc[prev, c] > max_corr:
                reasons[c] = f"|r| > {max_corr} with {prev}"
                break
    report = pd.DataFrame({"reason": pd.Series(reasons, dtype=object)})
    return df[[c for c in df.columns if c not in reasons]], report


def quartile_categorize(df: pd.DataFrame, columns: Iterable[str], n: int = 4,
                        bins: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Replace continuous columns with quartile codes 0..n-1.

    Pass ``bins`` from a previous call to apply the *same* cut points to another
    cohort; otherwise quartiles are computed from ``df``.  Returns ``(df, bins)``.
    """
    out, bins = df.copy(), dict(bins or {})
    for c in columns:
        if c not in bins:
            edges = np.unique(np.nanquantile(df[c], np.linspace(0, 1, n + 1)))
            edges[0], edges[-1] = -np.inf, np.inf
            bins[c] = edges
        out[c] = pd.cut(df[c], bins[c], labels=False, include_lowest=True)
    return out, bins


def impute_mode(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing values with the most frequent value of each column."""
    return df.fillna(df.mode(dropna=True).iloc[0]).astype(int)
