import numpy as np
import pandas as pd
import pytest

from chiari_phenotypes import (agglomerative_agreement, bootstrap_stability, choose_k, data_driven_selection,
                               eligibility_filter, fit_kmodes, heat_kernel_knn_graph, laplacian_score,
                               make_synthetic_registry, match_clusters, quartile_categorize, relabel,
                               run_cohort, select_features, split_sites_by_volume)


def test_laplacian_score_prefers_structured_features():
    rng = np.random.default_rng(0)
    groups = np.repeat([0, 1], 100)
    structured = groups + rng.normal(0, 0.1, 200)     # follows the cluster structure
    noise = rng.normal(size=200)
    X = np.c_[structured, noise, groups + rng.normal(0, 0.1, 200)]
    s = laplacian_score(X)
    assert s[0] < s[1] and s[2] < s[1]                  # lower = better


def test_heat_kernel_graph_is_symmetric():
    W = heat_kernel_knn_graph(np.random.default_rng(0).normal(size=(30, 4)), k=5)
    assert (abs(W - W.T) > 1e-12).nnz == 0


def test_site_split_is_disjoint_and_balanced():
    sites = pd.Series(np.random.default_rng(0).choice(range(20), 500))
    a, b = split_sites_by_volume(sites)
    assert not set(a) & set(b) and set(a) | set(b) == set(sites)
    assert abs(sites.isin(a).sum() - sites.isin(b).sum()) < 150


def test_eligibility_filter_reasons():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"ok": rng.binomial(1, .4, 100).astype(float), "rare": np.r_[np.ones(2), np.zeros(98)],
                       "missing": np.r_[np.ones(10), np.full(90, np.nan)], "x": rng.normal(size=100)})
    df["x_copy"] = df["x"] * 2 + 1e-6
    kept, report = eligibility_filter(df)
    assert set(kept.columns) == {"ok", "x"}
    assert {"rare", "missing", "x_copy"} == set(report.index)


def test_quartiles_reuse_cut_points():
    a = pd.DataFrame({"v": np.arange(100.0)})
    qa, bins = quartile_categorize(a, ["v"])
    assert sorted(qa["v"].unique()) == [0, 1, 2, 3]
    qb, _ = quartile_categorize(pd.DataFrame({"v": [-5.0, 500.0]}), ["v"], bins=bins)
    assert qb["v"].tolist() == [0, 3]


def test_domain_rule_keeps_top_two_per_domain():
    imp = pd.Series({"a1": .9, "a2": .5, "a3": .4, "b1": .3, "b2": .2, "b3": .1}, name="laplacian_importance")
    t = data_driven_selection(imp, {k: k[0] for k in imp.index}, threshold=0.85, per_domain=2)
    assert set(t.index[t.selected]) == {"a1", "a2", "b1", "b2"}


def test_match_clusters_recovers_permutation():
    ref = pd.DataFrame([[1, 0], [0, 1], [-1, -1]], index=[0, 1, 2], columns=["f", "g"])
    other = ref.iloc[[2, 0, 1]].set_axis([0, 1, 2])
    m = match_clusters(ref, other)
    assert m == {0: 2, 1: 0, 2: 1}
    assert relabel(np.array([0, 1, 2]), m).tolist() == [2, 0, 1]


@pytest.fixture(scope="module")
def cohorts():
    reg = make_synthetic_registry(n_patients=500, random_state=2)
    a, b = split_sites_by_volume(reg.data["site"])
    I = reg.data[reg.data.site.isin(a)].drop(columns="site")
    E = reg.data[reg.data.site.isin(b)].drop(columns="site")
    return reg, I, E


def test_end_to_end(cohorts):
    reg, I, E = cohorts
    feats, table, report = select_features(I, reg.domains, reg.continuous, reg.survey_votes)
    assert "TetheredCord" in report.index and "CSFFlowPeakVelocity" in report.index
    assert all(f in I.columns for f in feats)
    ri = run_cohort(I, feats, reg.continuous)
    re_ = run_cohort(E, feats, reg.continuous, reference=ri)
    assert set(np.unique(ri.labels)) == set(np.unique(re_.labels)) == {0, 1, 2}
    assert ri.profiles.shape == (3, len(feats))
    assert {"F", "p"} <= set(ri.anova.columns)
    ks = choose_k(ri.X, ks=range(2, 5))
    assert list(ks.index) == [2, 3, 4]
    assert -1 <= agglomerative_agreement(ri.X, ri.labels) <= 1
    s = bootstrap_stability(ri.X, ri.labels, n_iter=3, n_jobs=1)
    assert len(s) == 3
