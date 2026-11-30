"""Data-driven + clinician-guided K-modes phenotyping of Chiari-1 malformation with syringomyelia.

Reference implementation for:
    Gupta VP*, Xu Z*, Greenberg JK, Strahle JM, Haller G, Meehan T, Roberts A,
    Limbrick DD Jr, Lu C. "Using Artificial Intelligence to Identify Three Presenting
    Phenotypes of Chiari Type-1 Malformation and Syringomyelia." Neurosurgery
    96(6):1341-1352, 2025. https://doi.org/10.1227/neu.0000000000003249
    (* co-first authors)
"""

from .clustering import (agglomerative_agreement, anova_by_cluster, bootstrap_stability, choose_k,
                         cluster_profiles, fit_kmodes, match_clusters, relabel)
from .pipeline import PhenotypingResult, prepare, run_cohort, select_features
from .preprocessing import eligibility_filter, impute_mode, quartile_categorize, split_sites_by_volume
from .selection import (clinician_selection, data_driven_selection, heat_kernel_knn_graph, laplacian_importance,
                        laplacian_score)
from .synthetic import PHENOTYPES, SyntheticRegistry, make_synthetic_registry

__version__ = "0.1.0"

__all__ = [
    "make_synthetic_registry", "SyntheticRegistry", "PHENOTYPES",
    "split_sites_by_volume", "eligibility_filter", "quartile_categorize", "impute_mode",
    "heat_kernel_knn_graph", "laplacian_score", "laplacian_importance", "data_driven_selection",
    "clinician_selection", "select_features", "prepare", "run_cohort", "PhenotypingResult",
    "fit_kmodes", "choose_k", "agglomerative_agreement", "bootstrap_stability", "cluster_profiles",
    "anova_by_cluster", "match_clusters", "relabel",
]
