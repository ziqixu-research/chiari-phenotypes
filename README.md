# Presenting Phenotypes of Chiari-1 Malformation with Syringomyelia

[![Paper](https://img.shields.io/badge/Neurosurgery-2025-blue)](https://doi.org/10.1227/neu.0000000000003249)
[![Tests](https://github.com/ziqixu-research/chiari-phenotypes/actions/workflows/tests.yml/badge.svg)](https://github.com/ziqixu-research/chiari-phenotypes/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Data: 100% synthetic](https://img.shields.io/badge/data-100%25%20synthetic-orange)](#synthetic-data-only)

<a id="synthetic-data-only"></a>

> [!IMPORTANT]
> **All data in this repository are synthetic. No patient data are included.**
> Every data set used by the code, tests and notebooks is generated at run time by `make_synthetic_registry()` in
> [`chiari_phenotypes.synthetic`](src/chiari_phenotypes/synthetic.py); synthetic patient IDs start with `SYN`.
> The generator's settings come from aggregate statistics reported in the published paper (e.g. cohort size,
> outcome prevalence) or were chosen for illustration; no patient-level records from the PRSRC registry were used.
> Results computed on these data illustrate the method and **do not reproduce the paper's findings**.

Reference implementation of

> **Using Artificial Intelligence to Identify Three Presenting Phenotypes of Chiari Type-1 Malformation and Syringomyelia**
> Vivek Prakash Gupta\*, **Ziqi Xu\***, Jacob K. Greenberg, Jennifer Mae Strahle, Gabriel Haller, Thanda Meehan, Ashley Roberts, David D. Limbrick Jr, Chenyang Lu
> *Neurosurgery* 96(6):1341–1352, 2025. [doi:10.1227/neu.0000000000003249](https://doi.org/10.1227/neu.0000000000003249)
> <sub>\* co-first authors</sub>

Chiari type-1 malformation with syringomyelia (CM1 + SM) presents very differently from child to child. Using 1,340 patients from the Park-Reeves Syringomyelia Research Consortium, we combined a **data-driven feature selection process with clinician expertise** and **K-modes clustering** to identify three reproducible presenting phenotypes:

| Phenotype | Characteristics |
|---|---|
| **Cluster 1** | older at CM1 diagnosis, more (occipital) headaches, greater tonsillar descent, small syrinx, fewer comorbidities |
| **Cluster 2** | younger at diagnosis, hydrocephalus, bulbar symptoms, congenital/newborn issues, prior neurosurgery |
| **Cluster 3** | largest syrinx, scoliosis and spine disorders, motor deficits, fewer headaches, less tonsillar ectopia |

```mermaid
flowchart LR
    R[(Registry<br/>42 sites)] -->|split by site| I[Internal cohort]
    R -->|split by site| E[External cohort]
    I --> F[Eligibility filter<br/>missing &gt;80%, positive &lt;5%, r &gt;0.95]
    F --> L[Laplacian score<br/>≥0.85 or top-2 per domain]
    S[Clinician survey] --> U
    L --> U[Selected features]
    U --> K1[K-modes, k=3] --> P1[Phenotypes]
    U --> K2[K-modes, k=3<br/>run independently] --> P2[Phenotypes]
    E --> K2
    P1 <-->|compare profiles| P2
```

## Installation

```bash
git clone https://github.com/ziqixu-research/chiari-phenotypes.git
cd chiari-phenotypes
pip install -e ".[examples]"
```

Dependencies: NumPy, pandas, SciPy, scikit-learn and [`kmodes`](https://github.com/nicodv/kmodes).

## Quick start

```python
from chiari_phenotypes import (make_synthetic_registry, split_sites_by_volume,
                               select_features, run_cohort, choose_k, bootstrap_stability)

reg = make_synthetic_registry()                          # synthetic multicentre registry
internal_sites, external_sites = split_sites_by_volume(reg.data["site"])
internal = reg.data[reg.data.site.isin(internal_sites)].drop(columns="site")
external = reg.data[reg.data.site.isin(external_sites)].drop(columns="site")

features, table, filtered = select_features(internal, reg.domains, reg.continuous, reg.survey_votes)
ri = run_cohort(internal, features, reg.continuous, k=3)                   # discovery
rx = run_cohort(external, features, reg.continuous, k=3, reference=ri)     # independent replication

ri.profiles        # standardised feature means per cluster
ri.anova           # one-way ANOVA across clusters
```

## Examples

| Notebook | What it shows |
|---|---|
| [`01_quickstart.ipynb`](examples/01_quickstart.ipynb) | Site-based split, eligibility filter, Laplacian scores, domain rule, clinician survey, K-modes clusters |
| [`02_paper_analyses.ipynb`](examples/02_paper_analyses.ipynb) | Choosing k (Davies–Bouldin, Calinski–Harabasz, silhouette), ANOVA, internal vs external cluster profiles, agreement with agglomerative clustering, bootstrap stability |

Notebooks are provided without outputs; run them to generate the tables and figures (the analyses notebook writes figures to `docs/`).

## Method details

| Step | Implementation |
|---|---|
| Cohort split | whole enrolment sites assigned to internal or external cohorts, balancing centre volume (`split_sites_by_volume`) |
| Eligibility | drop features with > 80% missing, < 5% positive rate, or \|r\| > 0.95 with another feature |
| Encoding | continuous features → quartile categories; remaining missing values → mode |
| Laplacian score | kNN graph (k = 10), heat kernel `exp(-d / 2t²)` with t = number of features; independent NumPy implementation of He et al. (2005) with the same settings the original analysis used in [scikit-feature](https://github.com/jundongl/scikit-feature). Reported as importance = 1 − score |
| Data-driven selection | importance ≥ 0.85, plus the top 2 features of every clinical domain |
| Clinician selection | features chosen by ≥ 25 of 46 survey respondents, added if not already selected |
| Clustering | `kmodes.KModes(n_clusters=3, init="Huang", n_init=5)` |
| Choice of k | Davies–Bouldin, Calinski–Harabasz and silhouette (Hamming distance) for k = 2–10 |
| Robustness | agreement with Ward agglomerative clustering; bootstrap resampling (10,000 in the paper) with adjusted Rand index |
| Profiles | standardised means per cluster, one-way ANOVA; external clusters matched to internal ones by profile (Hungarian algorithm) |

The Laplacian-importance threshold of 0.85 depends on the data set; when few or no features reach it, selection is driven by the top-2-per-domain rule.

## Data availability

The PRSRC registry is not public. All examples use a synthetic registry (`chiari_phenotypes.synthetic`) with a similar structure (1,340 patients from 37 sites, presenting features grouped into clinical domains, missing values, site effects, a clinician survey) and three built-in phenotypes. Running the pipeline on synthetic data illustrates the method; it **does not reproduce the numbers in the paper**.

## Repository layout

```
src/chiari_phenotypes/
  preprocessing.py   site-based split, eligibility filter, quartile encoding, imputation
  selection.py       heat-kernel kNN graph, Laplacian score, domain rule, clinician survey
  clustering.py      K-modes, choice of k, agglomerative agreement, bootstrap stability, ANOVA, profile matching
  pipeline.py        select_features / run_cohort
  synthetic.py       synthetic multicentre registry
examples/            Jupyter notebooks
tests/               unit tests (pytest)
```

## Citation

```bibtex
@article{gupta2025chiari,
  title   = {Using Artificial Intelligence to Identify Three Presenting Phenotypes of
             Chiari Type-1 Malformation and Syringomyelia},
  author  = {Gupta, Vivek Prakash and Xu, Ziqi and Greenberg, Jacob K. and Strahle, Jennifer Mae and
             Haller, Gabriel and Meehan, Thanda and Roberts, Ashley and Limbrick, David D. and Lu, Chenyang},
  journal = {Neurosurgery},
  volume  = {96},
  number  = {6},
  pages   = {1341--1352},
  year    = {2025},
  doi     = {10.1227/neu.0000000000003249},
  note    = {Gupta and Xu contributed equally}
}
```

Methods and software this work builds on:

```bibtex
@inproceedings{he2005laplacian,
  title     = {Laplacian Score for Feature Selection},
  author    = {He, Xiaofei and Cai, Deng and Niyogi, Partha},
  booktitle = {Advances in Neural Information Processing Systems (NIPS)},
  year      = {2005}
}

@article{li2017feature,
  title   = {Feature Selection: A Data Perspective},
  author  = {Li, Jundong and Cheng, Kewei and Wang, Suhang and Morstatter, Fred and Trevino, Robert P. and
             Tang, Jiliang and Liu, Huan},
  journal = {ACM Computing Surveys},
  volume  = {50},
  number  = {6},
  pages   = {1--45},
  year    = {2017},
  note    = {scikit-feature: \url{https://github.com/jundongl/scikit-feature}}
}

@article{huang1998extensions,
  title   = {Extensions to the k-Means Algorithm for Clustering Large Data Sets with Categorical Values},
  author  = {Huang, Zhexue},
  journal = {Data Mining and Knowledge Discovery},
  volume  = {2},
  number  = {3},
  pages   = {283--304},
  year    = {1998}
}

@misc{devos_kmodes,
  title        = {kmodes: Python implementations of the k-modes and k-prototypes clustering algorithms},
  author       = {de Vos, Nelis J.},
  howpublished = {\url{https://github.com/nicodv/kmodes}}
}

@article{pedregosa2011scikit,
  title   = {Scikit-learn: Machine Learning in {P}ython},
  author  = {Pedregosa, F. and Varoquaux, G. and Gramfort, A. and others},
  journal = {Journal of Machine Learning Research},
  volume  = {12},
  pages   = {2825--2830},
  year    = {2011}
}
```

## Acknowledgements

* [scikit-feature](https://github.com/jundongl/scikit-feature) (Li et al., 2017; GPL-2.0): computed the Laplacian scores in the original analysis. This package includes an independent implementation of the published formula and no scikit-feature code.
* [kmodes](https://github.com/nicodv/kmodes) (N. J. de Vos, MIT): K-modes clustering.
* The Park-Reeves Syringomyelia Research Consortium investigators.

Developed at the [AI for Health Institute](https://aihealth.wustl.edu/) and the Department of Neurosurgery, Washington University in St. Louis.
