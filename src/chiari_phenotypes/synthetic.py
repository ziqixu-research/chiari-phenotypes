"""Synthetic multicentre Chiari-1 + syringomyelia registry.

The Park-Reeves Syringomyelia Research Consortium registry is not public.  This
module generates a **fully synthetic** registry with a similar structure
(about 1,340 patients from 37 enrolment sites; demographic, history, examination
and imaging variables grouped into clinical domains; missing values; site
effects) so the whole phenotyping pipeline runs end to end.  **No real patient
data is used.**

Three latent presenting phenotypes are built in, following the paper's
descriptions:

* ``headache``   - older at diagnosis, occipital/Valsalva headache, greater tonsillar
  descent, small syrinx, few comorbidities;
* ``congenital`` - younger at diagnosis, hydrocephalus, newborn/fetal issues,
  bulbar symptoms (swallowing, gag, sleep apnea), prior neurosurgery, mostly male;
* ``syrinx_spine`` - largest syrinx, scoliosis and spine disorders, motor and
  sensory deficits, fewer headaches, less tonsillar descent.

Noise features, rare features (< 5% positive), a mostly missing feature and a
near-duplicate measurement are included so the eligibility filters have work to do.
A synthetic clinician survey (46 respondents) is also provided.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = ["SyntheticRegistry", "make_synthetic_registry", "PHENOTYPES"]

PHENOTYPES = ("headache", "congenital", "syrinx_spine")
_MIX = np.array([0.38, 0.36, 0.26])

# binary features: domain, P(positive) for (headache, congenital, syrinx_spine)
_BINARY = {
    "Gender_male": ("Demographics", (0.40, 0.62, 0.45)),
    "Headache": ("Headache", (0.88, 0.35, 0.30)),
    "OccipitalSuboccipital": ("Headache", (0.78, 0.20, 0.18)),
    "HeadacheWithValsalva": ("Headache", (0.60, 0.10, 0.10)),
    "DifficultySwallowing": ("Bulbar", (0.05, 0.55, 0.07)),
    "WeakGagReflex": ("Bulbar", (0.03, 0.45, 0.05)),
    "SleepApnea": ("Bulbar", (0.08, 0.60, 0.10)),
    "Hoarseness": ("Bulbar", (0.04, 0.35, 0.04)),
    "KnownHydrocephalus": ("Neurological history", (0.03, 0.58, 0.06)),
    "PreviousNeurosurgicalProcedure": ("Neurological history", (0.05, 0.55, 0.10)),
    "PreviousBrainInjury": ("Neurological history", (0.04, 0.09, 0.05)),
    "OtherNewbornIssues": ("Perinatal", (0.08, 0.65, 0.10)),
    "FetalComplications": ("Perinatal", (0.06, 0.50, 0.08)),
    "Prematurity": ("Perinatal", (0.07, 0.26, 0.08)),
    "KnownMedicalComorbidity": ("Comorbidities", (0.20, 0.72, 0.32)),
    "KnownCraniofacialAnomalies": ("Comorbidities", (0.04, 0.35, 0.05)),
    "KnownNeurologicalDiseases": ("Comorbidities", (0.05, 0.22, 0.09)),
    "Allergies": ("Comorbidities", (0.26, 0.30, 0.26)),
    "OtherBrainSpineAbnormalities": ("Comorbidities", (0.08, 0.22, 0.16)),
    "RelativeNeurologicDisease": ("Family history", (0.12, 0.13, 0.12)),
    "RelativesRheumatologyAutoimmune": ("Family history", (0.07, 0.07, 0.07)),
    "Scoliosis": ("Spine", (0.08, 0.16, 0.78)),
    "KnownSpineColumnDisorder": ("Spine", (0.10, 0.18, 0.72)),
    "Kyphosis": ("Spine", (0.03, 0.06, 0.40)),
    "UpperExtremityWeakness": ("Motor", (0.05, 0.12, 0.58)),
    "LowerExtremityWeakness": ("Motor", (0.04, 0.10, 0.32)),
    "AbnormalDeepTendonReflexes": ("Motor", (0.10, 0.15, 0.60)),
    "GaitAbnormality": ("Motor", (0.05, 0.11, 0.26)),
    "UpperExtremityNumbness": ("Sensory", (0.10, 0.08, 0.55)),
    "DissociatedSensoryLoss": ("Sensory", (0.05, 0.05, 0.42)),
    "Papilledema": ("Ophthalmologic", (0.07, 0.08, 0.04)),
    "Nystagmus": ("Ophthalmologic", (0.05, 0.32, 0.06)),
    "AgeAppropriateOrientation": ("Development", (0.97, 0.80, 0.95)),
    "DevelopmentalDelay": ("Development", (0.04, 0.50, 0.07)),
    "NauseaVomiting": ("Gastrointestinal", (0.30, 0.38, 0.08)),
    "Dizziness": ("Other symptoms", (0.40, 0.10, 0.10)),
    "TetheredCord": ("Spine", (0.02, 0.03, 0.03)),            # rare -> filtered out
}
# continuous features: domain, mean per phenotype, SD, (low, high) clip
_CONTINUOUS = {
    "Chiari1DiagnosisAge": ("Demographics", (12.0, 4.0, 9.0), 3.5, (0, 21)),
    "SyrinxAPDiameter": ("Syrinx imaging", (4.2, 4.6, 9.0), 1.6, (3, 20)),
    "SyrinxTransverseDiameter": ("Syrinx imaging", (5.0, 5.5, 10.0), 1.8, (3, 22)),
    "SyrinxLengthLevels": ("Syrinx imaging", (3.0, 3.5, 7.5), 1.8, (1, 20)),
    "TonsillarDescent": ("Tonsillar imaging", (12.5, 10.5, 8.0), 3.0, (5, 30)),
    "PBC2Distance": ("Tonsillar imaging", (8.6, 8.0, 7.6), 1.0, (4, 13)),
    "ClivusCanalAngle": ("Tonsillar imaging", (140.0, 134.0, 145.0), 9.0, (100, 180)),
    "CSFFlowPeakVelocity": ("Tonsillar imaging", (2.0, 2.0, 2.0), 0.5, (0, 5)),   # mostly missing
}
_SURVEY = {   # synthetic investigator survey: votes out of 46 respondents
    "OccipitalSuboccipital": 38, "TonsillarDescent": 35, "SyrinxAPDiameter": 33, "SleepApnea": 29,
    "DifficultySwallowing": 27, "SyrinxTransverseDiameter": 25, "Scoliosis": 22, "KnownHydrocephalus": 21,
    "Headache": 20, "UpperExtremityWeakness": 18, "Chiari1DiagnosisAge": 17, "WeakGagReflex": 15,
    "UpperExtremityNumbness": 14, "PreviousNeurosurgicalProcedure": 12, "ClivusCanalAngle": 11,
    "Papilledema": 9, "Nystagmus": 8, "GaitAbnormality": 8, "KnownSpineColumnDisorder": 7,
    "DevelopmentalDelay": 6, "HeadacheWithValsalva": 6, "Dizziness": 5, "NauseaVomiting": 4,
    "SyrinxLengthLevels": 4, "PBC2Distance": 3, "Kyphosis": 3, "Hoarseness": 2, "Allergies": 1,
}


@dataclass
class SyntheticRegistry:
    data: pd.DataFrame          # one row per patient: "site" + candidate features (NaN = missing)
    domains: dict               # feature -> clinical domain
    continuous: list            # names of continuous features
    survey_votes: pd.Series     # clinician survey votes per feature
    true_phenotype: pd.Series   # hidden ground truth (only for checking the pipeline)


def make_synthetic_registry(n_patients: int = 1340, n_sites: int = 37, random_state: int = 0) -> SyntheticRegistry:
    rng = np.random.default_rng(random_state)
    ids = pd.Index([f"SYN{i:04d}" for i in range(n_patients)], name="patient_id")

    volumes = rng.lognormal(3.0, 1.0, n_sites)
    site = rng.choice(np.arange(1, n_sites + 1), n_patients, p=volumes / volumes.sum())
    site_mix = rng.dirichlet(_MIX * 40, n_sites)            # sites differ slightly in case mix
    pheno = np.array([rng.choice(3, p=site_mix[s - 1]) for s in site])
    site_shift = rng.normal(0, 0.25, n_sites)               # site-level reporting differences

    data = {"site": site}
    for name, (_, probs) in _BINARY.items():
        logit = np.log(np.array(probs)[pheno] / (1 - np.array(probs)[pheno])) + site_shift[site - 1]
        data[name] = rng.binomial(1, 1 / (1 + np.exp(-logit))).astype(float)
    for name, (_, means, sd, (lo, hi)) in _CONTINUOUS.items():
        data[name] = np.clip(np.array(means)[pheno] + rng.normal(0, sd, n_patients), lo, hi).round(1)
    df = pd.DataFrame(data, index=ids)
    df["SyrinxAPDiameter_repeat"] = (df["SyrinxAPDiameter"] + rng.normal(0, 0.2, n_patients)).round(1)

    features = [c for c in df.columns if c != "site"]
    df[features] = df[features].mask(rng.random((n_patients, len(features))) < 0.05)
    df["CSFFlowPeakVelocity"] = df["CSFFlowPeakVelocity"].mask(rng.random(n_patients) < 0.85)

    domains = {k: v[0] for k, v in _BINARY.items()} | {k: v[0] for k, v in _CONTINUOUS.items()}
    domains["SyrinxAPDiameter_repeat"] = "Syrinx imaging"
    return SyntheticRegistry(
        data=df, domains=domains,
        continuous=list(_CONTINUOUS) + ["SyrinxAPDiameter_repeat"],
        survey_votes=pd.Series(_SURVEY, name="votes"),
        true_phenotype=pd.Series(np.array(PHENOTYPES)[pheno], index=ids, name="true_phenotype"),
    )
