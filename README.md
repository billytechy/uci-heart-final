# Retaining Discarded Clinical Variables with Low-Rank Matrix Completion

Final project, Data Processing for Big Science (Fall 2026)
Muh. Isra Nabil Iksan · AI & Robotics, KIST School, University of Science and Technology (UST)

This repository continues the midterm project ([uci-heart-midterm](https://github.com/billytechy/uci-heart-midterm)) on the four-hospital UCI Heart Disease data. Everything needed to rerun the analysis and check the numbers is here.

---

## 1. Question

In the midterm, `slope`, `ca` and `thal` were dropped because most of their values were missing at three of the four hospitals (decision D3).

> **Can low-rank matrix completion impute these three variables so that all 13 clinical variables can be used, and does this improve the classification of held-out patients compared with conventional imputation?**

| Site | Patients | Disease | `slope` missing | `ca` missing | `thal` missing |
|---|---|---|---|---|---|
| Cleveland | 303 | 45.9% | 0% | 1% | 1% |
| Hungary | 294 | 36.1% | 65% | 99% | 90% |
| Switzerland | 123 | 93.5% | 14% | 96% | 42% |
| VA Long Beach | 200 | 74.5% | 51% | 99% | 83% |

## 2. Pipeline

| Step | What happens | Code |
|---|---|---|
| 1 | Four original UCI files; SHA-256 hashes checked | `src/download.py` |
| 2 | `?` and impossible zeros (`chol`, `trestbps`) → missing; `num > 0` → disease | `src/harmonize.py` |
| 3 | Site-level EDA and missingness tables (as in the midterm) | `src/eda.py` |
| 4 | Stratified 80/20 split on site × diagnosis, seed 42 (736 / 184) | `src/preprocess.py` |
| 5 | `LowRankClinicalCompleter`: fitted on training patients only; rank chosen on training data; each patient projected onto the frozen basis | `src/complete.py` |
| 6 | Experiments A–D, fold-local 5-fold CV, test metrics, paired bootstrap, permutation importance | `src/experiments.py`, `src/models.py` |
| 7 | Figures F3–F10 and tables T1–T10 | `src/figures.py`, `run_all.py` |

**How the completion uses the diagnosis** (D8 in [`docs/decision_log.md`](docs/decision_log.md)): the recorded diagnosis is a column of the completion matrix. Training patients are reconstructed with their diagnosis; in cross-validation the validation patients are reconstructed without it; for the final test set each test patient's recorded diagnosis is passed to the reconstruction together with their measured values. The diagnosis column is dropped before classification.

## 3. Results (test set, 184 patients)

| Exp. | Model | Features | CV AUC (train, 5-fold) | Test AUC | Accuracy | Sensitivity | Specificity | F1 |
|---|---|---|---|---|---|---|---|---|
| A | Midterm LR (median/mode) | 10 | 0.875 ± 0.031 | 0.869 | 0.783 | 0.824 | 0.732 | 0.808 |
| B | Conventional LR (median/mode) | 13 | 0.880 ± 0.028 | 0.883 | 0.821 | 0.853 | 0.780 | 0.841 |
| B-RF | Conventional RF (median/mode) | 13 | 0.881 ± 0.028 | 0.875 | 0.815 | 0.863 | 0.756 | 0.838 |
| C | **Low-rank LR** | 13 | 0.880 ± 0.017 | **0.915** | 0.853 | 0.882 | 0.817 | 0.870 |
| D | Low-rank RF | 13 | 0.876 ± 0.013 | 0.907 | 0.848 | 0.882 | 0.805 | 0.865 |

CV and test differ in what the low-rank completion receives (see above), so the two columns are not directly comparable for C and D.

Paired bootstrap of test-AUC differences (2,000 resamples, 95% percentile interval):

| Comparison | What it isolates | Difference | 95% CI |
|---|---|---|---|
| B − A | adding `slope`, `ca`, `thal` with median/mode | +0.014 | −0.003 to +0.032 |
| C − B | low-rank vs median/mode, same 13 features | +0.032 | +0.010 to +0.056 |
| C − A | final LR vs midterm LR | +0.046 | +0.020 to +0.074 |
| D − B-RF | low-rank vs median/mode, random forest | +0.032 | +0.008 to +0.059 |

Low-rank completion: rank 1 (training-only selection, figure F3); 1,932 missing values imputed across the cohort (1,547 in training patients, 385 in test patients); the iterative SVD converged in 20 iterations.

## 4. Quick start

```bash
git clone https://github.com/billytechy/uci-heart-final.git
cd uci-heart-final
conda env create -f environment.yml
conda activate dpbs-final
python run_all.py          # about 2 minutes
pytest -q tests/           # 16 integrity tests
```

The last line of `run_all.py` should be `ALL CHECKPOINTS MATCH` (tolerance 0.005). On macOS (Apple Silicon, same conda environment) the run reports three differences, all for the conventional random forest (B-RF): accuracy 0.826, sensitivity 0.882 and F1 0.849 instead of 0.815, 0.863 and 0.838. Two test patients with disease have B-RF probabilities of 0.4996 and 0.4998 in the reference run, and small floating-point differences move them across the 0.5 threshold. AUC values agree to within 0.001 and all logistic regression results are identical; the reference checkpoints come from the Linux run used in the report. The walkthrough notebook is `notebooks/final_pipeline.ipynb`. If the raw files are missing, `python run_all.py --force-download` fetches them from the UCI archive and checks their hashes.

## 5. Outputs

| Location | Content |
|---|---|
| `results/eda/` | Midterm EDA: F1 prevalence by site, F2 missingness heatmap, tables T1–T5 |
| `results/final/` | T1 experiments, T2 by site, T3 rank selection, T4 reconstruction quality, T5 permutation importance, T6 LR coefficients, T7 test predictions, T8 completed features, T9 measured/imputed counts, T10 paired bootstrap |
| `results/final/figures/` | F3–F10 (PNG and SVG) |
| `expected/final_checkpoints.json` | Reference values the run is compared with |
| `tests/test_pipeline.py` | Cohort, split, training-only fitting, fold-local CV, value preservation, valid categories, row independence, metrics, reproducibility |

## 6. Limitations

- Four hospitals recorded in the 1980s; results may not transfer to current populations.
- One fixed train/test split; the bootstrap describes uncertainty over test patients, conditional on the fitted models and this split.
- Missingness is systematic and tied to the site. Artificially hiding measured values (mostly from Cleveland for `ca` and `thal`) cannot show how well values are reconstructed at sites that never measured them.
- Reconstruction quality is mixed: better than median/mode for `slope` and `thal`, worse for `ca` (table T4).
- The completion assumes an approximately low-rank structure; the selected rank of 1 minimises the stated criterion and is not a claim about the intrinsic dimensionality of clinical data.
- Switzerland has 2 patients without disease in the test set; its per-site AUC is highly uncertain.
- Permutation importance shows what the models rely on, not causal effects, and a high score does not show that an imputed variable is accurate.

## 7. References

- Moons KGM, Donders ART, Stijnen T, Harrell FE. Using the outcome for imputation of missing predictor values was preferred. *J Clin Epidemiol.* 2006;59(10):1092–1101.
- Troyanskaya O, Cantor M, Sherlock G, et al. Missing value estimation methods for DNA microarrays. *Bioinformatics.* 2001;17(6):520–525.
- Udell M, Horn C, Zadeh R, Boyd S. Generalized low rank models. *Found Trends Mach Learn.* 2016;9(1):1–118.
- Detrano R, Janosi A, Steinbrunn W, et al. International application of a new probability algorithm for the diagnosis of coronary artery disease. *Am J Cardiol.* 1989;64:304–310. Data: UCI Machine Learning Repository, Heart Disease (`data/raw/heart-disease.names`).
