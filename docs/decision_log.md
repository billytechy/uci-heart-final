# Decision log

One entry per decision: what was chosen, why, what was rejected, and where it happens in the code. D1 to D7 come from the midterm; D3, D4 and D6 are updated for the final project; D8 to D10 are new.

---

### D1. Data source: the four original UCI files (unchanged)

- **Chosen:** `processed.{cleveland,hungarian,switzerland,va}.data` from the UCI archive, stored unchanged in `data/raw/` with `heart-disease.names`. SHA-256 hashes are checked on every run.
- **Code:** `src/download.py`, `src/config.py`

### D2. Missing values and impossible zeros (unchanged)

- **Chosen:** `?` is missing. `chol = 0` and `trestbps = 0` are physiologically impossible and become missing (all 123 Swiss patients have `chol = 0`). Legitimate zeros are kept: `oldpeak`, `ca`, `restecg`, `sex`, `fbs`, `exang`. Twelve `oldpeak` values are negative (ST elevation) and are kept.
- **Target:** `num = 0` → no disease, `num = 1–4` → disease. No diagnosis is missing.
- **Audit:** two pairs of identical records (rows 404/405, Hungary, and 859/907, VA, of the harmonised table). All four are in the training set, so no record is shared between training and test. They are kept; there is no patient identifier to tell whether they are the same person.
- **Code:** `src/harmonize.py`; checks in `tests/test_pipeline.py` and checkpoint F4.

### D3. Variables with many missing values (updated)

- **Midterm:** `slope`, `ca` and `thal` were dropped (more than 30% missing in the training set).
- **Final project:** all 13 variables are kept and their missing values imputed by low-rank completion (D8). The midterm rule is still applied for the midterm reference model (experiment A).

### D4. How missing values are filled (updated)

- **Midterm:** median (continuous) or mode (categorical) from the training rows.
- **Final project:** two imputation methods are compared at the same feature count: median/mode (experiment B) and low-rank completion (experiments C, D).
- **Kept in view:** for `slope`, `ca` and `thal` almost all missing values come from three hospitals, so missingness is not completely at random and is strongly tied to the site.

### D5. No missing-indicator features; `site` is not a feature (unchanged)

- Site is used only to stratify the split and to report results per site. Classifier inputs are exactly the 13 clinical variables (checked in tests).

### D6. Split before fitting anything (updated)

- Stratified 80/20 split on site × diagnosis, seed 42: 736 training and 184 test patients.
- Every learned quantity (scaling, imputation values, completion basis, rank, encoders, classifiers) is estimated from training patients only. In cross-validation they are re-estimated inside each training fold.

### D7. Fixed versions and one seed (unchanged)

- Pinned versions in `environment.yml`; `SEED = 42` in `config.py`.

### D8. Low-rank completion of the clinical predictors (new)

- **Model:** `LowRankClinicalCompleter` in `src/complete.py`, with separate `fit` and `transform`.
- **Representation:** continuous variables z-scored; `ca` as a count (0–3); `sex`, `fbs`, `exang` as 0/1; `cp`, `restecg`, `slope`, `thal` as one-hot blocks with the codebook levels from `heart-disease.names` (so the codes 3, 6, 7 of `thal` are not treated as distances). Each column of a k-level block is weighted by 1/√k. The recorded diagnosis is one more column of the matrix.
- **fit (training patients only):** means and SDs; rank; iterative truncated SVD (tolerance 1e-6, at most 500 iterations, convergence recorded); the k right singular vectors V are then frozen.
- **transform (one patient at a time):** ridge projection of the patient's observed coordinates onto V (λ = 0.1, `numpy.linalg.solve`), then decoding of the missing values only: continuous as is, `ca` rounded to 0–3, binary at 0.5, nominal as the largest value in its block. Measured values are never changed. A patient with fewer observed coordinates than the rank receives the training mean or mode.
- **Use of the diagnosis:** Moons et al. (2006) found that using the outcome when imputing missing predictor values gives less biased predictor effects than leaving it out. The diagnosis is therefore part of the completion matrix:
  - training patients are reconstructed with their recorded diagnosis;
  - in internal cross-validation, validation patients are reconstructed without their diagnosis;
  - for the final test set, each test patient's recorded diagnosis is supplied to `transform` (`y_observed=test["target"]`) together with their measured values.
  The diagnosis column is dropped after reconstruction; classifiers see only the 13 clinical variables.
- **Relation to SVDimpute:** the iterative SVD follows the idea of SVDimpute (Troyanskaya et al. 2001). The mixed-type encoding, block weighting and the ridge projection for new patients are adaptations (compare generalized low-rank models, Udell et al. 2016); this is not the published SVDimpute algorithm.
- **Rejected:** dropping (loses three variables); joint completion of training and test rows (test rows would shape the basis); numeric snapping of `thal` codes (codes are nominal).

### D9. Rank selection and reconstruction checks (new)

- **Rank:** chosen on training patients only. In each of 5 repeats, 10% of the observed (patient, variable) values are hidden; scaling and the basis are re-estimated without them; hidden values are reconstructed without the diagnosis. Criterion, fixed in advance: the mean over the 13 variables of (low-rank error ÷ median/mode error), with RMSE ÷ SD for continuous variables and `ca`, and misclassification rate for the others. The same masks are used for every rank. Rank 1 has the lowest value (0.881; median/mode = 1).
- **Reconstruction quality:** reported on 5 further masks (seeds 100–104) not used to choose the rank, per variable and against the median/mode baseline (table T4, figure F5).
- **Limit:** hidden values are almost all from Cleveland for `ca` and `thal`; reconstruction at the sites that never measured them cannot be checked against a measurement.

### D10. Experiments and evaluation (new)

| Exp. | Features | Imputation | Classifier |
|---|---|---|---|
| A | 10 | median/mode | LR (midterm model) |
| B | 13 | median/mode | LR |
| B-RF | 13 | median/mode | RF |
| C | 13 | low-rank (D8) | LR |
| D | 13 | low-rank (D8) | RF |

- LR: `C = 1`, `max_iter = 3000` (A keeps the midterm `max_iter = 1000`). RF: 500 trees, `min_samples_leaf = 3`, seed 42.
- 5-fold stratified CV inside the 736 training patients, with every step refitted per fold. Note that CV and the final test use different information for low-rank completion (see D8).
- Test metrics at threshold 0.5: AUC (primary), AUPRC, accuracy, sensitivity, specificity, precision, F1; per site with case counts.
- Paired bootstrap of AUC differences: 2,000 valid resamples of the 184 test patients (seed 42; resamples with one class are redrawn and counted); 2.5th–97.5th percentile interval, conditional on the fitted models and this split.
- Permutation importance: each clinical variable shuffled as a unit (30 repeats, seed 42), on the test set.

## References

- Moons KGM, Donders ART, Stijnen T, Harrell FE. Using the outcome for imputation of missing predictor values was preferred. *J Clin Epidemiol.* 2006;59(10):1092–1101.
- Troyanskaya O, Cantor M, Sherlock G, et al. Missing value estimation methods for DNA microarrays. *Bioinformatics.* 2001;17(6):520–525.
- Udell M, Horn C, Zadeh R, Boyd S. Generalized low rank models. *Found Trends Mach Learn.* 2016;9(1):1–118.
- Detrano R, Janosi A, Steinbrunn W, et al. International application of a new probability algorithm for the diagnosis of coronary artery disease. *Am J Cardiol.* 1989;64:304–310.
