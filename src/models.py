"""Step 6: classifiers, metrics, paired bootstrap and permutation importance.

All encoders, imputers, scalers and classifiers are fitted on training patients
only (inside each fold during cross-validation). Test labels are used only after
prediction, to compute metrics.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import (BINARY, CATEGORICAL, FEATURES, LR_PARAMS, N_BOOTSTRAP,
                     NUMERIC, RF_PARAMS, SEED)
from .preprocess import build_transformer

THRESHOLD = 0.5


# ----------------------------------------------------------------- models
def complete_case_encoder():
    """Encoder for completed features (no missing values left)."""
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("bin", "passthrough", BINARY),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ], verbose_feature_names_out=False)


def lr():
    return LogisticRegression(**LR_PARAMS)


def rf():
    return RandomForestClassifier(**RF_PARAMS)


def conventional(features, clf, midterm=False):
    """Median/mode imputation + encoding + classifier, as in the midterm."""
    model = LogisticRegression(max_iter=1000) if midterm else clf
    return Pipeline([("prep", build_transformer(features)), ("clf", model)])


def on_completed(clf):
    return Pipeline([("enc", complete_case_encoder()), ("clf", clf)])


# ----------------------------------------------------------------- metrics
def metrics(y, p, threshold=THRESHOLD):
    y = np.asarray(y); p = np.asarray(p)
    yhat = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if tp + fn else np.nan
    spec = tn / (tn + fp) if tn + fp else np.nan
    prec = tp / (tp + fp) if tp + fp else np.nan
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else np.nan
    out = {"n": int(len(y)), "n_pos": int(y.sum()), "n_neg": int((1 - y).sum()),
           "auc": float(roc_auc_score(y, p)) if len(set(y)) == 2 else np.nan,
           "auprc": float(average_precision_score(y, p)) if len(set(y)) == 2 else np.nan,
           "accuracy": float((yhat == y).mean()), "sensitivity": float(sens),
           "specificity": float(spec), "precision": float(prec), "f1": float(f1),
           "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
    return out


def by_site(sites, y, p):
    rows = []
    for s in pd.unique(sites):
        m = np.asarray(sites) == s
        rows.append({"site": s, **metrics(np.asarray(y)[m], np.asarray(p)[m])})
    return pd.DataFrame(rows)


def _metric(y, p, metric, threshold=THRESHOLD):
    """One metric, computed the same way as in `metrics` but faster."""
    if metric == "auc":
        return roc_auc_score(y, p)
    yhat = p >= threshold
    pos = y == 1
    tp = np.sum(yhat & pos); fn = np.sum(~yhat & pos)
    tn = np.sum(~yhat & ~pos); fp = np.sum(yhat & ~pos)
    if metric == "accuracy":
        return (tp + tn) / len(y)
    if metric == "sensitivity":
        return tp / (tp + fn) if tp + fn else np.nan
    if metric == "specificity":
        return tn / (tn + fp) if tn + fp else np.nan
    if metric == "f1":
        return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else np.nan
    return metrics(y, p)[metric]


def paired_bootstrap(y, p_a, p_b, n=N_BOOTSTRAP, seed=SEED, metric="auc"):
    """Distribution of metric(model a) - metric(model b) over paired resamples of
    test patients. Replicates with only one outcome class are skipped and
    redrawn until `n` valid replicates exist. The interval is the 2.5th-97.5th
    percentile and is conditional on the fitted models and on this split."""
    y = np.asarray(y); p_a = np.asarray(p_a); p_b = np.asarray(p_b)
    rng = np.random.default_rng(seed)
    diffs, skipped = [], 0
    while len(diffs) < n:
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) < 2:
            skipped += 1
            continue
        diffs.append(_metric(y[i], p_a[i], metric) - _metric(y[i], p_b[i], metric))
    diffs = np.array(diffs)
    point = metrics(y, p_a)[metric] - metrics(y, p_b)[metric]
    return {"metric": metric, "difference": float(point),
            "ci_low": float(np.percentile(diffs, 2.5)), "ci_high": float(np.percentile(diffs, 97.5)),
            "n_valid": int(len(diffs)), "n_skipped": int(skipped), "draws": diffs}


def bootstrap_ci(y, p, n=N_BOOTSTRAP, seed=SEED):
    """Percentile interval for one model's test AUC (same resampling scheme)."""
    y = np.asarray(y); p = np.asarray(p)
    rng = np.random.default_rng(seed)
    vals = []
    while len(vals) < n:
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) < 2:
            continue
        vals.append(roc_auc_score(y[i], p[i]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def grouped_importance(model, X, y, repeats=30, seed=SEED):
    """Permutation importance per original clinical variable. X holds the 13
    clinical columns before encoding, so a categorical variable is shuffled as
    one unit and no impossible one-hot combination can appear."""
    res = permutation_importance(model, X[FEATURES], y, scoring="roc_auc",
                                 n_repeats=repeats, random_state=seed, n_jobs=1)
    return (pd.DataFrame({"variable": FEATURES, "auc_drop": res.importances_mean,
                          "sd": res.importances_std})
            .sort_values("auc_drop", ascending=False).reset_index(drop=True))


def lr_coefficients(model):
    enc, clf = model.named_steps["enc"], model.named_steps["clf"]
    return pd.Series(clf.coef_[0], index=enc.get_feature_names_out()).sort_values()
