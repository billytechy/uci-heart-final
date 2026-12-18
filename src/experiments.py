"""Step 6: the experiments reported in the final project.

A  Midterm reference: 10 features (slope, ca, thal dropped), median/mode, LR
B  Conventional, 13 features: median/mode imputation, LR
B-RF  the same with a random forest
C  Low-rank, 13 features: completion model (D8), LR
D  Low-rank, 13 features: completion model (D8), RF

Information used by the completion model (D8):
  * fit: training patients' clinical values and their diagnoses;
  * training features: reconstructed with each training patient's diagnosis;
  * internal 5-fold CV: completion model, scaler and classifier refitted in
    every fold; validation patients are reconstructed WITHOUT their diagnosis;
  * final test set: test patients are reconstructed with their recorded
    diagnosis as an observed coordinate (`y_observed=test["target"]`).
The diagnosis column is never an input to a classifier.
"""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_val_score

from . import models
from .complete import LowRankClinicalCompleter
from .config import CV_FOLDS, FEATURES, SEED
from .preprocess import choose_features

CLASSIFIERS = {"LR": models.lr, "RF": models.rf}


def cv_splitter():
    return StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)


def cv_lowrank(train, clf_factory, use_outcome):
    """Fold-local CV: completion (incl. rank selection), encoder and classifier are
    refitted on each training fold; validation patients are reconstructed without
    their diagnosis."""
    y = train["target"].to_numpy()
    aucs, ranks = [], []
    for k, (i_tr, i_va) in enumerate(cv_splitter().split(train, y)):
        f_tr, f_va = train.iloc[i_tr], train.iloc[i_va]
        comp = LowRankClinicalCompleter(use_outcome=use_outcome)
        comp.fit(f_tr[FEATURES], f_tr["target"] if use_outcome else None)
        X_tr = comp.transform(f_tr[FEATURES], f_tr["target"] if use_outcome else None)
        X_va = comp.transform(f_va[FEATURES])           # diagnosis not supplied
        model = models.on_completed(clf_factory()).fit(X_tr, f_tr["target"])
        p = model.predict_proba(X_va)[:, 1]
        aucs.append(models.metrics(f_va["target"], p)["auc"])
        ranks.append(comp.rank_)
    return np.array(aucs), ranks


def cv_conventional(train, pipeline, features):
    return cross_val_score(pipeline, train[features], train["target"], cv=cv_splitter(),
                           scoring="roc_auc")


def fit_lowrank(train, use_outcome=True):
    """Fit the completion model and both classifiers on the training patients."""
    comp = LowRankClinicalCompleter(use_outcome=use_outcome)
    y_fit = train["target"] if use_outcome else None
    comp.fit(train[FEATURES], y_fit)
    X_train = comp.transform(train[FEATURES], y_fit)
    fitted = {name: models.on_completed(f()).fit(X_train, train["target"])
              for name, f in CLASSIFIERS.items()}
    return comp, X_train, fitted


def run(train, test):
    y_te = test["target"].to_numpy()
    out = {"experiments": {}, "pred": {}, "objects": {}}

    def record(key, label, p, cv=None, extra=None):
        out["pred"][key] = p
        out["experiments"][key] = {
            "label": label,
            "cv_auc_mean": float(np.mean(cv)) if cv is not None else None,
            "cv_auc_sd": float(np.std(cv, ddof=1)) if cv is not None else None,
            "test": models.metrics(y_te, p),
            "by_site": models.by_site(test["site"], y_te, p).to_dict("records"),
            **(extra or {})}

    # A: midterm reference
    kept, dropped, _ = choose_features(train)
    a = models.conventional(kept, None, midterm=True)
    cv = cv_conventional(train, clone(a), kept)
    record("A", "Midterm LR, 10 features", a.fit(train[kept], train["target"]).predict_proba(test[kept])[:, 1],
           cv, {"features": kept, "dropped": dropped})

    # B, B-RF: conventional imputation, all 13 features
    for key, name in [("B", "LR"), ("B-RF", "RF")]:
        pipe = models.conventional(FEATURES, CLASSIFIERS[name]())
        cv = cv_conventional(train, clone(pipe), FEATURES)
        p = pipe.fit(train[FEATURES], train["target"]).predict_proba(test[FEATURES])[:, 1]
        record(key, f"Conventional {name}, 13 features", p, cv)
        out["objects"][key] = pipe

    # C, D: low-rank completion (D8)
    comp, X_train, fitted = fit_lowrank(train, use_outcome=True)
    X_test = comp.transform(test[FEATURES], y_observed=test["target"])
    out["objects"].update(completer=comp, X_train=X_train, X_test=X_test)
    for key, name in [("C", "LR"), ("D", "RF")]:
        cv, ranks = cv_lowrank(train, CLASSIFIERS[name], use_outcome=True)
        p = fitted[name].predict_proba(X_test)[:, 1]
        record(key, f"Low-rank {name}, 13 features", p, cv, {"cv_fold_ranks": ranks})
        out["objects"][key] = fitted[name]

    # paired bootstrap comparisons on the same test patients
    comps = {}
    for a_key, b_key in [("B", "A"), ("C", "A"), ("C", "B"), ("D", "B-RF")]:
        res = models.paired_bootstrap(y_te, out["pred"][a_key], out["pred"][b_key])
        comps[f"{a_key} - {b_key}"] = res
    out["comparisons"] = comps

    out["completion"] = {
        "rank": comp.rank_, "rank_table": comp.rank_table_,
        "fit_info": comp.fit_info_, "ridge": comp.ridge,
        "zero_variance_columns": comp.zero_variance_,
        "fallback_rows_test": comp.last_fallback_rows_,
        "missing_values_train": int(train[FEATURES].isna().sum().sum()),
        "missing_values_test": int(test[FEATURES].isna().sum().sum()),
    }
    out["importance"] = {k: models.grouped_importance(out["objects"][k], X_test, y_te)
                         for k in ["C", "D"]}
    out["lr_coefficients"] = models.lr_coefficients(out["objects"]["C"])
    return out
