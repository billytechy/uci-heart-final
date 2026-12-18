"""Integrity tests for the final-project pipeline.  Run:  pytest -q tests/"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import experiments, harmonize, models, preprocess  # noqa: E402
from src.complete import LowRankClinicalCompleter, encode  # noqa: E402
from src.config import CODEBOOK, COUNT, FEATURES, SEED  # noqa: E402


@pytest.fixture(scope="module")
def data():
    _, df, _ = harmonize.run()
    train, test = preprocess.split(df)
    return df, train, test


@pytest.fixture(scope="module")
def fitted(data):
    _, train, _ = data
    comp, X_train, models_ = experiments.fit_lowrank(train, use_outcome=True)
    return comp, X_train, models_


# 1-5: cohort, target, identifiers, split
def test_cohort_size(data):
    df, _, _ = data
    assert len(df) == 920
    assert df.groupby("site").size().to_dict() == {"Cleveland": 303, "Hungary": 294,
                                                   "Switzerland": 123, "VA Long Beach": 200}


def test_target_conversion(data):
    df, _, _ = data
    assert df["num"].notna().all()
    assert ((df["num"] == 0) == (df["target"] == 0)).all()
    assert df["target"].sum() == 509


def test_unique_ids_and_disjoint_split(data):
    df, train, test = data
    assert df.index.is_unique
    assert len(set(train.index) & set(test.index)) == 0
    assert len(train) == 736 and len(test) == 184


def test_stratification(data):
    df, _, test = data
    expected = df.groupby(["site", "target"]).size() * 0.2
    got = test.groupby(["site", "target"]).size()
    assert (got - expected).abs().max() <= 1


def test_impossible_zeros_only(data):
    df, _, _ = data
    assert (df["chol"] == 0).sum() == 0 and (df["trestbps"] == 0).sum() == 0
    assert (df["oldpeak"] == 0).sum() > 0 and (df["ca"] == 0).sum() > 0   # legitimate zeros kept


# 6-7: classifier inputs
def test_no_target_or_site_in_classifier_inputs(fitted):
    comp, X_train, models_ = fitted
    for m in models_.values():
        cols = list(m.named_steps["enc"].feature_names_in_)
        assert cols == FEATURES
        assert "target" not in cols and "site" not in cols and "num" not in cols


# 8-9: training-only estimation and rank selection
def test_training_only_scaling(data, fitted):
    _, train, _ = data
    comp, _, _ = fitted
    M = encode(train[FEATURES], comp.cols_, train["target"])
    assert np.allclose(comp.mean_, np.nanmean(M, axis=0))


def test_fit_does_not_depend_on_test_patients(data, fitted):
    _, train, test = data
    comp, _, _ = fitted
    V_before = comp.V_.copy()
    comp.transform(test[FEATURES])
    comp.transform(test[FEATURES], y_observed=np.random.default_rng(0).permutation(test["target"]))
    assert np.array_equal(V_before, comp.V_)           # transform never changes the fitted model
    again = LowRankClinicalCompleter(use_outcome=True).fit(train[FEATURES], train["target"])
    assert again.rank_ == comp.rank_ and np.allclose(again.V_, comp.V_)
    assert again.rank_table_.equals(comp.rank_table_)


# 10: fold-local preprocessing
def test_cv_refits_completion_in_every_fold(data, monkeypatch):
    _, train, _ = data
    calls = []
    original = LowRankClinicalCompleter.fit

    def counting_fit(self, X, y=None):
        if self.rank is None:                 # a full fit, with its own rank selection
            calls.append(len(X))
        return original(self, X, y)
    monkeypatch.setattr(LowRankClinicalCompleter, "fit", counting_fit)
    aucs, ranks = experiments.cv_lowrank(train, experiments.CLASSIFIERS["LR"], use_outcome=True)
    assert sorted(calls) == [588, 589, 589, 589, 589]   # one fit per training fold, never on 736
    assert len(aucs) == 5 and len(ranks) == 5


# 11-14: completion output
def test_observed_values_preserved_and_complete(data, fitted):
    _, _, test = data
    comp, _, _ = fitted
    X = comp.transform(test[FEATURES])
    obs = test[FEATURES].notna().to_numpy()
    assert np.allclose(X[FEATURES].to_numpy(dtype=float)[obs], test[FEATURES].to_numpy(dtype=float)[obs])
    assert X[FEATURES].notna().all().all()


def test_valid_categories(data, fitted):
    _, _, test = data
    comp, X_train, _ = fitted
    X = comp.transform(test[FEATURES])
    for part in (X, X_train):
        for v, levels in CODEBOOK.items():
            assert set(part[v].unique()) <= set(levels)
        for v, (lo, hi) in COUNT.items():
            assert set(part[v].unique()) <= set(range(lo, hi + 1))
        for v in ["sex", "fbs", "exang"]:
            assert set(part[v].unique()) <= {0, 1}


def test_projection_is_stable_and_row_independent(data, fitted):
    _, _, test = data
    comp, _, _ = fitted
    batch = comp.transform(test[FEATURES])
    assert comp.last_fallback_rows_ == 0
    for i in [0, 17, 99, 183]:
        single = comp.transform(test[FEATURES].iloc[[i]])
        assert np.allclose(single.to_numpy(dtype=float), batch.iloc[[i]].to_numpy(dtype=float))


def test_convergence_recorded(fitted):
    comp, _, _ = fitted
    info = comp.fit_info_
    assert info["converged"] and info["iterations"] < info["max_iter"]


# 18-19: metrics, intervals, reproducibility
def test_metrics_and_bootstrap():
    rng = np.random.default_rng(SEED)
    y = rng.integers(0, 2, 200)
    p = np.clip(y * 0.3 + rng.random(200) * 0.7, 0, 1)
    q = rng.random(200)
    from sklearn.metrics import roc_auc_score
    assert models.metrics(y, p)["auc"] == pytest.approx(roc_auc_score(y, p))
    r1 = models.paired_bootstrap(y, p, q, n=300)
    r2 = models.paired_bootstrap(y, p, q, n=300)
    assert r1["ci_low"] == r2["ci_low"] and r1["n_valid"] == 300
    assert r1["ci_low"] <= r1["difference"] <= r1["ci_high"]


def test_reproducible_predictions(data, fitted):
    _, train, test = data
    comp, X_train, models_ = fitted
    comp2, X_train2, models2 = experiments.fit_lowrank(train, use_outcome=True)
    X = comp.transform(test[FEATURES])
    assert np.allclose(models_["LR"].predict_proba(X), models2["LR"].predict_proba(X))


# 20: agreement between saved tables and checkpoints (after python run_all.py)
def test_tables_match_checkpoints():
    cp_path = ROOT / "results" / "final_checkpoints.json"
    t1_path = ROOT / "results" / "final" / "T1_experiments.csv"
    if not (cp_path.exists() and t1_path.exists()):
        pytest.skip("run python run_all.py first")
    cp = json.loads(cp_path.read_text())["F6_experiments"]
    t1 = pd.read_csv(t1_path).set_index("experiment")
    for k, v in cp.items():
        assert round(t1.loc[k, "auc"], 4) == v["auc"]
