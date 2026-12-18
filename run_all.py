"""Run the whole final-project pipeline and check it against expected/final_checkpoints.json.

    python run_all.py                  # run and compare with the expected values
    python run_all.py --force-download # re-download the raw files first
    python run_all.py --save-expected  # store this run as the reference
"""
import argparse
import json
import platform
import sys

import matplotlib
import numpy as np
import pandas as pd
import sklearn

from src import download, eda, experiments, figures, harmonize, preprocess
from src.complete import assess_reconstruction
from src.config import EXPECTED_DIR, FEATURES, RECOVERED, RESULTS_DIR

TOL = 0.005  # numeric tolerance when comparing with the expected run
OUT = RESULTS_DIR / "final"


def header(text):
    print(f"\n== {text}")


def r4(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 4)


def data_audit(df, train, test):
    dup = df[df.duplicated(subset=FEATURES + ["num"], keep=False)]
    n_miss = df[FEATURES].isna().sum(axis=1)
    groups = pd.cut(n_miss, [-1, 0, 2, 4, 13], labels=["0", "1-2", "3-4", "5+"])
    return {
        "rows": len(df), "target_missing": int(df["num"].isna().sum()),
        "disease": int(df["target"].sum()), "no_disease": int((1 - df["target"]).sum()),
        "duplicate_rows": int(len(dup)), "duplicate_rows_in_test": int(dup.index.isin(test.index).sum()),
        "train_test_overlap": int(len(set(train.index) & set(test.index))),
        "index_unique": bool(df.index.is_unique),
        "missing_features_per_patient": pd.crosstab(df["site"], groups).to_dict(),
    }


def collect(force_download):
    cp = {}
    header("Step 1  Raw files")
    cp["F1_raw_files"] = download.run(force=force_download)
    for site, v in cp["F1_raw_files"].items():
        print(f"  {site:<14} {v['rows']:>4} rows  sha256 {v['sha256'][:12]}...")

    header("Step 2  Load and harmonize (D1, D2)")
    _, df, zeros = harmonize.run()
    cp["F2_zeros_set_to_missing"] = zeros

    header("Step 3  Exploratory analysis (results/eda/)")
    summary, _, _ = eda.run(df)
    cp["F3_prevalence_pct"] = summary["prevalence_pct"].to_dict()
    print(summary.to_string())

    header("Step 4  Split (D6: site x diagnosis, seed 42)")
    train, test = preprocess.split(df)
    audit = data_audit(df, train, test)
    cp["F4_data_audit"] = {k: v for k, v in audit.items() if k != "missing_features_per_patient"}
    cp["F4_test_by_site"] = test.groupby("site")["target"].agg(["size", "sum"]).astype(int).to_dict("index")
    print(f"  train {len(train)} / test {len(test)}; duplicates {audit['duplicate_rows']} "
          f"(in test: {audit['duplicate_rows_in_test']}); overlap {audit['train_test_overlap']}")

    header("Step 5-6  Completion (D8) and experiments A-D")
    res = experiments.run(train, test)
    comp = res["completion"]
    print(comp["rank_table"].round(4).to_string(index=False))
    print(f"  chosen rank {comp['rank']}; fit: {comp['fit_info']}")
    recon = assess_reconstruction(train, train["target"], comp["rank"], use_outcome=True)

    exp_rows = []
    for k, e in res["experiments"].items():
        exp_rows.append({"experiment": k, "model": e["label"], "cv_auc_mean": e["cv_auc_mean"],
                         "cv_auc_sd": e["cv_auc_sd"], **{m: e["test"][m] for m in
                         ["n", "n_pos", "n_neg", "auc", "auprc", "accuracy", "sensitivity",
                          "specificity", "precision", "f1", "tn", "fp", "fn", "tp"]}})
    T1 = pd.DataFrame(exp_rows)
    print(T1[["experiment", "model", "cv_auc_mean", "auc", "accuracy", "sensitivity",
              "specificity", "f1"]].round(3).to_string(index=False))
    for k, c in res["comparisons"].items():
        print(f"  {k:9s} AUC difference {c['difference']:+.4f} (95% CI {c['ci_low']:+.4f} to "
              f"{c['ci_high']:+.4f}; {c['n_valid']} valid, {c['n_skipped']} skipped)")

    save_tables(train, test, res, recon, T1, audit)
    header("Step 7  Figures (results/final/figures/)")
    for p in make_figures(train, test, res, recon):
        print(f"  {p.relative_to(RESULTS_DIR.parent)}")

    cp["F5_completion"] = {"rank": comp["rank"], "converged": comp["fit_info"]["converged"],
                           "iterations": comp["fit_info"]["iterations"],
                           "missing_values_train": comp["missing_values_train"],
                           "missing_values_test": comp["missing_values_test"],
                           "fallback_rows_test": comp["fallback_rows_test"],
                           "rank_table_mean": {int(r): r4(m) for r, m in
                                               zip(comp["rank_table"]["rank"], comp["rank_table"]["mean"])}}
    cp["F6_experiments"] = {k: {"cv_auc_mean": r4(e["cv_auc_mean"]),
                                **{m: r4(e["test"][m]) for m in ["auc", "accuracy", "sensitivity",
                                                                  "specificity", "f1"]},
                                "site_auc": {s["site"]: r4(s["auc"]) for s in e["by_site"]}}
                            for k, e in res["experiments"].items()}
    cp["F7_comparisons"] = {k: {"difference": r4(c["difference"]), "ci_low": r4(c["ci_low"]),
                                "ci_high": r4(c["ci_high"])} for k, c in res["comparisons"].items()}
    cp["environment"] = {"python": platform.python_version(), "pandas": pd.__version__,
                         "numpy": np.__version__, "scikit-learn": sklearn.__version__,
                         "matplotlib": matplotlib.__version__}
    return cp


def save_tables(train, test, res, recon, T1, audit):
    OUT.mkdir(parents=True, exist_ok=True)
    T1.to_csv(OUT / "T1_experiments.csv", index=False)
    rows = [dict(experiment=k, **s) for k, e in res["experiments"].items() for s in e["by_site"]]
    pd.DataFrame(rows).to_csv(OUT / "T2_by_site.csv", index=False)
    rt = res["completion"]["rank_table"]
    rt.to_csv(OUT / "T3_rank_selection.csv", index=False)
    rt.attrs["per_repeat"].to_csv(OUT / "T3b_rank_selection_per_repeat.csv", index=False)
    recon.to_csv(OUT / "T4_reconstruction_per_seed.csv", index=False)
    summ = recon.groupby(["variable", "method"]).agg(["mean", "std"]).drop(columns="seed", level=0)
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ.reset_index().to_csv(OUT / "T4_reconstruction_summary.csv", index=False)
    pd.concat([res["importance"][k].assign(experiment=k) for k in ["C", "D"]]).to_csv(
        OUT / "T5_permutation_importance.csv", index=False)
    res["lr_coefficients"].rename("coef").to_csv(OUT / "T6_lowrank_lr_coefficients.csv")
    pred = test[["site", "target"]].copy()
    for k, p in res["pred"].items():
        pred[k] = p
    pred.to_csv(OUT / "T7_test_predictions.csv", index_label="row_id")
    o = res["objects"]
    comp_X = pd.concat([o["X_train"].assign(part="train"), o["X_test"].assign(part="test")])
    comp_X["site"] = pd.concat([train, test])["site"]
    comp_X.to_csv(OUT / "T8_completed_features.csv", index_label="row_id")
    miss = pd.DataFrame({"measured": pd.concat([train, test])[FEATURES].notna().sum(),
                         "imputed": pd.concat([train, test])[FEATURES].isna().sum()})
    miss.to_csv(OUT / "T9_measured_vs_imputed_counts.csv", index_label="variable")
    pd.DataFrame(audit["missing_features_per_patient"]).to_csv(
        OUT / "T9b_missing_features_per_patient.csv", index_label="site")
    pd.DataFrame([{"comparison": k, **{m: v for m, v in c.items() if m != "draws"}}
                  for k, c in res["comparisons"].items()]).to_csv(OUT / "T10_paired_bootstrap.csv", index=False)


def make_figures(train, test, res, recon):
    o = res["objects"]
    completed = pd.concat([o["X_train"], o["X_test"]])
    was_missing = pd.concat([train, test])[FEATURES].isna()
    by_site = {k: pd.DataFrame(e["by_site"]) for k, e in res["experiments"].items()}
    aucs = {k: e["test"]["auc"] for k, e in res["experiments"].items()}
    y = test["target"].to_numpy()
    return [
        figures.f3_rank(res["completion"]["rank_table"], res["completion"]["rank"]),
        figures.f4_imputed(completed, was_missing),
        figures.f5_reconstruction(recon),
        figures.f6_roc(y, res["pred"], aucs=aucs),
        figures.f7_bootstrap(res["comparisons"]),
        figures.f8_sites(by_site),
        figures.f9_importance(res["importance"]),
        figures.f10_confusion(res["experiments"]["C"]["test"]),
    ]


def flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        elif isinstance(v, (list, tuple)):
            for i, item in enumerate(v):
                out[f"{key}[{i}]"] = item
        else:
            out[key] = v
    return out


def compare(current, expected):
    cur, exp = flatten(json.loads(json.dumps(current, default=str))), flatten(expected)
    problems = []
    for key, want in exp.items():
        if key.startswith("environment"):
            continue
        got = cur.get(key, "<missing>")
        if isinstance(want, (int, float)) and isinstance(got, (int, float)) and not isinstance(want, bool):
            ok = abs(got - want) <= TOL
        else:
            ok = got == want
        if not ok:
            problems.append((key, want, got))
    return problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force-download", action="store_true")
    ap.add_argument("--save-expected", action="store_true")
    args = ap.parse_args()

    cp = collect(args.force_download)
    text = json.dumps(cp, indent=2, default=str)
    (RESULTS_DIR / "final_checkpoints.json").write_text(text)

    ref = EXPECTED_DIR / "final_checkpoints.json"
    if args.save_expected:
        EXPECTED_DIR.mkdir(exist_ok=True)
        ref.write_text(text)
        print("\nSaved as the reference run (expected/final_checkpoints.json).")
        return
    header("Comparison with the reference run")
    if not ref.exists():
        print("  expected/final_checkpoints.json not found, nothing to compare.")
        return
    problems = compare(cp, json.loads(ref.read_text()))
    if not problems:
        print("  ALL CHECKPOINTS MATCH")
    else:
        print(f"  {len(problems)} checkpoint(s) differ:")
        for key, want, got in problems:
            print(f"    {key}: expected {want}, got {got}")
        sys.exit(1)


if __name__ == "__main__":
    main()
