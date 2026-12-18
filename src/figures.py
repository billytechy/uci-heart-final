"""Step 7: figures F1-F10 for the final report (written to results/final/figures/).

Every figure is drawn from the tables produced by this run. PNG (200 dpi) and SVG.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from .config import RECOVERED, RESULTS_DIR, SITE_FILES
from .eda import GRID, INK, MUTED

OUT = RESULTS_DIR / "final" / "figures"
SITES = list(SITE_FILES)
BLUE, NAVY, LIGHT, GREY, PALE = "#2563A8", "#1B3F73", "#7FA6D6", "#A7B0BB", "#CDD3DA"

# one name and one colour per experiment, used everywhere (notebook, report, slides)
MODEL = {
    "A": dict(name="Midterm LR (10)", color=GREY, ls="--"),
    "B": dict(name="Conventional LR (13)", color=LIGHT, ls=":"),
    "B-RF": dict(name="Conventional RF (13)", color=PALE, ls=":"),
    "C": dict(name="Low-rank LR (13)", color=BLUE, ls="-"),
    "D": dict(name="Low-rank RF (13)", color=NAVY, ls="-."),
}

plt.rcParams.update({"font.size": 13, "axes.titlesize": 14, "axes.labelsize": 13,
                     "legend.fontsize": 12, "xtick.labelsize": 12, "ytick.labelsize": 12,
                     "axes.edgecolor": GREY, "axes.labelcolor": INK, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.facecolor": "white"})


def _save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png")
    fig.savefig(OUT / f"{name}.svg")
    plt.close(fig)
    return OUT / f"{name}.png"


def _grid(ax, axis="y"):
    getattr(ax, f"{axis}axis").grid(True, color=GRID)
    ax.set_axisbelow(True)


def f3_rank(rank_table, chosen):
    t = rank_table
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.axhline(1.0, color=MUTED, ls="--", lw=1.5)
    ax.text(t["rank"].max() + 0.3, 0.995, "median/mode\nbaseline = 1", ha="right", va="top", color=MUTED, fontsize=11)
    ax.errorbar(t["rank"], t["mean"], yerr=t["sd"], color=BLUE, marker="o", ms=7, lw=2.5, capsize=4)
    best = t.loc[t["rank"] == chosen, "mean"].iloc[0]
    ax.scatter([chosen], [best], s=260, facecolor="none", edgecolor=INK, lw=1.8, zorder=3)
    ax.annotate(f"rank {chosen} chosen ({best:.3f})", (chosen, best), xytext=(30, 40),
                textcoords="offset points", color=INK, arrowprops=dict(arrowstyle="-", color=MUTED))
    ax.set_xlabel("Rank of the completion model")
    ax.set_ylabel("Error relative to baseline\n(mean over 13 variables)")
    _grid(ax)
    return _save(fig, "F3_rank_selection")


def f4_imputed(completed, was_missing):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, col in zip(axes, RECOVERED):
        obs = completed.loc[~was_missing[col], col].value_counts(normalize=True)
        imp = completed.loc[was_missing[col], col].value_counts(normalize=True)
        cats = sorted(set(obs.index) | set(imp.index))
        x = np.arange(len(cats))
        ax.bar(x - 0.2, [obs.get(c, 0) * 100 for c in cats], 0.4, color=GREY, label="measured")
        ax.bar(x + 0.2, [imp.get(c, 0) * 100 for c in cats], 0.4, color=BLUE, label="imputed")
        ax.set_xticks(x, [f"{c:g}" for c in cats])
        ax.set_title(f"{col}: {int((~was_missing[col]).sum())} measured, {int(was_missing[col].sum())} imputed",
                     loc="left", fontsize=13)
        _grid(ax)
    axes[0].set_ylabel("% of patients")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return _save(fig, "F4_measured_vs_imputed")


def f5_reconstruction(recon):
    s = recon.groupby(["variable", "method"]).mean(numeric_only=True).reset_index()
    cont = ["age", "trestbps", "chol", "thalach", "oldpeak"]
    cat = ["sex", "fbs", "exang", "cp", "restecg", "slope", "thal"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), gridspec_kw={"width_ratios": [5, 1.6, 7], "wspace": 0.35})
    for ax, vars_, metric, label in [(axes[0], cont, "std_rmse", "RMSE, SD units (lower better)"),
                                     (axes[1], ["ca"], "mae", "MAE (lower)"),
                                     (axes[2], cat, "accuracy", "Accuracy (higher better)")]:
        x = np.arange(len(vars_))
        for i, (m, colour) in enumerate([("median/mode", GREY), ("low-rank", BLUE)]):
            vals = [s[(s.variable == v) & (s.method == m)][metric].iloc[0] for v in vars_]
            ax.bar(x + (i - 0.5) * 0.38, vals, 0.38, color=colour, label=m)
        ax.set_xticks(x, vars_, rotation=30 if len(vars_) > 4 else 0, ha="right" if len(vars_) > 4 else "center")
        ax.set_title(label, loc="left", fontsize=12)
        _grid(ax)
    axes[2].set_ylim(0, 1)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, -0.08))
    return _save(fig, "F5_reconstruction_by_variable")


def f6_roc(y, pred, keys=("A", "B", "C", "D"), name="F6_roc", aucs=None):
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    for k in keys:
        fpr, tpr, _ = roc_curve(y, pred[k])
        ax.plot(fpr, tpr, lw=2.5, color=MODEL[k]["color"], ls=MODEL[k]["ls"],
                label=f"{MODEL[k]['name']}  {aucs[k]:.3f}")
    ax.plot([0, 1], [0, 1], color=GRID, lw=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.legend(frameon=False, loc="lower right", title="Test AUC", alignment="left")
    return _save(fig, name)


def f7_bootstrap(comparisons, pairs=("C - B", "C - A")):
    fig, axes = plt.subplots(1, len(pairs), figsize=(6 * len(pairs), 3.8), sharey=True)
    for ax, key in zip(np.atleast_1d(axes), pairs):
        c = comparisons[key]
        a, b = key.split(" - ")
        ax.hist(c["draws"], bins=45, color=BLUE, alpha=0.9)
        ax.axvline(0, color=INK, lw=1.2)
        for v in (c["ci_low"], c["ci_high"]):
            ax.axvline(v, color=MUTED, ls="--", lw=1.2)
        ax.set_title(f"{MODEL[a]['name']} minus {MODEL[b]['name']}\n"
                     f"{c['difference']:+.3f} (95% CI {c['ci_low']:+.3f} to {c['ci_high']:+.3f})",
                     loc="left", fontsize=12)
        ax.set_xlabel("Difference in test AUC")
        _grid(ax)
    np.atleast_1d(axes)[0].set_ylabel("Bootstrap replicates")
    fig.tight_layout()
    return _save(fig, "F7_paired_bootstrap")


def f8_sites(by_site, keys=("A", "B", "C", "D")):
    fig, ax = plt.subplots(figsize=(10, 4.4))
    x = np.arange(len(SITES))
    w = 0.8 / len(keys)
    for i, k in enumerate(keys):
        t = by_site[k].set_index("site")
        vals = [t.loc[s, "auc"] for s in SITES]
        bars = ax.bar(x + (i - (len(keys) - 1) / 2) * w, vals, w, color=MODEL[k]["color"], label=MODEL[k]["name"])
        for b_, v in zip(bars, vals):
            ax.text(b_.get_x() + b_.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=10)
    t = by_site[keys[0]].set_index("site")
    ax.set_xticks(x, [f"{s}\n{int(t.loc[s, 'n_pos'])} / {int(t.loc[s, 'n_neg'])}" for s in SITES])
    ax.set_xlabel("Test patients with / without disease")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Test AUC")
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.16))
    _grid(ax)
    return _save(fig, "F8_auc_by_site")


def f9_importance(importance, keys=("C", "D")):
    fig, axes = plt.subplots(1, len(keys), figsize=(6 * len(keys), 5), sharey=False)
    for ax, k in zip(np.atleast_1d(axes), keys):
        imp = importance[k].sort_values("auc_drop")
        ax.barh(imp["variable"], imp["auc_drop"], xerr=imp["sd"],
                color=[BLUE if v in RECOVERED else PALE for v in imp["variable"]],
                error_kw=dict(ecolor=MUTED, lw=1))
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_title(MODEL[k]["name"], loc="left")
        ax.set_xlabel("Drop in test AUC when shuffled (30 repeats)")
        _grid(ax, "x")
    fig.tight_layout()
    return _save(fig, "F9_permutation_importance")


def f10_confusion(m, key="C"):
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    fig, ax = plt.subplots(figsize=(4.2, 3.9))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=16,
                    color="white" if cm[i, j] > cm.max() / 2 else INK)
    ax.set_xticks([0, 1], ["No disease", "Disease"])
    ax.set_yticks([0, 1], ["No disease", "Disease"])
    ax.set_xlabel("Predicted (threshold 0.5)")
    ax.set_ylabel("Observed")
    ax.spines[:].set_visible(False)
    ax.set_title(MODEL[key]["name"], loc="left")
    return _save(fig, "F10_confusion_matrix")
