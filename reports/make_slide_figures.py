"""Slide versions of the figures (large type), read from the final result tables."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src import harmonize, preprocess
from src.config import FEATURES
from src.figures import MODEL

R = REPO / "results" / "final"
OUT = REPO / "reports" / "slide_figures"; OUT.mkdir(exist_ok=True)
INK, BODY, MUTED, LINE = "#16202E", "#3E4A5A", "#6B7684", "#E1E5EA"
BLUE, GREY, ORANGE, GREEN = "#2563A8", "#A7B0BB", "#C2571A", "#3F8F5E"
plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "font.size": 18, "axes.edgecolor": GREY,
                     "axes.labelcolor": INK, "xtick.color": BODY, "ytick.color": BODY,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200,
                     "savefig.bbox": "tight", "savefig.facecolor": "white"})
SITES = ["Cleveland", "Hungary", "Switzerland", "VA Long Beach"]


def save(fig, name):
    fig.savefig(OUT / name); plt.close(fig); print(OUT / name)


def grid(ax, axis="y"):
    getattr(ax, f"{axis}axis").grid(True, color=LINE); ax.set_axisbelow(True)


t1 = pd.read_csv(R / "T1_experiments.csv").set_index("experiment")
t2 = pd.read_csv(R / "T2_by_site.csv")
t3 = pd.read_csv(R / "T3_rank_selection.csv")
t4 = pd.read_csv(R / "T4_reconstruction_summary.csv")
t5 = pd.read_csv(R / "T5_permutation_importance.csv")
t7 = pd.read_csv(R / "T7_test_predictions.csv")
t8 = pd.read_csv(R / "T8_completed_features.csv", index_col=0)

# rank
fig, ax = plt.subplots(figsize=(7.6, 5.0))
ax.axhline(1, color=MUTED, ls="--", lw=2)
ax.text(10.3, 0.994, "median/mode", ha="right", va="top", color=MUTED, fontsize=15)
ax.errorbar(t3["rank"], t3["mean"], yerr=t3["sd"], color=BLUE, marker="o", ms=9, lw=3, capsize=4)
ax.scatter([1], [t3["mean"].iloc[0]], s=420, facecolor="none", edgecolor=INK, lw=2, zorder=3)
ax.set_xlabel("Rank of the completion model"); ax.set_ylabel("Error relative to median/mode")
grid(ax); save(fig, "S_rank.png")

# measured vs imputed
_, df, _ = harmonize.run()
was_missing = df.loc[t8.index, FEATURES].isna()
fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
for ax, col in zip(axes, ["slope", "ca", "thal"]):
    obs = t8.loc[~was_missing[col], col].value_counts(normalize=True)
    imp = t8.loc[was_missing[col], col].value_counts(normalize=True)
    cats = sorted(set(obs.index) | set(imp.index)); x = np.arange(len(cats))
    ax.bar(x - 0.2, [obs.get(c, 0) * 100 for c in cats], 0.4, color=GREY, label="measured")
    ax.bar(x + 0.2, [imp.get(c, 0) * 100 for c in cats], 0.4, color=BLUE, label="imputed")
    ax.set_xticks(x, [f"{c:g}" for c in cats])
    ax.set_title(f"{col}: {int((~was_missing[col]).sum())} measured · {int(was_missing[col].sum())} imputed",
                 loc="left", fontsize=17, color=INK)
    grid(ax)
axes[0].set_ylabel("% of patients")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, -0.07))
fig.tight_layout(rect=(0, 0.06, 1, 1)); save(fig, "S_imputed.png")

# ROC
fig, ax = plt.subplots(figsize=(7.2, 6.6))
for k in ["A", "B", "C", "D"]:
    fpr, tpr, _ = roc_curve(t7.target, t7[k])
    ax.plot(fpr, tpr, lw=3, color=MODEL[k]["color"], ls=MODEL[k]["ls"],
            label=f"{MODEL[k]['name']}  {roc_auc_score(t7.target, t7[k]):.3f}")
ax.plot([0, 1], [0, 1], color=LINE, lw=1.5)
ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
ax.legend(frameon=False, loc="lower right", title="Test AUC", title_fontsize=17, fontsize=16, alignment="left")
save(fig, "S_roc.png")

# sites
fig, ax = plt.subplots(figsize=(12.5, 5.8))
x = np.arange(4); w = 0.2
for i, k in enumerate(["A", "B", "C", "D"]):
    g = t2[t2.experiment == k].set_index("site")
    v = [g.loc[s, "auc"] for s in SITES]
    bars = ax.bar(x + (i - 1.5) * w, v, w, color=MODEL[k]["color"], label=MODEL[k]["name"])
    for b, val in zip(bars, v):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.012, f"{val:.2f}", ha="center", fontsize=11.5, color=INK)
g = t2[t2.experiment == "A"].set_index("site")
ax.set_xticks(x, [f"{s}\n{int(g.loc[s,'n_pos'])} / {int(g.loc[s,'n_neg'])}" for s in SITES], fontsize=17)
ax.set_xlabel("Test patients with / without disease"); ax.set_ylim(0, 1.08); ax.set_ylabel("Test AUC")
ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.15), fontsize=15)
grid(ax); save(fig, "S_sites.png")

# importance
fig, axes = plt.subplots(1, 2, figsize=(13, 6.4))
for ax, k in zip(axes, ["C", "D"]):
    imp = t5[t5.experiment == k].sort_values("auc_drop")
    ax.barh(imp.variable, imp.auc_drop, xerr=imp.sd,
            color=[BLUE if v in ("slope", "ca", "thal") else "#CDD3DA" for v in imp.variable],
            error_kw=dict(ecolor=MUTED, lw=1.2))
    ax.axvline(0, color=MUTED, lw=1); ax.set_title(MODEL[k]["name"], loc="left", color=INK)
    ax.set_xlabel("Drop in test AUC when shuffled"); grid(ax, "x")
fig.tight_layout(); save(fig, "S_importance.png")

