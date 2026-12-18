"""Step 5 (D8): inductive low-rank completion of the clinical predictors.

`LowRankClinicalCompleter` learns everything from the training patients only and
then reconstructs any patient's missing values from that frozen model.

Representation (one row per patient)
  * 5 continuous variables (age, trestbps, chol, thalach, oldpeak)
  * ca, a count from 0 to 3, kept as one numeric column
  * 3 binary variables (sex, fbs, exang) as 0/1 columns
  * 4 nominal variables (cp, restecg, slope, thal) as one-hot blocks with the
    codebook levels; a missing nominal value masks its whole block
  * optionally the diagnosis (0/1) as one more column, if use_outcome=True
Every column is z-scored with means and SDs estimated from observed training
values. Each column of a k-level block is multiplied by 1/sqrt(k), so a block
carries about the same weight as one single-column variable.

fit (training patients only)
  1. choose the rank on the training data (see `select_rank`) unless given;
  2. iterative truncated SVD: fill missing cells with 0 (the training mean),
     take the rank-k SVD, copy the approximation into the missing cells only,
     repeat until the relative change of the filled cells < tol or max_iter;
  3. keep the k right singular vectors V (p x k), the scaling and the codebook.

transform (any patient, one row at a time)
  For a patient with observed coordinates O, solve the ridge problem
      u = argmin ||z_O - V_O u||^2 + lambda ||u||^2
  with numpy.linalg.solve, then z_hat = V u. Missing values are decoded from
  z_hat in original units: continuous as is, ca rounded and clipped to 0-3,
  binary at 0.5, nominal as the block's largest value. Measured values are
  never changed. A patient with fewer observed coordinates than the rank gets
  the training mean (continuous) or training mode (others) instead.
  If `y_observed` is passed and the model was fitted with use_outcome=True,
  the diagnosis is used as one more observed coordinate in the projection.

The design follows the idea of SVDimpute (Troyanskaya et al. 2001), adapted:
mixed-type encoding with weighted one-hot blocks, a frozen training basis and a
ridge projection for new patients.
"""
import warnings

import numpy as np
import pandas as pd

from .config import (ASSESS_SEEDS, BINARY, CODEBOOK, COMPLETION_MAX_ITER,
                     COMPLETION_TOL, CONTINUOUS, COUNT, FEATURES,
                     PROJECTION_RIDGE, RANK_GRID, RANK_MASK_REPEATS,
                     RANK_MASK_SHARE)

TARGET = "target"


def _layout(use_outcome):
    """Column names of the completion matrix and the variable each belongs to."""
    cols, owner, weight = [], [], []
    for v in CONTINUOUS + list(COUNT) + BINARY:
        cols.append(v); owner.append(v); weight.append(1.0)
    for v, levels in CODEBOOK.items():
        for lev in levels:
            cols.append(f"{v}={lev}"); owner.append(v); weight.append(1 / np.sqrt(len(levels)))
    if use_outcome:
        cols.append(TARGET); owner.append(TARGET); weight.append(1.0)
    return cols, np.array(owner), np.array(weight)


def encode(X, cols, y=None):
    """Raw (unscaled) completion matrix with NaN for missing values."""
    n = len(X)
    M = np.full((n, len(cols)), np.nan)
    pos = {c: i for i, c in enumerate(cols)}
    for v in CONTINUOUS + list(COUNT) + BINARY:
        M[:, pos[v]] = X[v].to_numpy(dtype=float)
    for v, levels in CODEBOOK.items():
        x = X[v].to_numpy(dtype=float)
        seen = ~np.isnan(x)
        bad = seen & ~np.isin(x, levels)
        if bad.any():
            raise ValueError(f"{v}: codes outside the codebook {levels}: {sorted(set(x[bad]))}")
        for lev in levels:
            col = np.where(seen, (x == lev).astype(float), np.nan)
            M[:, pos[f"{v}={lev}"]] = col
    if TARGET in pos and y is not None:
        M[:, pos[TARGET]] = np.asarray(y, dtype=float)
    return M


def iterative_svd(Z, rank, max_iter=COMPLETION_MAX_ITER, tol=COMPLETION_TOL):
    """Iterative truncated SVD on a scaled matrix with NaN cells."""
    missing = np.isnan(Z)
    filled = np.where(missing, 0.0, Z)
    info = {"iterations": 0, "final_change": 0.0, "converged": True,
            "tolerance": tol, "max_iter": max_iter, "missing_cells": int(missing.sum())}
    if missing.any():
        info["converged"] = False
        for it in range(1, max_iter + 1):
            U, s, Vt = np.linalg.svd(filled, full_matrices=False)
            approx = (U[:, :rank] * s[:rank]) @ Vt[:rank]
            new = np.where(missing, approx, Z)
            denom = max(float(np.sum(filled[missing] ** 2)), 1e-12)
            change = float(np.sum((new - filled)[missing] ** 2)) / denom
            filled = new
            info.update(iterations=it, final_change=change)
            if change < tol:
                info["converged"] = True
                break
        if not info["converged"]:
            warnings.warn(f"iterative SVD stopped at max_iter={max_iter} "
                          f"(relative change {info['final_change']:.2e} > tol {tol:.0e})")
    U, s, Vt = np.linalg.svd(filled, full_matrices=False)
    return Vt[:rank].T, s[:rank], info


class LowRankClinicalCompleter:
    def __init__(self, rank=None, use_outcome=True, ridge=PROJECTION_RIDGE,
                 rank_grid=RANK_GRID, mask_share=RANK_MASK_SHARE,
                 mask_repeats=RANK_MASK_REPEATS):
        self.rank = rank
        self.use_outcome = use_outcome
        self.ridge = ridge
        self.rank_grid = rank_grid
        self.mask_share = mask_share
        self.mask_repeats = mask_repeats

    # ------------------------------------------------------------------ fit
    def fit(self, X_train, y_train=None):
        X_train = X_train[FEATURES]
        if self.use_outcome and y_train is None:
            raise ValueError("use_outcome=True needs the training diagnoses")
        self.cols_, self.owner_, self.weight_ = _layout(self.use_outcome)
        if self.rank is None:
            self.rank_table_ = select_rank(X_train, y_train, self.use_outcome, self.ridge,
                                           self.rank_grid, self.mask_share, self.mask_repeats)
            self.rank_ = int(self.rank_table_.attrs["chosen_rank"])
        else:
            self.rank_table_ = None
            self.rank_ = int(self.rank)
        M = encode(X_train, self.cols_, y_train if self.use_outcome else None)
        observed = ~np.isnan(M)
        if (observed.sum(axis=0) == 0).any():
            empty = [c for c, k in zip(self.cols_, observed.sum(axis=0)) if k == 0]
            raise ValueError(f"no observed training values for {empty}")
        self.mean_ = np.nanmean(M, axis=0)
        sd = np.nanstd(M, axis=0)
        self.zero_variance_ = [c for c, s in zip(self.cols_, sd) if s == 0]
        sd[sd == 0] = 1.0          # a constant column contributes 0 after centring
        self.sd_ = sd
        Z = (M - self.mean_) / self.sd_ * self.weight_
        self.V_, self.singular_values_, self.fit_info_ = iterative_svd(Z, self.rank_)
        # training-derived fallbacks for patients with too few observed values
        self.fallback_ = {}
        for v in CONTINUOUS:
            self.fallback_[v] = float(X_train[v].mean())
        for v in list(COUNT) + BINARY + list(CODEBOOK):
            self.fallback_[v] = float(X_train[v].mode().iloc[0])
        self.n_train_ = len(X_train)
        return self

    # ------------------------------------------------------------ transform
    def transform(self, X_new, y_observed=None):
        X_new = X_new[FEATURES]
        y_use = y_observed if (self.use_outcome and y_observed is not None) else None
        M = encode(X_new, self.cols_, y_use)
        Z = (M - self.mean_) / self.sd_ * self.weight_
        Zhat = np.zeros_like(Z)
        k = self.rank_
        fallback_rows = np.zeros(len(Z), dtype=bool)
        lam = self.ridge * np.eye(k)
        for i in range(len(Z)):
            obs = ~np.isnan(Z[i])
            if obs.sum() < k:
                fallback_rows[i] = True
                continue
            Vo = self.V_[obs]
            u = np.linalg.solve(Vo.T @ Vo + lam, Vo.T @ Z[i, obs])
            Zhat[i] = self.V_ @ u
        raw = Zhat / self.weight_ * self.sd_ + self.mean_
        out = X_new.copy()
        pos = {c: j for j, c in enumerate(self.cols_)}
        for v in CONTINUOUS:
            m = out[v].isna().to_numpy()
            out.loc[m, v] = raw[m, pos[v]]
        for v, (lo, hi) in COUNT.items():
            m = out[v].isna().to_numpy()
            out.loc[m, v] = np.clip(np.round(raw[m, pos[v]]), lo, hi)
        for v in BINARY:
            m = out[v].isna().to_numpy()
            out.loc[m, v] = (raw[m, pos[v]] >= 0.5).astype(float)
        for v, levels in CODEBOOK.items():
            m = out[v].isna().to_numpy()
            block = raw[:, [pos[f"{v}={lev}"] for lev in levels]]
            out.loc[m, v] = np.array(levels, dtype=float)[block[m].argmax(axis=1)]
        if fallback_rows.any():
            for v in FEATURES:
                m = fallback_rows & X_new[v].isna().to_numpy()
                out.loc[m, v] = self.fallback_[v]
        self.last_fallback_rows_ = int(fallback_rows.sum())
        return out

    def fit_transform(self, X_train, y_train=None):
        return self.fit(X_train, y_train).transform(X_train, y_train)


# ---------------------------------------------------------------- validation
def _hide(X, share, seed):
    """Hide a share of the observed (patient, variable) values; returns masked copy and cells."""
    rng = np.random.default_rng(seed)
    cells = np.argwhere(X[FEATURES].notna().to_numpy())
    pick = cells[rng.choice(len(cells), int(share * len(cells)), replace=False)]
    arr = X[FEATURES].to_numpy(dtype=float, copy=True)
    arr[pick[:, 0], pick[:, 1]] = np.nan
    Xm = pd.DataFrame(arr, columns=FEATURES, index=X.index)
    return Xm, pick


def _baseline(X_masked):
    """Median for continuous and ca, mode for binary and nominal, from the masked training data."""
    out = X_masked.copy()
    for v in FEATURES:
        fill = X_masked[v].median() if v in CONTINUOUS + list(COUNT) else X_masked[v].mode().iloc[0]
        out[v] = out[v].fillna(fill)
    return out


def _errors(truth, est, pick, X_masked):
    """Per-variable error on the hidden cells: RMSE/SD for continuous and ca,
    misclassification rate for binary and nominal."""
    res = {}
    for j, v in enumerate(FEATURES):
        rows = pick[pick[:, 1] == j, 0]
        if len(rows) < 5:
            continue
        t = truth[v].to_numpy()[rows]
        e = est[v].to_numpy()[rows]
        if v in CONTINUOUS + list(COUNT):
            sd = X_masked[v].std()
            res[v] = float(np.sqrt(np.mean((t - e) ** 2)) / sd)
        else:
            res[v] = float(np.mean(t != e))
    return res


def select_rank(X_train, y_train, use_outcome, ridge=PROJECTION_RIDGE, grid=RANK_GRID,
                share=RANK_MASK_SHARE, repeats=RANK_MASK_REPEATS):
    """Choose the rank on training data only.

    Criterion, fixed in advance: the mean over variables of (error of the
    low-rank reconstruction / error of the median-mode baseline) on the hidden
    cells. Values below 1 beat the baseline. The same masks are used for every
    rank. Hidden cells are reconstructed without the diagnosis, as for a new
    patient; scaling is re-estimated after masking.
    """
    rows = []
    for r in range(repeats):
        Xm, pick = _hide(X_train, share, seed=r)
        base_err = _errors(X_train[FEATURES], _baseline(Xm), pick, Xm)
        for k in grid:
            comp = LowRankClinicalCompleter(rank=k, use_outcome=use_outcome, ridge=ridge)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                comp.fit(Xm, y_train)
            est = comp.transform(Xm, None)
            err = _errors(X_train[FEATURES], est, pick, Xm)
            rel = np.mean([err[v] / base_err[v] for v in err if base_err[v] > 0])
            rows.append({"repeat": r, "rank": k, "relative_error": rel,
                         "converged": comp.fit_info_["converged"],
                         "iterations": comp.fit_info_["iterations"],
                         "warnings": len(caught)})
    t = pd.DataFrame(rows)
    table = (t.groupby("rank").agg(mean=("relative_error", "mean"), sd=("relative_error", "std"),
                                   all_converged=("converged", "all"),
                                   max_iterations=("iterations", "max"))
             .reset_index())
    best = table.loc[table["mean"].idxmin(), "rank"]
    table.attrs["chosen_rank"] = int(best)
    table.attrs["per_repeat"] = t
    return table


def _f1_macro(t, e, levels):
    f1s = []
    for lev in levels:
        tp = np.sum((t == lev) & (e == lev)); fp = np.sum((t != lev) & (e == lev))
        fn = np.sum((t == lev) & (e != lev))
        if tp + fp + fn == 0:
            continue
        f1s.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1s)) if f1s else np.nan


def assess_reconstruction(X_train, y_train, rank, use_outcome, seeds=ASSESS_SEEDS,
                          share=RANK_MASK_SHARE, ridge=PROJECTION_RIDGE):
    """Reconstruction quality on fresh masks (not those used to choose the rank),
    per variable, for the low-rank model and the median/mode baseline."""
    rows = []
    for seed in seeds:
        Xm, pick = _hide(X_train, share, seed=seed)
        comp = LowRankClinicalCompleter(rank=rank, use_outcome=use_outcome, ridge=ridge)
        comp.fit(Xm, y_train)
        est = {"low-rank": comp.transform(Xm, None), "median/mode": _baseline(Xm)}
        for j, v in enumerate(FEATURES):
            idx = pick[pick[:, 1] == j, 0]
            if len(idx) == 0:
                continue
            t = X_train[v].to_numpy()[idx]
            for method, E in est.items():
                e = E[v].to_numpy()[idx]
                row = {"seed": seed, "variable": v, "method": method, "n_hidden": int(len(idx))}
                if v in CONTINUOUS:
                    sd = Xm[v].std()
                    row.update(rmse=float(np.sqrt(np.mean((t - e) ** 2))),
                               mae=float(np.mean(np.abs(t - e))),
                               std_rmse=float(np.sqrt(np.mean((t - e) ** 2)) / sd))
                elif v in COUNT:
                    row.update(mae=float(np.mean(np.abs(t - e))),
                               exact=float(np.mean(t == e)))
                else:
                    levels = CODEBOOK.get(v, [0, 1])
                    row.update(accuracy=float(np.mean(t == e)), macro_f1=_f1_macro(t, e, levels))
                rows.append(row)
    return pd.DataFrame(rows)
