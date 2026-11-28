"""Evaluation metrics on condition means.

`pred`, `obs` are (n_conditions, G) mean expression profiles; `ctrl` is the control mean.
The GEARS metrics follow `gears.inference.compute_metrics` / `deeper_analysis`
(cell-gears 0.1.2): they are computed per perturbation on mean profiles and then averaged.
"""
from __future__ import annotations

import numpy as np


def _pearson(a, b):
    a, b = a - a.mean(), b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else 0.0  # GEARS sets NaN to 0


def _spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return _pearson(ra.astype(float), rb.astype(float))


def per_condition(pred, obs, ctrl, de_idx=None, additive_obs=None):
    """Metrics of one condition. `de_idx`: indices of the top-20 DE genes (GEARS list).
    `additive_obs`: observed additive expectation Y_i + Y_j - Y_0 for a double."""
    d_pred, d_obs = pred - ctrl, obs - ctrl
    out = dict(
        mse=float(((pred - obs) ** 2).mean()),
        rmse=float(np.sqrt(((pred - obs) ** 2).mean())),
        pearson=_pearson(pred, obs),
        spearman=_spearman(pred, obs),
        pearson_delta=_pearson(d_pred, d_obs),
        spearman_delta=_spearman(d_pred, d_obs),
        l2=float(np.sqrt(((pred - obs) ** 2).sum())),
    )
    if de_idx is not None and len(de_idx):
        out.update(
            mse_de20=float(((pred[de_idx] - obs[de_idx]) ** 2).mean()),
            pearson_de20=_pearson(pred[de_idx], obs[de_idx]),
            pearson_delta_de20=_pearson(d_pred[de_idx], d_obs[de_idx]),
            frac_opposite_de20=float((np.sign(d_pred[de_idx]) != np.sign(d_obs[de_idx])).mean()),
        )
    if additive_obs is not None:
        # non-additive interaction: Delta_ij = Y_ij - Y_i - Y_j + Y_0
        gi_obs, gi_pred = obs - additive_obs, pred - additive_obs
        out.update(
            gi_mse=float(((gi_pred - gi_obs) ** 2).mean()),
            gi_mse_additive=float((gi_obs ** 2).mean()),  # error of predicting Delta = 0
            gi_pearson=_pearson(gi_pred, gi_obs),
            gi_spearman=_spearman(gi_pred, gi_obs),
        )
        if de_idx is not None and len(de_idx):
            out.update(gi_mse_de20=float(((gi_pred[de_idx] - gi_obs[de_idx]) ** 2).mean()),
                       gi_mse_additive_de20=float((gi_obs[de_idx] ** 2).mean()))
    return out


def deg_overlap(pred, obs, ctrl, k=20):
    """Jaccard overlap of the top-k genes by absolute change relative to control."""
    a = set(np.argsort(-np.abs(pred - ctrl))[:k])
    b = set(np.argsort(-np.abs(obs - ctrl))[:k])
    return len(a & b) / len(a | b)
