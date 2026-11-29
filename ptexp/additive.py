"""Additive regressions with closed-form solutions (no interaction term).

All models predict  Y_hat = mu + X A^T  and minimise, with weights w_c = n_c / sum(n),

    sum_c w_c ||y_c - mu - A x_c||^2  +  lam ||A||_F^2      subject to  rank(A) <= rank.

The intercept mu is never penalised.

    lam = 0, rank = None : weighted OLS
    lam > 0, rank = None : ridge
    lam = 0, rank = r    : reduced rank regression (RRR)
    lam > 0, rank = r    : reduced rank ridge regression (Mukherjee & Zhu 2011)

For any A the optimal intercept is  mu = ybar - A xbar  (weighted means), so the problem is
solved on the weighted-centred data.  The rank constraint is solved exactly by projecting the
full-rank solution on the leading right singular vectors of the fitted values of the
ridge-augmented data  [sqrt(w) Xc ; sqrt(lam) I],  [sqrt(w) Yc ; 0].
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def _dense(X):
    return np.asarray(X.todense() if sp.issparse(X) else X, dtype=np.float64)


class Path:
    """Solutions for one lam and every rank (one SVD)."""

    def __init__(self, X, Y, n, lam=0.0):
        X, Y = _dense(X), np.asarray(Y, dtype=np.float64)
        w = np.asarray(n, dtype=np.float64) / np.sum(n)
        self.xbar, self.ybar = w @ X, w @ Y
        s = np.sqrt(w)[:, None]
        Xc, Yc = s * (X - self.xbar), s * (Y - self.ybar)
        if lam > 0:
            self.coef = np.linalg.solve(Xc.T @ Xc + lam * np.eye(X.shape[1]), Xc.T @ Yc)
            fitted = np.vstack([Xc @ self.coef, np.sqrt(lam) * self.coef])
        else:
            self.coef = np.linalg.lstsq(Xc, Yc, rcond=None)[0]  # (P, G)
            fitted = Xc @ self.coef
        self.max_rank = min(X.shape[1], Y.shape[1])
        _, self.sv_fitted, self.vt = np.linalg.svd(fitted, full_matrices=False)

    def solution(self, rank=None):
        """(mu, coef) with coef of shape (P, G), i.e. A^T."""
        coef = self.coef
        if rank is not None and rank < self.max_rank:
            v = self.vt[:rank]
            coef = (coef @ v.T) @ v
        return self.ybar - self.xbar @ coef, coef


def fit(X, Y, n, lam=0.0, rank=None):
    return Path(X, Y, n, lam).solution(rank)


def predict(mu, coef, X):
    return mu[None, :] + _dense(X) @ coef


def objective(mu, coef, X, Y, n, lam=0.0):
    w = np.asarray(n, dtype=np.float64) / np.sum(n)
    res = np.asarray(Y, dtype=np.float64) - predict(mu, coef, X)
    return float((w[:, None] * res ** 2).sum() + lam * (coef ** 2).sum())
