"""Two-stage estimation variants and diagnostics for the Gate 2 re-evaluation."""
from __future__ import annotations

import copy
import warnings

import numpy as np
import scipy.sparse as sp
import torch
from perturbtensor import PerturbTensor
from perturbtensor._two_stage import two_stage_estimate
from perturbtensor.design import padded_indices
from perturbtensor.model import _TrainingData

from . import methods as M

KW = dict(tol=1e-5, patience=3, dtype="float64", device="cpu")
N_STARTS = 100


def refine(model, X, Y, n):
    """Stage 3 from a fitted two-stage model (same as estimation="two_stage_refine",
    without repeating stages 1-2)."""
    m = copy.deepcopy(model)
    X = sp.csr_matrix(X)
    data = _TrainingData(csr=X, Y=Y, weights=n, idx=torch.from_numpy(padded_indices(X)),
                         y=torch.as_tensor(Y, dtype=torch.float64),
                         w=torch.as_tensor(n, dtype=torch.float64))
    l2_gene, l2_orders = m._resolve_l2()
    state = {k: v.detach().clone() for k, v in m.module_.state_dict().items()}
    try:
        final, hist, epoch, conv = m._optimize(m.module_, data, m.loss_, l2_gene, l2_orders,
                                               "lbfgs", None, torch.Generator())
    except FloatingPointError:
        m.module_.load_state_dict(state)
        return m
    m.objective_, m.history_, m.n_epochs_, m.converged_ = final, hist, epoch, conv
    m.estimation = "two_stage_refine"
    return m


class FactorFit:
    """Minimal predictor around the output of `two_stage_estimate` (for oracle fits)."""

    def __init__(self, est):
        self.est = est
        self.restart_objectives_ = est["objectives"]
        self.stage2_objective_ = est["objective"]
        self.objective_ = np.nan

    def main_effects(self):
        return self.est["U"] @ self.est["V"].T

    def interaction_effect(self, pairs):
        i, j = np.asarray(pairs).T
        e = self.est
        return (e["weight"] * e["W"][i] * e["W"][j]) @ e["U"].T

    def predict(self, X):
        X = sp.csr_matrix(X)
        out = self.est["intercept"][None, :] + np.asarray(X @ self.main_effects().T)
        rows = np.flatnonzero(np.diff(X.indptr) == 2)
        if rows.size:
            pairs = np.sort(X.indices[X.indptr[rows][:, None] + np.arange(2)[None, :]], axis=1)
            out[rows] += self.interaction_effect(pairs)
        return out


def fit_family(family, X, Y, n, rank, l2, seed, gene=None):
    """Fit one family at one grid point; returns {variant: model}."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if family == "two_stage":
            m = PerturbTensor(rank=rank, l2=l2, random_state=seed, estimation="two_stage",
                              n_init_stage2=N_STARTS, **KW).fit(X, Y, sample_weight=n)
            return {"two_stage": m, "two_stage_refine": refine(m, X, Y, n)}
        if family in ("fixed_nomain", "subspace_nomain"):
            m = PerturbTensor(rank=rank, l2=l2, random_state=seed, estimation="two_stage",
                              gene_basis=family.split("_")[0], refit_main_effects=False,
                              n_init_stage2=N_STARTS, **KW).fit(X, Y, sample_weight=n)
            return {family: m}
        if family in ("oracle_U_fixed", "oracle_subspace"):
            est = two_stage_estimate(X, Y, n, rank, l2, l2, n_init=N_STARTS, seed=seed, gene=gene,
                                     basis="fixed" if family == "oracle_U_fixed" else "subspace")
            return {family: FactorFit(est)}
    raise ValueError(family)


def select_family(family, X, Y, n, grid, seed, gene=None, n_folds=2):
    """2-fold CV over the training pairs (same folds as `methods.select_and_fit`).

    Returns {variant: (model, chosen grid point with cv_mse)} and, under the key
    "two_stage_cv" for the two_stage family, the variant with the lowest CV error."""
    X = sp.csr_matrix(X)
    folds = M.cv_folds(X, n_folds, seed)
    table = {}
    for rank, l2 in grid:
        errs = {}
        for held in folds:
            keep = np.setdiff1d(np.arange(X.shape[0]), held)
            try:
                fits = fit_family(family, X[keep], Y[keep], n[keep], rank, l2, seed, gene)
                for name, m in fits.items():
                    errs.setdefault(name, []).append(M.weighted_mse(m.predict(X[held]), Y[held],
                                                                    n[held]))
            except FloatingPointError:
                for name in errs or [family]:
                    errs.setdefault(name, []).append(np.inf)
        for name, e in errs.items():
            table.setdefault(name, []).append(dict(rank=rank, l2=l2, cv_mse=float(np.mean(e))))
    out, cache = {}, {}
    for name, rows in table.items():
        best = min(rows, key=lambda r: r["cv_mse"])
        key = (best["rank"], best["l2"])
        if key not in cache:
            cache[key] = fit_family(family, X, Y, n, best["rank"], best["l2"], seed, gene)
        out[name] = (cache[key][name], best)
    if family == "two_stage":
        pick = min(("two_stage", "two_stage_refine"), key=lambda v: out[v][1]["cv_mse"])
        out["two_stage_cv"] = (out[pick][0], dict(out[pick][1], variant=pick))
    return out


# ------------------------------------------------------------------------- diagnostics
def graph_stats(pairs, n_pert):
    """Degrees, connectivity and bipartiteness of the graph of observed pairs.

    With U known, component r of the interaction is a rank-one symmetric completion
    c_ij = w_i w_j on this graph: it is determined (up to a global sign) on a connected
    component iff that component contains an odd cycle (is not bipartite)."""
    adj = [[] for _ in range(n_pert)]
    for i, j in pairs:
        adj[i].append(j)
        adj[j].append(i)
    deg = np.array([len(a) for a in adj])
    colour = -np.ones(n_pert, dtype=int)
    n_comp = n_odd = covered = 0
    for s in range(n_pert):
        if colour[s] >= 0:
            continue
        n_comp += 1
        colour[s] = 0
        stack, nodes, odd = [s], [s], False
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if colour[v] < 0:
                    colour[v] = 1 - colour[u]
                    stack.append(v)
                    nodes.append(v)
                elif colour[v] == colour[u]:
                    odd = True
        if odd:
            n_odd += 1
            covered += len(nodes)
    return dict(deg_min=int(deg.min()), deg_mean=float(deg.mean()), deg_max=int(deg.max()),
                n_isolated=int((deg == 0).sum()), n_deg_le1=int((deg <= 1).sum()),
                n_components=n_comp, n_nonbipartite_components=n_odd,
                frac_vertices_in_nonbipartite=covered / n_pert)


def jacobian_deficiency(W, pairs, rank, free_basis):
    """Local identifiability of the noise-free latent problem at the truth.

    Map: (W, M) -> {M (w_i * w_j)} over the observed pairs, evaluated at M = I.
    Returns (number of free parameters after removing the scale gauge) - (Jacobian rank);
    a positive value means that a continuous family of factors fits the observed pairs
    exactly, i.e. unobserved pairs are not determined even without noise."""
    P, R = W.shape
    n = len(pairs)
    cols = P * R + (R * R if free_basis else 0)
    J = np.zeros((n * R, cols))
    for c, (i, j) in enumerate(pairs):
        for r in range(R):
            J[c * R + r, i * R + r] = W[j, r]
            J[c * R + r, j * R + r] = W[i, r]
            if free_basis:  # d/dM[k, r] of M (w_i*w_j) is (w_i*w_j)[r] e_k
                for k in range(R):
                    J[c * R + k, P * R + k * R + r] = W[i, r] * W[j, r]
    s = np.linalg.svd(J, compute_uv=False)
    jrank = int((s > s[0] * 1e-9).sum())
    gauge = R if free_basis else 0
    return cols - gauge - jrank


def principal_angles(A, B):
    """Principal angles (degrees, ascending) between the column spaces of A and B."""
    qa, _ = np.linalg.qr(A)
    qb, _ = np.linalg.qr(B)
    s = np.clip(np.linalg.svd(qa.T @ qb, compute_uv=False), -1, 1)
    return np.degrees(np.arccos(s))
