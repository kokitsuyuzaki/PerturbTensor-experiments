"""PerturbTensor with pairwise interaction factors restricted by external perturbation
features, W = H B (perturbtensor >= 0.4.0): feature matrices, fits and identifiability.

All feature matrices are (P, k) and are passed as `perturbation_features` with
`feature_rank=None`, so that H is an orthonormal basis of their column space.  The model
depends on H only through that space (H -> H Q, B -> Q^T B leaves the predictions and the
penalty unchanged)."""
from __future__ import annotations

import warnings

import numpy as np
import scipy.sparse as sp
from perturbtensor import PerturbTensor
from perturbtensor._init import estimate_additive_effects

from . import two_stage as T

KINDS = ("tfact", "shuffle1", "shuffle2", "shuffle3", "random1", "random2", "random3",
         "single_svd")
D_MAX = 20
N_INIT = 5  # joint; stage 2 of the two-stage estimation uses T.N_STARTS (100)


def leading(F, d):
    """(P, d): leading d left singular vectors of F times their singular values.
    Rows of F that are all zero stay exactly zero."""
    F = np.asarray(F, dtype=np.float64)
    u, s, _ = np.linalg.svd(F, full_matrices=False)
    out = u[:, :d] * s[:d]
    out[~np.any(F != 0, axis=1)] = 0.0
    return out


def external_features(F_tfact, d_max=D_MAX):
    """Feature matrices that do not depend on the expression data, each (P, d_max) with
    columns ordered so that the first d columns give the rank-d basis.

    tfact      leading singular directions of the TFActProfiler matrix (ptexp.grn)
    shuffleK   the same matrix with its rows permuted over the perturbation genes
    randomK    random orthonormal columns (QR of a Gaussian matrix)
    """
    P = F_tfact.shape[0]
    tf = leading(F_tfact, d_max)
    out = {"tfact": tf}
    for k in (1, 2, 3):
        out[f"shuffle{k}"] = tf[np.random.default_rng(100 + k).permutation(P)]
        q, _ = np.linalg.qr(np.random.default_rng(200 + k).standard_normal((P, d_max)))
        out[f"random{k}"] = q
    return out


def single_svd_features(X, Z, n, d_max=D_MAX):
    """Perturbation-side directions of the main effects estimated from controls and single
    perturbations (least squares): leading left singular vectors of A_ls^T (P x genes)."""
    _, A = estimate_additive_effects(sp.csr_matrix(X), Z, n)
    return leading(A.T, d_max)


def fit(family, X, Z, n, rank, l2, seed, F):
    """Fit one family at one grid point with feature matrix F (P, d) (None = no features).
    Returns {variant: model}; `shared` -> pt_joint, `two_stage` -> pt_two_stage and
    pt_two_stage_refine.  Settings are those of the final PoC (ptexp.methods,
    ptexp.two_stage)."""
    rank = int(min(rank, X.shape[1], Z.shape[1]))
    kw = dict(rank=rank, l2=l2, random_state=seed, **T.KW)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if family == "shared":
            m = PerturbTensor(n_init=N_INIT, **kw).fit(X, Z, sample_weight=n,
                                                       perturbation_features=F)
            return {"pt_joint": m}
        if family == "two_stage":
            m = PerturbTensor(estimation="two_stage", n_init_stage2=T.N_STARTS, **kw).fit(
                X, Z, sample_weight=n, perturbation_features=F)
            return {"pt_two_stage": m, "pt_two_stage_refine": T.refine(m, X, Z, n)}
    raise ValueError(family)


def n_parameters(model):
    """Learned numbers: total, and those of the pairwise perturbation factors (B or W)."""
    mod = model.module_
    total = sum(q.numel() for q in mod.parameters() if q.requires_grad)
    return int(total), int(mod.pert_parameter(2).numel())


# ------------------------------------------------------------------------ identifiability
def jacobian(H, Bc, pairs, free_basis=True):
    """Jacobian of (Bc, M) -> {M ((H_i Bc) * (H_j Bc))}_pairs at M = I.

    H (P, d), Bc (d, R).  Rows: pairs x R latent coordinates.  Columns: Bc (d R), then
    M (R R) if free_basis.  H = identity gives the unrestricted model."""
    d, R = Bc.shape
    W = H @ Bc
    J = np.zeros((len(pairs) * R, d * R + (R * R if free_basis else 0)))
    for c, (i, j) in enumerate(pairs):
        rows = c * R + np.arange(R)
        # d (w_i * w_j)[r] / d Bc[a, r] = H[i, a] W[j, r] + H[j, a] W[i, r]
        blk = H[i][:, None] * W[j][None, :] + H[j][:, None] * W[i][None, :]  # (d, R)
        for a in range(d):
            J[rows, a * R + np.arange(R)] = blk[a]
        if free_basis:  # d / d M[k, r] = (w_i * w_j)[r] e_k
            prod = W[i] * W[j]
            for r in range(R):
                J[rows, d * R + np.arange(R) * R + r] = prod[r]
    return J


def local_identifiability(H, train_pairs, test_pairs, R, rng, free_basis=True, tol=1e-9):
    """Local diagnosis at a generic point Bc ~ N(0, 1).

    Returns the number of free parameters (after removing the R scale gauges of the free
    basis), the Jacobian rank on the training pairs, and for every test pair the share of its
    own Jacobian that lies in the row space of the training Jacobian (1 = every first-order
    change of the parameters that leaves all training interactions unchanged also leaves this
    pair unchanged).  This is a statement about first-order changes around one point; it
    excludes neither distant alternative solutions nor a wrong H."""
    d = H.shape[1]
    Bc = rng.standard_normal((d, R))
    Jt = jacobian(H, Bc, train_pairs, free_basis)
    _, s, vt = np.linalg.svd(Jt, full_matrices=False)
    keep = s > s[0] * tol
    V = vt[keep]
    Jq = jacobian(H, Bc, test_pairs, free_basis)
    res = Jq - (Jq @ V.T) @ V
    num = (res.reshape(len(test_pairs), -1) ** 2).sum(1)
    den = (Jq.reshape(len(test_pairs), -1) ** 2).sum(1)
    share = np.where(den > 0, 1 - num / np.maximum(den, 1e-300), np.nan)  # nan: no interaction
    n_free = Jt.shape[1] - (R if free_basis else 0)
    return dict(n_free=int(n_free), jac_rank=int(keep.sum()), n_equations=int(Jt.shape[0]),
                share=share)
