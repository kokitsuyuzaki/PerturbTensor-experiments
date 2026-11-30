"""Bilinear regression with fixed embeddings on Norman (protocol of scripts/final/run_final.py).

    Y_hat = 1 b^T + (X H) W^T G^T        G: gene embedding, H: perturbation-gene embedding

Settings fixed before the held-out pairs were evaluated: docs/bilinear_regression_report.md,
section 5.  Model, penalty and checks: ptexp/bilinear.py, scripts/bilinear/check_bilinear.py.

Benchmark model (extension of the original): cell-count weights, intercept estimated jointly
and not penalised, Gram penalty as in the original with separate lam_g and lam_p.  With this
penalty the two sides separate (ptexp.bilinear, "fast path"): ridge regression of the
expression on the perturbation features, followed by the gene-side smoother
G (G^T G + lam_g I)^-1 G^T.

Embeddings (types):
    I         identity
    svd       gene side: left singular vectors of the training responses (fit rows - control);
              perturbation side: left singular vectors of the single-perturbation effects
    tf_raw    TFActProfiler weights (ptexp.grn), scaled to spectral norm 1
    tf_svd    leading singular vectors of tf_raw
    shuf_*    tf_* with the gene labels permuted
    rand      random orthonormal columns;  rand_raw: Gaussian matrix of the shape of tf_raw
    orig      the original model: K = 10 PCA of the training data, perturbation embedding =
              gene embedding of the perturbed gene, lam = 0.1 on both sides, no weights,
              intercept = row means (no tuning)

--step prepare : external embeddings (no expression data)
--step run     : 5-fold CV over the training doubles, then fit and predict the held-out pairs
                 (x1: coefficients from control + singles; x2: + training doubles)
"""
import os

for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "4")
import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "final"))
import run_final as F  # noqa: E402

from ptexp import bilinear as BL  # noqa: E402
from ptexp import grn  # noqa: E402
from ptexp import methods as M  # noqa: E402

DIMS = (2, 5, 10, 20, 40, 80)
LAMS = tuple(float(f"{10 ** e:.3g}") for e in np.arange(-7, 1.01, 0.5))  # as in the ablation
LGS = (1e-6, 1e-4, 1e-2, 1.0)  # gene-side ridge of the raw (non-orthonormal) embeddings
REPS = 3  # replicates of the shuffled and random controls
OUT, CACHE = "results/bilinear", "data/bilinear/embeddings.npz"
RAW = ("tf_raw", "shuf_raw", "rand_raw")
CONTROL_OF = {"shuf_raw": "tf_raw", "shuf_svd": "tf_svd", "rand_raw": "tf_raw", "rand": "tf_svd"}
COMBOS = [
    ("I", "I"), ("svd", "I"), ("I", "svd"), ("svd", "svd"),
    ("tf_raw", "I"), ("tf_svd", "I"), ("I", "tf_raw"), ("I", "tf_svd"),
    ("tf_raw", "tf_raw"), ("tf_svd", "tf_svd"), ("svd", "tf_svd"), ("tf_svd", "svd"),
    ("shuf_raw", "I"), ("shuf_svd", "I"), ("I", "shuf_raw"), ("I", "shuf_svd"),
    ("shuf_raw", "shuf_raw"), ("shuf_svd", "shuf_svd"), ("svd", "shuf_svd"), ("shuf_svd", "svd"),
    ("rand_raw", "I"), ("rand", "I"), ("I", "rand_raw"), ("I", "rand"),
    ("rand_raw", "rand_raw"), ("rand", "rand"), ("svd", "rand"), ("rand", "svd"),
]
EXT = None


def has_reps(t):
    return t in CONTROL_OF


def prepare():
    """External embeddings; nothing here depends on the expression data."""
    D = F.DATA
    genes = [str(g) for g in np.load("data/norman_scfoundation_pb.npz", allow_pickle=True)["genes"]]
    t0 = time.time()
    edges = grn.load_edges()
    Gt, tfs, g_cov = grn.gene_features(edges, genes)
    Ht, p_cov = grn.perturbation_features(edges, D["genes"])
    rng = np.random.default_rng(20261130)
    out = {}
    u, s, _ = np.linalg.svd(Gt, full_matrices=False)
    keep = s > s[0] * 1e-10
    out["g_u"], out["g_s"] = u[:, keep].astype(np.float32), s[keep] / s[0]
    t_gene = time.time() - t0
    for r in range(REPS):
        u, s, _ = np.linalg.svd(rng.standard_normal(Gt.shape), full_matrices=False)
        out[f"g_rand_raw_u{r}"], out[f"g_rand_raw_s{r}"] = u.astype(np.float32), s / s[0]
        out[f"g_rand{r}"] = np.linalg.qr(rng.standard_normal((len(genes), max(DIMS))))[0]
        out[f"g_perm{r}"] = rng.permutation(len(genes))
    u, s, _ = np.linalg.svd(Ht, full_matrices=False)
    keep = s > s[0] * 1e-10
    out["h_u"], out["h_s"] = u[:, keep], s[keep] / s[0]
    for r in range(REPS):
        Hr = BL.compress_rows(rng.standard_normal(Ht.shape))
        out[f"h_rand_raw{r}"] = Hr / np.linalg.norm(Hr, 2)
        out[f"h_rand{r}"] = np.linalg.qr(rng.standard_normal((Ht.shape[0], max(DIMS))))[0]
        out[f"h_perm{r}"] = rng.permutation(Ht.shape[0])
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    np.savez(CACHE, **out)
    top = D["top"]
    info = dict(
        n_edges=len(edges), n_tf=len(tfs), n_targets=edges.target.nunique(),
        genes=len(genes), genes_covered_as_target=int(g_cov.sum()),
        eval_genes_covered_as_target=int(g_cov[top].sum()),
        gene_matrix_rank=int(out["g_s"].size), perturbations=len(D["genes"]),
        perturbations_covered_as_tf=int(p_cov["as_tf"].sum()),
        perturbations_covered_as_target=int(p_cov["as_target"].sum()),
        perturbations_not_covered=" ".join(
            g for g, a, b in zip(D["genes"], p_cov["as_tf"], p_cov["as_target"]) if not (a or b)),
        perturbation_matrix_features=Ht.shape[1], perturbation_matrix_rank=int(out["h_s"].size),
        seconds_gene_svd=t_gene)
    pd.Series(info).to_csv(f"{OUT}/tfactprofiler_coverage.csv", header=["value"])
    print(pd.Series(info).to_string())


def g_options(t):
    if t == "I":
        return [(0, 0.0)]
    return [(0, lg) for lg in LGS] if t in RAW else [(k, 0.0) for k in DIMS]


def h_options(t):
    return [0] if t == "I" or t in RAW else list(DIMS)


def job(seed):
    global EXT
    if EXT is None:
        EXT = dict(np.load(CACHE))
    E_ = EXT
    D = F.DATA
    d = F.seed_data(seed)
    X = np.asarray(d["X"].todense(), dtype=np.float64)
    Z, n, B, Bt = d["Z"], d["n"], d["B"], d["Bt"]
    top = D["top"]
    nP = X.shape[1]
    single = np.flatnonzero(X.sum(1) <= 1)
    ctrl_row = int(np.flatnonzero(X.sum(1) == 0)[0])
    folds = M.cv_folds(d["X"], F.N_FOLDS, seed)
    Xq = np.asarray(d["Xq"].todense(), dtype=np.float64)
    q = len(d["pairs"])
    obs = D["Y"][[D["row"][c] for c in d["test"]]][:, top].astype(np.float64)
    ctrl_top = D["ctrl"][top].astype(np.float64)

    # ---- external gene side: E maps effects in the compressed basis to the 1,000 genes
    def ext_E(u, s):
        utb, ut = u.T.astype(np.float64) @ B, u[top].astype(np.float64)
        return ut, utb, s

    gext = {("tf", 0): ext_E(E_["g_u"], E_["g_s"])}
    for r in range(REPS):
        gext[("shuf", r)] = ext_E(E_["g_u"][E_[f"g_perm{r}"]], E_["g_s"])
        gext[("rand_raw", r)] = ext_E(E_[f"g_rand_raw_u{r}"], E_[f"g_rand_raw_s{r}"])
        gext[("rand", r)] = ext_E(E_[f"g_rand{r}"], np.ones(max(DIMS)))

    def gene_E(t, rep, opt, rows):
        """(1000, dim Z) matrix E with  prediction = ybar + effects @ E.T."""
        k, lg = opt
        if t == "I":
            return Bt
        if t == "svd":  # responses of the fit rows, in the compressed basis
            r = np.setdiff1d(rows, [ctrl_row])
            v = np.linalg.svd(Z[r] - Z[ctrl_row], full_matrices=False)[2][:k].T
            return (Bt @ v) @ v.T
        key = {"tf_raw": ("tf", 0), "tf_svd": ("tf", 0), "shuf_raw": ("shuf", rep),
               "shuf_svd": ("shuf", rep), "rand_raw": ("rand_raw", rep), "rand": ("rand", rep)}[t]
        ut, utb, s = gext[key]
        if t in RAW:
            return (ut * (s ** 2 / (s ** 2 + lg))) @ utb
        return ut[:, :k] @ utb[:k]

    # ---- perturbation side
    ua = np.linalg.svd(Z[single[1:]] - Z[ctrl_row], full_matrices=False)[0]  # singles only
    assert single[0] == ctrl_row and np.array_equal(X[single[1:]], np.eye(nP))
    hu, hs = E_["h_u"], E_["h_s"]

    def pert_H(t, rep, L):
        if t == "I":
            return np.eye(nP)
        if t == "svd":
            return ua[:, :L]
        if t == "tf_raw":
            return hu * hs
        if t == "tf_svd":
            return hu[:, :L]
        if t == "shuf_raw":
            return (hu * hs)[E_[f"h_perm{rep}"]]
        if t == "shuf_svd":
            return hu[E_[f"h_perm{rep}"]][:, :L]
        if t == "rand_raw":
            return E_[f"h_rand_raw{rep}"]
        return E_[f"h_rand{rep}"][:, :L]

    gcfg = sorted({(g, r, o) for g, _ in COMBOS for r in range(REPS if has_reps(g) else 1)
                   for o in g_options(g)})
    hcfg = sorted({(h, r, L) for _, h in COMBOS for r in range(REPS if has_reps(h) else 1)
                   for L in h_options(h)})

    def cells():
        for g, h in COMBOS:
            for rep in range(REPS if (has_reps(g) or has_reps(h)) else 1):
                for go in g_options(g):
                    for L in h_options(h):
                        yield (g, h, rep, go, L)

    cv_rows, grid_rows, pair_rows = [], [], []
    for data in (1, 2):
        fit_rows = single if data == 1 else np.arange(X.shape[0])
        # ---------------- cross-validation
        cv = {}
        for fi, held in enumerate(folds):
            rows = single if data == 1 else np.setdiff1d(fit_rows, held)
            ybar = (n[rows] / n[rows].sum()) @ Z[rows]
            R = (Z[held] - ybar) @ Bt.T
            eff = {}
            for (h, r, L) in hcfg:
                Hm = pert_H(h, r, L)
                path = BL.PertPath(Z[rows], X[rows] @ Hm, n[rows])
                eff[(h, r, L)] = np.stack([path.effects(X[held] @ Hm, lp) for lp in LAMS])
            Es = {(g, r, o): gene_E(g, r, o, rows) for (g, r, o) in gcfg}
            for c in cells():
                g, h, rep, go, L = c
                e = eff[(h, rep if has_reps(h) else 0, L)] @ Es[(g, rep if has_reps(g) else 0,
                                                                go)].T
                cv.setdefault(c, np.zeros(len(LAMS)))
                cv[c] += ((e - R) ** 2).mean(axis=(1, 2)) / len(folds)
        # ---------------- fit on all fit rows, predict the held-out pairs
        ybar = (n[fit_rows] / n[fit_rows].sum()) @ Z[fit_rows]
        base = ybar @ Bt.T
        paths = {}
        for (h, r, L) in hcfg:
            Hm = pert_H(h, r, L)
            paths[(h, r, L)] = (BL.PertPath(Z[fit_rows], X[fit_rows] @ Hm, n[fit_rows]), Xq @ Hm)
        Es = {(g, r, o): gene_E(g, r, o, fit_rows) for (g, r, o) in gcfg}
        cell_out = {}
        for c in cells():
            g, h, rep, go, L = c
            li = int(np.argmin(cv[c]))
            path, Pq = paths[(h, rep if has_reps(h) else 0, L)]
            Em = Es[(g, rep if has_reps(g) else 0, go)]
            t0 = time.perf_counter()
            pred_all = base + path.effects(Pq, LAMS[li]) @ Em.T  # pairs, singles i, j, control
            sec = time.perf_counter() - t0
            pred = pred_all[:q]
            inter = pred - pred_all[q:2 * q] - pred_all[2 * q:3 * q] + pred_all[3 * q:]
            err = pred - obs
            l2 = np.sqrt((err ** 2).sum(1))
            mse = (err ** 2).mean(1)
            pd_ = np.array([np.corrcoef(pred[k] - ctrl_top, obs[k] - ctrl_top)[0, 1]
                            for k in range(q)])
            noreg = base + path.effects(Pq[:q], LAMS[0]) @ Em.T
            k_eff = {"I": B.shape[0]}.get(g, go[0] if go[0] else int(E_["g_s"].size))
            l_eff = L if L else (nP if h == "I" else int(hs.size) if h != "rand_raw" else nP)
            row = dict(seed=seed, data=data, g=g, h=h, rep=rep, K=go[0], lam_g=go[1], L=L,
                       lam_p=LAMS[li], cv_mse=float(cv[c][li]), l2=float(l2.mean()),
                       mse=float(mse.mean()), rmse=float(np.sqrt(mse).mean()),
                       pearson_delta=float(pd_.mean()),
                       l2_no_lam_p=float(np.sqrt(((noreg - obs) ** 2).sum(1)).mean()),
                       max_abs_interaction=float(np.abs(inter).max()),
                       n_params=int(k_eff * l_eff), seconds_fit=sec)
            grid_rows.append(row)
            cell_out[c] = (row, l2, mse, pd_)
            cv_rows += [dict(seed=seed, data=data, g=g, h=h, rep=rep, K=go[0], lam_g=go[1], L=L,
                             lam_p=lp, cv_mse=float(x)) for lp, x in zip(LAMS, cv[c])]

        def emit(c, kind):
            row, l2, mse, pd_ = cell_out[c]
            for k, pair in enumerate(d["test"]):
                pair_rows.append(dict(seed=seed, data=data, g=row["g"], h=row["h"],
                                      rep=row["rep"], kind=kind, K=row["K"], lam_g=row["lam_g"],
                                      L=row["L"], lam_p=row["lam_p"], pair=pair, l2=float(l2[k]),
                                      mse=float(mse[k]), rmse=float(np.sqrt(mse[k])),
                                      pearson_delta=float(pd_[k])))

        chosen = {}
        for g, h in COMBOS:  # the TFActProfiler combinations come before their controls
            for rep in range(REPS if (has_reps(g) or has_reps(h)) else 1):
                mine = [c for c in cell_out if c[:3] == (g, h, rep)]
                best = min(mine, key=lambda c: cell_out[c][0]["cv_mse"])
                chosen[(g, h, rep)] = best
                emit(best, "selected")
                ref = (CONTROL_OF.get(g, g), CONTROL_OF.get(h, h), 0)
                if ref != (g, h, 0):  # control at the dimensions selected for TFActProfiler
                    kk, ll = chosen[ref][3][0], chosen[ref][4]
                    same = [c for c in mine if c[3][0] == kk and c[4] == ll]
                    emit(min(same, key=lambda c: cell_out[c][0]["cv_mse"]), "matched")

        # ---------------- the original model, without tuning
        Yf = D["Y"][[D["row"][c] for c in np.array(
            ["ctrl"] + [D["single"][g] for g in D["genes"]] + d["train_d"])[fit_rows]]]
        Yf = Yf.astype(np.float64)
        t0 = time.perf_counter()
        xc = Yf.T - Yf.T.mean(axis=0)  # prcomp: genes are the observations, columns centred
        u, s, _ = np.linalg.svd(xc, full_matrices=False)
        Gm = u[:, :10] * s[:10]
        gene_index = {g: k for k, g in enumerate(
            str(x) for x in np.load("data/norman_scfoundation_pb.npz", allow_pickle=True)["genes"])}
        Hm = Gm[[gene_index[g] for g in D["genes"]]]
        b, W = BL.fit(Yf - D["ctrl"], X[fit_rows] @ Hm, Gm, None, 0.1, 0.1, "rowmean", "gram")
        pred_all = b[top] + (Xq @ Hm) @ W.T @ Gm[top].T + ctrl_top
        sec = time.perf_counter() - t0
        pred = pred_all[:q]
        inter = pred - pred_all[q:2 * q] - pred_all[2 * q:3 * q] + pred_all[3 * q:]
        err = pred - obs
        l2, mse = np.sqrt((err ** 2).sum(1)), (err ** 2).mean(1)
        pd_ = np.array([np.corrcoef(pred[k] - ctrl_top, obs[k] - ctrl_top)[0, 1]
                        for k in range(q)])
        row = dict(seed=seed, data=data, g="orig", h="orig", rep=0, K=10, lam_g=0.1, L=10,
                   lam_p=0.1, cv_mse=np.nan, l2=float(l2.mean()), mse=float(mse.mean()),
                   rmse=float(np.sqrt(mse).mean()), pearson_delta=float(pd_.mean()),
                   l2_no_lam_p=np.nan, max_abs_interaction=float(np.abs(inter).max()),
                   n_params=100, seconds_fit=sec)
        grid_rows.append(row)
        cell_out[("orig",)] = (row, l2, mse, pd_)
        emit(("orig",), "selected")
    return cv_rows, grid_rows, pair_rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=("prepare", "run"), required=True)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    F.init()
    t0 = time.time()
    if a.step == "prepare":
        prepare()
    else:
        with Pool(5, initializer=F.init) as pool:
            res = pool.map(job, F.SEEDS, chunksize=1)
        keys = ["seed", "data", "g", "h", "rep", "K", "lam_g", "L"]
        pd.DataFrame([r for x in res for r in x[0]]).sort_values(keys + ["lam_p"]).to_csv(
            "data/bilinear/cv_all.csv.gz", index=False)
        pd.DataFrame([r for x in res for r in x[1]]).sort_values(keys).to_csv(
            f"{OUT}/grid.csv", index=False)
        pd.DataFrame([r for x in res for r in x[2]]).to_csv(f"{OUT}/pairs.csv.gz", index=False)
    print(f"{a.step}: {time.time() - t0:.0f} s")
