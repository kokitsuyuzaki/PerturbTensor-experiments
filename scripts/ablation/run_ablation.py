"""Where does the gain of the low-rank additive model on Norman come from?

Ten additive models (no interaction term), same data, splits, genes, cell-count weights and
metrics as scripts/final/run_final.py.  Settings fixed before the held-out pairs were
evaluated: docs/additive_ablation_report.md, section 2.

    A  OLS                    B  ridge (lam ||A||_F^2)
    C  reduced rank regression            D  reduced rank ridge
    E  the existing low-rank additive model (A = U V^T, l2/2 (||U||^2 + ||V||^2))
    x1 fitted on control + singles        x2 fitted on control + singles + training doubles

A-D are closed form (ptexp.additive); E is the PerturbTensor fit used before.

Model selection (never the held-out pairs): the 5 folds over the training doubles of
run_final.py; criterion = mean over folds of the MSE on the 1,000 evaluation genes.
x2: the model is refitted without the fold.  x1: the coefficients never see a double, the
same folds are only used to score the grid points.

Step cv: grid search.  Step final: fit at the chosen grid point, predict the held-out pairs.
"""
import os

for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import argparse  # noqa: E402
import itertools  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "final"))
import run_final as F  # noqa: E402

from ptexp import additive as A  # noqa: E402
from ptexp import methods as M  # noqa: E402

P = 101
RANKS = (2, 5, 10, 20, 40, 80, P)  # P = no rank constraint
RANKS_PREV = (2, 5, 10, 20, 40, 80)
LAMS = tuple(float(f"{10 ** e:.3g}") for e in np.arange(-7, 1.01, 0.5))  # 1e-7 ... 10
L2S = (1e-4, 3e-4) + F.L2S  # factor penalty of E; F.L2S is the previous grid
SEEDS = F.SEEDS
OUT, PRED = "results/ablation", "data/ablation/pred"
# condition -> (model, uses doubles for the coefficients)
CONDITIONS = {"A1": ("ols", False), "A2": ("ols", True), "B1": ("ridge", False),
              "B2": ("ridge", True), "C1": ("rrr", False), "C2": ("rrr", True),
              "D1": ("rrridge", False), "D2": ("rrridge", True),
              "E1": ("lowrank", False), "E2": ("lowrank", True)}
GRIDS = {"ols": [(P, 0.0)], "ridge": [(P, lam) for lam in LAMS],
         "rrr": [(r, 0.0) for r in RANKS], "rrridge": list(itertools.product(RANKS, LAMS)),
         "lowrank": list(itertools.product(RANKS, L2S))}


def setup(seed):
    """Training data of one split.  d['Z'] are the training means in an orthonormal basis of
    their row space (lossless for every model here), d['Bt'] maps back to the 1,000 genes."""
    d = F.seed_data(seed)
    single = np.flatnonzero(M.n_perts(d["X"]) <= 1)
    folds = M.cv_folds(d["X"], F.N_FOLDS, seed)
    return d, single, folds


def closed_cv(seed):
    """CV error of every grid point of the closed-form models A-D."""
    d, single, folds = setup(seed)
    X, Z, n = d["X"], d["Z"], d["n"]
    errs, secs = {}, {}
    for doubles in (False, True):
        for lam in (0.0,) + LAMS:
            t0 = time.time()
            if doubles:
                paths = [A.Path(X[k], Z[k], n[k], lam)
                         for k in (np.setdiff1d(np.arange(X.shape[0]), h) for h in folds)]
            else:
                paths = [A.Path(X[single], Z[single], n[single], lam)] * len(folds)
            for rank in RANKS:
                e = [F.cv_error(A.predict(*p.solution(rank), X[h]), Z[h], d["Bt"])
                     for p, h in zip(paths, folds)]
                errs[(doubles, rank, lam)] = e
            secs[(doubles, lam)] = time.time() - t0
    rows = []
    for cond, (model, doubles) in CONDITIONS.items():
        if model == "lowrank":
            continue
        for rank, lam in GRIDS[model]:
            e = errs[(doubles, rank, lam)]
            rows.append(dict(seed=seed, condition=cond, model=model, rank=rank, reg=lam,
                             cv_mse=float(np.mean(e)), cv_folds=repr([round(x, 6) for x in e]),
                             seconds=secs[(doubles, lam)] / len(RANKS)))
    return rows


def lowrank_cv(job):
    torch.set_num_threads(1)
    warnings.simplefilter("ignore")
    seed, cond, rank, l2 = job
    d, single, folds = setup(seed)
    X, Z, n = d["X"], d["Z"], d["n"]
    t0 = time.time()
    e = []
    if CONDITIONS[cond][1]:
        for h in folds:
            k = np.setdiff1d(np.arange(X.shape[0]), h)
            m = M.fit_factor_model("lowrank_additive", X[k], Z[k], n[k], rank, l2, seed)
            e.append(F.cv_error(m.predict(X[h]), Z[h], d["Bt"]))
    else:
        m = M.fit_factor_model("lowrank_additive", X[single], Z[single], n[single], rank, l2, seed)
        e = [F.cv_error(m.predict(X[h]), Z[h], d["Bt"]) for h in folds]
    return dict(seed=seed, condition=cond, model="lowrank", rank=rank, reg=l2,
                cv_mse=float(np.mean(e)), cv_folds=repr([round(x, 6) for x in e]),
                seconds=time.time() - t0)


def final_job(job):
    torch.set_num_threads(1)
    warnings.simplefilter("ignore")
    seed, cond, rank, reg, cv_mse = job
    model, doubles = CONDITIONS[cond[:2]]
    d, single, _ = setup(seed)
    rows = np.arange(d["X"].shape[0]) if doubles else single
    X, Z, n = d["X"][rows], d["Z"][rows], d["n"][rows]
    q = len(d["pairs"])
    Xq = d["Xq"][:q]
    eye = np.vstack([np.zeros((1, P)), np.eye(P)])
    t0 = time.time()
    info = {}
    if model == "lowrank":
        m = M.fit_factor_model("lowrank_additive", X, Z, n, rank, reg, seed)
        zq, ze = m.predict(Xq), m.predict(eye)
        coef = ze[1:] - ze[0]
        info = dict(converged=bool(m.converged_), n_restarts=len(m.restart_objectives_),
                    restart_spread=float(np.ptp(m.restart_objectives_)))
    else:
        mu, coef = A.fit(X, Z, n, reg, rank)
        zq = A.predict(mu, coef, Xq)
    seconds = time.time() - t0
    obs = F.DATA["Y"][[F.DATA["row"][c] for c in d["test"]]]
    os.makedirs(PRED, exist_ok=True)
    np.savez_compressed(
        f"{PRED}/seed{seed}_{cond}.npz", pairs=np.array(d["test"]), pred=zq @ d["Bt"].T,
        sse_all_genes=((zq @ d["B"].T - obs) ** 2).sum(axis=1),
        sv=np.linalg.svd(coef, compute_uv=False),  # all genes (the basis is orthonormal)
        sv_top=np.linalg.svd(coef @ d["Bt"].T, compute_uv=False))
    return dict(seed=seed, condition=cond, model=model, doubles=doubles, rank=rank, reg=reg,
                cv_mse=cv_mse, seconds_fit=seconds, n_train=len(rows), **info)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=("cv", "final"), required=True)
    ap.add_argument("--workers", type=int, default=28)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    F.init()
    t0 = time.time()
    if a.step == "cv":
        jobs = [(s, c, r, l2) for c in ("E1", "E2") for r, l2 in GRIDS["lowrank"] for s in SEEDS]
        jobs.sort(key=lambda j: -j[2] * (5 if j[1] == "E2" else 1))
        with Pool(a.workers, initializer=F.init) as pool:
            rows = [r for part in pool.map(closed_cv, SEEDS, chunksize=1) for r in part]
            print(f"closed-form grid: {time.time() - t0:.0f} s", flush=True)
            rows += pool.map(lowrank_cv, jobs, chunksize=1)
        cv = pd.DataFrame(rows).sort_values(["condition", "seed", "rank", "reg"])
        cv.to_csv(f"{OUT}/cv.csv", index=False)
        # scale of the ridge penalty: weighted column sums of squares of the design
        scale = []
        for s in SEEDS:
            d, single, _ = setup(s)
            for name, r in (("x1", single), ("x2", np.arange(d["X"].shape[0]))):
                w = d["n"][r] / d["n"][r].sum()
                c = np.asarray(d["X"][r].T @ w).ravel()
                scale.append(dict(seed=s, data=name, min=c.min(), median=np.median(c), max=c.max()))
        pd.DataFrame(scale).to_csv(f"{OUT}/design_scale.csv", index=False)
        print(pd.DataFrame(scale).groupby("data")[["min", "median", "max"]].mean().to_string())
        best = cv.loc[cv.groupby(["condition", "seed"]).cv_mse.idxmin()]
        print(best[["condition", "seed", "rank", "reg", "cv_mse"]].to_string(index=False))
        print(f"cv: {time.time() - t0:.0f} s -> {OUT}/cv.csv")
    else:
        cv = pd.read_csv(f"{OUT}/cv.csv")
        jobs = []
        for (cond, seed), g in cv.groupby(["condition", "seed"]):
            b = g.loc[g.cv_mse.idxmin()]
            jobs.append((seed, cond, int(b["rank"]), float(b.reg), float(b.cv_mse)))
            if cond == "E2":  # the grid of the final PoC, to reproduce its result
                g = g[g["rank"].isin(RANKS_PREV) & g.reg.isin(F.L2S)]
                b = g.loc[g.cv_mse.idxmin()]
                jobs.append((seed, "E2_prev", int(b["rank"]), float(b.reg), float(b.cv_mse)))
        with Pool(a.workers, initializer=F.init) as pool:
            fits = pd.DataFrame(pool.map(final_job, jobs, chunksize=1))
        fits.sort_values(["condition", "seed"]).to_csv(f"{OUT}/fits.csv", index=False)
        print(fits.sort_values(["condition", "seed"]).to_string(index=False))
        print(f"final: {time.time() - t0:.0f} s -> {OUT}/fits.csv")
