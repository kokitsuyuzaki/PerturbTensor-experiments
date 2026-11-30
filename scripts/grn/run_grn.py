"""GRN PoC on Norman: PerturbTensor with pairwise interaction factors restricted by external
perturbation features, W = H B (perturbtensor 0.4.0).

Criteria and all settings: docs/grn_PoC_criteria.md (fixed before --step final was run).
Protocol, data, splits, row-space compression, CV folds and CV criterion are those of the
final PoC (scripts/final/run_final.py), whose functions are imported.

Feature bases H (ptexp.featint), d = 2, 5, 10, 20:
    tfact       leading left singular vectors of the TFActProfiler matrix (ptexp.grn)
    shuffle1-3  the same with rows permuted over the perturbation genes
    random1-3   random orthonormal columns
    single_svd  perturbation-side singular vectors of the main effects estimated from the
                control and the single perturbations of the training data

--step cv     5-fold CV over the training doubles for every (feature, d, rank, L2, estimation)
--step final  refit at the CV choice of every (feature, d), predict the held-out doubles;
              the model of a feature kind is the (d, rank, L2, estimation) with the lowest
              CV error
--step time   wall time of a few CV jobs (no output file)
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
import run_final as RF  # noqa: E402

from ptexp import featint as FI  # noqa: E402
from ptexp import grn  # noqa: E402
from ptexp import methods as M  # noqa: E402

RANKS, L2S, N_FOLDS, SEEDS = RF.RANKS, RF.L2S, RF.N_FOLDS, RF.SEEDS
DS = (2, 5, 10, 20)
FAMILIES = {"shared": ("pt_joint",), "two_stage": ("pt_two_stage", "pt_two_stage_refine")}
OUT, PRED = "results/grn", "data/grn/pred"
EXT = None  # external feature matrices, identical in every process


def init():
    global EXT
    RF.init()
    F, _ = grn.perturbation_features(grn.load_edges(), RF.DATA["genes"])
    EXT = FI.external_features(F)


def features(kind, d, X, Z, n):
    """(P, d) feature matrix of one kind; single_svd is rebuilt from the given training rows."""
    full = FI.single_svd_features(X, Z, n) if kind == "single_svd" else EXT[kind]
    return full[:, :d]


def cv_job(job):
    torch.set_num_threads(1)
    warnings.simplefilter("ignore")
    seed, kind, d, family, params = job
    D = RF.seed_data(seed)
    X, Z, n = D["X"], D["Z"], D["n"]
    t0 = time.time()
    errs = {}
    for held in M.cv_folds(X, N_FOLDS, seed):
        keep = np.setdiff1d(np.arange(X.shape[0]), held)
        try:
            F = features(kind, d, X[keep], Z[keep], n[keep])
            for name, m in FI.fit(family, X[keep], Z[keep], n[keep], *params, seed, F).items():
                errs.setdefault(name, []).append(
                    RF.cv_error(m.predict(X[held]), Z[held], D["Bt"]))
        except FloatingPointError:
            for name in FAMILIES[family]:
                errs.setdefault(name, []).append(np.inf)
    return [dict(seed=seed, kind=kind, d=d, family=family, method=name,
                 params=repr(tuple(params)), cv_mse=float(np.mean(e)),
                 seconds=time.time() - t0) for name, e in errs.items()]


def final_job(job):
    """Refit one (feature kind, d) at its CV choice (next best if the fit diverges)."""
    torch.set_num_threads(1)
    warnings.simplefilter("ignore")
    seed, kind, d, candidates = job
    D = RF.seed_data(seed)
    X, Z, n = D["X"], D["Z"], D["n"]
    F = features(kind, d, X, Z, n)
    for family, method, params, cv_mse in candidates:
        t0 = time.time()
        try:
            m = FI.fit(family, X, Z, n, *params, seed, F)[method]
            zq = m.predict(D["Xq"])
            break
        except FloatingPointError:
            continue
    else:
        raise FloatingPointError(f"{kind} d={d}: all grid points diverged")
    seconds = time.time() - t0
    q = len(D["pairs"])
    pair, si, sj, c0 = zq[:q], zq[q:2 * q], zq[2 * q:3 * q], zq[3 * q:]
    delta = pair - si - sj + c0  # the model's own non-additive part
    Bt = D["Bt"]
    os.makedirs(PRED, exist_ok=True)
    np.savez_compressed(
        f"{PRED}/seed{seed}_{kind}_d{d}.npz", pairs=np.array(D["test"]),
        pred=(pair @ Bt.T).astype(np.float32), delta=(delta @ Bt.T).astype(np.float32),
        sse_all_genes=((pair @ D["B"].T - RF.DATA["Y"][[RF.DATA["row"][c] for c in D["test"]]])
                       ** 2).sum(axis=1))
    info = m.get_feature_factors()
    n_total, n_pert2 = FI.n_parameters(m)
    return dict(seed=seed, kind=kind, d=d, family=family, method=method,
                params=repr(tuple(params)), cv_mse=cv_mse, seconds_final=seconds,
                objective=float(m.objective_), converged=bool(m.converged_),
                n_parameters=n_total, n_parameters_pair_factors=n_pert2,
                basis_rank=int(info["basis"].shape[1]),
                n_zero_feature_genes=int(info["zero_rows"].sum()),
                coef_norm=float(np.linalg.norm(info["coefficients"])))


def all_jobs():
    grid = list(itertools.product(RANKS, L2S))
    jobs = [(s, k, d, f, p) for k in FI.KINDS for d in DS for f in FAMILIES for p in grid
            for s in SEEDS]
    jobs.sort(key=lambda j: -j[4][0] * (3 if j[3] == "two_stage" else 1))  # slow jobs first
    return jobs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=("time", "cv", "final"), required=True)
    ap.add_argument("--workers", type=int, default=30)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    if a.step == "time":
        jobs = [(1, "tfact", d, f, (r, 0.01)) for f in FAMILIES for r in (2, 20, 80)
                for d in (2, 20)]
        with Pool(min(a.workers, len(jobs)), initializer=init) as pool:
            rows = [r for out in pool.map(cv_job, jobs) for r in out]
        print(pd.DataFrame(rows).round(5).to_string(index=False))
    elif a.step == "cv":
        jobs = all_jobs()
        rows = []
        with Pool(a.workers, initializer=init) as pool:
            for k, r in enumerate(pool.imap_unordered(cv_job, jobs)):
                rows += r
                if k % 200 == 0:
                    pd.DataFrame(rows).to_csv(f"{OUT}/cv.csv.partial", index=False)
                    print(f"{k + 1}/{len(jobs)} cv jobs, {time.time() - t0:.0f} s", flush=True)
        cv = pd.DataFrame(rows).sort_values(["seed", "kind", "d", "method", "params"])
        cv.to_csv(f"{OUT}/cv.csv", index=False)
        os.remove(f"{OUT}/cv.csv.partial")
        print(f"{len(jobs)} cv jobs, {time.time() - t0:.0f} s -> {OUT}/cv.csv")
    else:
        cv = pd.read_csv(f"{OUT}/cv.csv")
        jobs = []
        for (seed, kind, d), g in cv.groupby(["seed", "kind", "d"]):
            g = g[np.isfinite(g.cv_mse)].sort_values("cv_mse")
            jobs.append((seed, kind, d, [(f, m, eval(p), c) for f, m, p, c in
                                         zip(g.family, g.method, g.params, g.cv_mse)]))
        with Pool(a.workers, initializer=init) as pool:
            fits = pd.DataFrame(pool.map(final_job, jobs))
        # the model of a feature kind: the d with the lowest CV error
        fits["selected"] = False
        for _, g in fits.groupby(["seed", "kind"]):
            fits.loc[g.cv_mse.idxmin(), "selected"] = True
        fits.sort_values(["kind", "seed", "d"]).to_csv(f"{OUT}/fits.csv", index=False)
        print(fits.sort_values(["kind", "seed", "d"]).to_string(index=False))
        print(f"{len(jobs)} final fits, {time.time() - t0:.0f} s -> {OUT}/fits.csv")
