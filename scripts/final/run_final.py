"""Final PoC on Norman et al. 2019 in the protocol of Ahlmann-Eltze et al. (2025).

Criteria: docs/final_go_no_go.md (fixed before this script was run).

Training: control, all single perturbations and the double perturbations that are not held
out.  Evaluation: the published 62 held-out doubles per seed (seeds 1-5) on the 1,000 genes
with the highest control expression, from condition means.  Models are fitted on all 19,264
genes (exactly compressed to the row space of the training means, ptexp.methods.RowSpace).

Step 1 (cv)   : 5-fold cross-validation over the training doubles for every grid point.
Step 2 (final): refit at the selected grid point, predict the held-out doubles.
The held-out doubles are not touched in step 1.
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
import scipy.sparse as sp  # noqa: E402
import torch  # noqa: E402
from perturbtensor import combos_to_design  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "real_data"))
import run_norman_setting_a as N  # noqa: E402

from ptexp import methods as M  # noqa: E402
from ptexp import two_stage as T  # noqa: E402

RANKS = (2, 5, 10, 20, 40, 80)
L2S = (1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1)
N_FOLDS = 5
SEEDS = (1, 2, 3, 4, 5)
# family -> variants it produces
FAMILIES = {
    "lowrank_additive": ("lowrank_additive",),
    "independent": ("independent",),
    "fm": ("fm",),
    "shared": ("pt_joint",),
    "two_stage": ("pt_two_stage", "pt_two_stage_refine"),
}
PT_VARIANTS = ("pt_joint", "pt_two_stage", "pt_two_stage_refine")
LINEAR = {  # closed-form baselines that are additive for unseen pairs
    "quadratic_ridge": (M.quadratic_ridge, [(a,) for a in (1e-3, 1e-2, 1e-1, 1.0, 10.0)]),
    "factorize_recover": (M.factorize_recover,
                          list(itertools.product((10, 20, 40, 80), (1e-3, 1e-2, 1e-1)))),
}
OUT = "results/final"
PRED = "data/final/pred"
DATA = None
_CACHE = {}


def seed_data(seed):
    """Training and test arrays of one split."""
    if seed in _CACHE:
        return _CACHE[seed]
    D = DATA
    P = len(D["genes"])
    test = [N.label_of(p, D["row"]) for p in D["heldout"][str(seed)]]
    train_d = [c for c in D["doubles"] if c not in set(test)]
    train = ["ctrl"] + [D["single"][g] for g in D["genes"]] + train_d
    rows = [D["row"][c] for c in train]
    X = sp.csr_matrix(combos_to_design([N.combo(c, D["index"]) for c in train], P))
    Y, n = D["Y"][rows], D["n"][rows].astype(float)
    rs = M.RowSpace(Y)
    pairs = [N.combo(c, D["index"]) for c in test]
    # designs to predict: the test pairs, their two singles and the control
    Xq = sp.vstack([combos_to_design(pairs, P),
                    combos_to_design([(a,) for a, _ in pairs], P),
                    combos_to_design([(b,) for _, b in pairs], P),
                    sp.csr_matrix((1, P))]).tocsr()
    out = dict(X=X, Z=rs.compress(Y), n=n, B=rs.B, Bt=rs.B[D["top"]], test=test, pairs=pairs,
               Xq=Xq, train_d=train_d, P=P)
    _CACHE[seed] = out
    return out


def fit(family, X, Z, n, rank, l2, seed):
    if family == "two_stage":
        f = T.fit_family("two_stage", X, Z, n, rank, l2, seed)
        return {"pt_two_stage": f["two_stage"], "pt_two_stage_refine": f["two_stage_refine"]}
    return {FAMILIES[family][0]: M.fit_factor_model(family, X, Z, n, rank, l2, seed)}


def cv_error(pred, Z, Bt):
    """Mean over held-out pairs of the MSE on the 1,000 evaluation genes."""
    return float((((pred - Z) @ Bt.T) ** 2).mean())


def cv_job(job):
    torch.set_num_threads(1)
    warnings.simplefilter("ignore")
    seed, family, params = job
    d = seed_data(seed)
    X, Z, n = d["X"], d["Z"], d["n"]
    t0 = time.time()
    errs = {}
    for held in M.cv_folds(X, N_FOLDS, seed):
        keep = np.setdiff1d(np.arange(X.shape[0]), held)
        if family in LINEAR:
            pred = LINEAR[family][0](X[keep], Z[keep], n[keep], X[held], *params)
            errs.setdefault(family, []).append(cv_error(pred, Z[held], d["Bt"]))
            continue
        try:
            for name, m in fit(family, X[keep], Z[keep], n[keep], *params, seed).items():
                errs.setdefault(name, []).append(cv_error(m.predict(X[held]), Z[held], d["Bt"]))
        except FloatingPointError:
            for name in FAMILIES[family]:
                errs.setdefault(name, []).append(np.inf)
    return [dict(seed=seed, family=family, method=name, params=repr(tuple(params)),
                 cv_mse=float(np.mean(e)), cv_folds=repr([round(x, 6) for x in e]),
                 seconds=time.time() - t0) for name, e in errs.items()]


def final_job(job):
    """Refit `method` at its best grid point (next best if the fit diverges) and predict."""
    torch.set_num_threads(1)
    warnings.simplefilter("ignore")
    seed, family, method, candidates = job
    d = seed_data(seed)
    X, Z, n = d["X"], d["Z"], d["n"]
    t0 = time.time()
    info = {}
    for params, cv_mse in candidates:
        try:
            if family in LINEAR:
                zq = LINEAR[family][0](X, Z, n, d["Xq"], *params)
            else:
                m = fit(family, X, Z, n, *params, seed)[method]
                zq = m.predict(d["Xq"])
                info = dict(objective=float(m.objective_), converged=bool(m.converged_),
                            n_restarts=len(m.restart_objectives_),
                            restart_spread=float(np.ptp(m.restart_objectives_)))
                if method in PT_VARIANTS:
                    os.makedirs("data/final/models", exist_ok=True)
                    m.save(f"data/final/models/seed{seed}_{method}.pt")
            break
        except FloatingPointError:
            continue
    else:
        raise FloatingPointError(f"{method}: all grid points diverged")
    q = len(d["pairs"])
    pair, si, sj, c0 = zq[:q], zq[q:2 * q], zq[2 * q:3 * q], zq[3 * q:]
    delta = pair - si - sj + c0  # the model's own non-additive part
    os.makedirs(PRED, exist_ok=True)
    np.savez_compressed(
        f"{PRED}/seed{seed}_{method}.npz", pairs=np.array(d["test"]),
        pred=(pair @ d["Bt"].T).astype(np.float32), delta=(delta @ d["Bt"].T).astype(np.float32),
        single_i=(si @ d["Bt"].T).astype(np.float32), single_j=(sj @ d["Bt"].T).astype(np.float32),
        control=(c0 @ d["Bt"].T).astype(np.float32),
        sse_all_genes=((pair @ d["B"].T - DATA["Y"][[DATA["row"][c] for c in d["test"]]]) ** 2
                       ).sum(axis=1))
    return dict(seed=seed, method=method, family=family, params=repr(tuple(params)),
                cv_mse=cv_mse, seconds_final=time.time() - t0, **info)


def init():
    global DATA
    DATA = N.load()


def grid_of(family):
    return LINEAR[family][1] if family in LINEAR else list(itertools.product(RANKS, L2S))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=("cv", "final"), required=True)
    ap.add_argument("--workers", type=int, default=28)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    init()
    t0 = time.time()
    if a.step == "cv":
        jobs = [(s, f, p) for f in list(FAMILIES) + list(LINEAR) for p in grid_of(f)
                for s in SEEDS]
        # slow jobs first: two-stage and large ranks
        jobs.sort(key=lambda j: -(j[2][0] if j[1] in FAMILIES else 0) * (3 if j[1] == "two_stage"
                                                                         else 1))
        rows = []
        with Pool(a.workers, initializer=init) as pool:
            for k, r in enumerate(pool.imap_unordered(cv_job, jobs)):
                rows += r
                if k % 20 == 0:
                    pd.DataFrame(rows).to_csv(f"{OUT}/cv.csv.partial", index=False)
                    print(f"{k + 1}/{len(jobs)} cv jobs, {time.time() - t0:.0f} s", flush=True)
        cv = pd.DataFrame(rows).sort_values(["seed", "method", "params"])
        cv.to_csv(f"{OUT}/cv.csv", index=False)
        os.remove(f"{OUT}/cv.csv.partial")
        print(f"{len(jobs)} cv jobs, {time.time() - t0:.0f} s -> {OUT}/cv.csv")
    else:
        cv = pd.read_csv(f"{OUT}/cv.csv")
        jobs, chosen = [], []
        for (seed, method), g in cv.groupby(["seed", "method"]):
            g = g.sort_values("cv_mse")
            cand = [(eval(p), c) for p, c in zip(g.params, g.cv_mse) if np.isfinite(c)]
            jobs.append((seed, g.family.iloc[0], method, cand))
        with Pool(a.workers, initializer=init) as pool:
            fits = pd.DataFrame(pool.map(final_job, jobs))
        # the final PerturbTensor: estimation method, rank and L2 with the lowest CV error
        for seed, g in fits[fits.method.isin(PT_VARIANTS)].groupby("seed"):
            best = g.sort_values("cv_mse").iloc[0]
            chosen.append(dict(best, method="pt_cv", variant=best.method))
            src = np.load(f"{PRED}/seed{seed}_{best.method}.npz")
            np.savez_compressed(f"{PRED}/seed{seed}_pt_cv.npz", **{k: src[k] for k in src.files})
        fits = pd.concat([fits, pd.DataFrame(chosen)], ignore_index=True)
        fits.sort_values(["seed", "method"]).to_csv(f"{OUT}/fits.csv", index=False)
        print(fits.sort_values(["method", "seed"]).to_string(index=False))
        print(f"{len(jobs)} final fits, {time.time() - t0:.0f} s -> {OUT}/fits.csv")
