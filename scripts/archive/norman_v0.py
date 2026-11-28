"""Stage B: held-out double perturbations in Norman et al. 2019 (see PROTOCOL.md)."""
import argparse
import itertools
import time
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch
from perturbtensor import combos_to_design

from ptexp import methods as M

RANKS = (5, 10, 20, 40)
FRACS = (1.0, 0.5, 0.25)
TEST_FRACTION = 0.25
DATA = None


def load():
    d = np.load("data/norman_pb.npz", allow_pickle=False)
    conds = [str(c) for c in d["conditions"]]
    singles = sorted(c for c in conds if c != "ctrl" and "+" not in c)
    index = {g: i for i, g in enumerate(singles)}
    row = {c: i for i, c in enumerate(conds)}
    pairs = sorted(c for c in conds if "+" in c and all(g in index for g in c.split("+")))
    return dict(Y=d["Y"], n=d["n"], Ya=d["Ya"], Yb=d["Yb"], row=row, singles=singles,
                index=index, pairs=pairs, n_dropped=sum("+" in c for c in conds) - len(pairs))


def combo(label, index):
    return () if label == "ctrl" else tuple(sorted(index[g] for g in label.split("+")))


def split(pairs, seed, frac):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(pairs))
    n_test = int(round(TEST_FRACTION * len(pairs)))
    test = [pairs[i] for i in perm[:n_test]]
    pool = [pairs[i] for i in perm[n_test:]]  # nested subsets: 25% within 50% within 100%
    return pool[: int(round(frac * len(pool)))], test


def run(job):
    torch.set_num_threads(1)
    warnings.simplefilter("ignore")
    seed, frac, kind, l2s = job
    D = DATA
    P = len(D["singles"])
    train_pairs, test_pairs = split(D["pairs"], seed, frac)
    train = ["ctrl"] + D["singles"] + train_pairs
    rows = [D["row"][c] for c in train]
    X = combos_to_design([combo(c, D["index"]) for c in train], P)
    Y, n = D["Y"][rows], D["n"][rows]
    Xte = combos_to_design([combo(c, D["index"]) for c in test_pairs], P)
    te = [D["row"][c] for c in test_pairs]
    obs, ctrl = D["Y"][te], D["Y"][D["row"]["ctrl"]]
    mu, A = M.additive_fit(X, Y, n)
    add = M.additive_predict(mu, A, Xte)
    t0 = time.time()
    info = {}
    if kind == "control":
        pred = np.tile(ctrl, (len(te), 1))
    elif kind == "additive":
        pred = add
    else:
        rs = M.RowSpace(Y)
        grid = M.make_grid(RANKS, l2s)
        model, best, table = M.select_and_fit(kind, X, rs.compress(Y), n, grid, seed)
        pred = rs.expand(model.predict(Xte))
        info = dict(rank=best["rank"], l2=best["l2"], cv_mse=best["cv_mse"],
                    objective=model.objective_, converged=model.converged_,
                    restart_spread=float(np.ptp(model.restart_objectives_)))
        for r in table:
            r.update(seed=seed, frac=frac, method=kind)
    noise = ((D["Ya"][te] - D["Yb"][te]) ** 2).mean(axis=1) / 4
    out = []
    for q, label in enumerate(test_pairs):
        delta_obs, delta_pred = obs[q] - ctrl, pred[q] - ctrl
        top = np.argsort(-np.abs(delta_obs))[:20]
        genes = label.split("+")
        n_tr = [sum(g in p.split("+") for p in train_pairs) for g in genes]
        out.append(dict(
            seed=seed, frac=frac, method=kind, pair=label, n_cells=int(D["n"][te[q]]),
            mse=float(((pred[q] - obs[q]) ** 2).mean()),
            mse_additive=float(((add[q] - obs[q]) ** 2).mean()),
            mse_top20=float(((pred[q, top] - obs[q, top]) ** 2).mean()),
            pearson_delta=float(np.corrcoef(delta_obs, delta_pred)[0, 1])
            if delta_pred.std() > 0 else np.nan,
            noise_floor=float(noise[q]), min_train_pairs_per_gene=min(n_tr),
            n_train_pairs=len(train_pairs), seconds=time.time() - t0, **info))
    return out, (table if kind in M.FACTOR_METHODS else [])


def init():
    global DATA
    DATA = load()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/norman")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--fracs", type=float, nargs="+", default=list(FRACS))
    ap.add_argument("--l2", type=float, nargs="+", default=[1e-5, 1e-4, 1e-3, 1e-2])
    ap.add_argument("--methods", nargs="+",
                    default=["control", "additive", *M.FACTOR_METHODS])
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    init()
    print(f"{len(DATA['singles'])} single perturbations, {len(DATA['pairs'])} usable pairs, "
          f"{DATA['n_dropped']} pairs dropped (a gene without single-perturbation data)")
    jobs = [(s, f, k, tuple(a.l2)) for s, f, k in itertools.product(a.seeds, a.fracs, a.methods)]
    t0 = time.time()
    res, cv = [], []
    with Pool(a.workers, initializer=init) as pool:
        for rows, table in pool.imap_unordered(run, jobs):
            res += rows
            cv += table
    pd.DataFrame(res).sort_values(["seed", "frac", "method", "pair"]).to_csv(
        a.out + "_pairs.csv", index=False)
    pd.DataFrame(cv).to_csv(a.out + "_cv.csv", index=False)
    print(f"{len(jobs)} jobs, {time.time() - t0:.0f} s")
