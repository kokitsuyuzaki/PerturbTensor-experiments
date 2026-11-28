"""Gate 3, setting A: the double-perturbation protocol of Ahlmann-Eltze et al. (2025).

Training: control, all single perturbations and the double perturbations that are not held
out (optionally a nested subset of them: --fracs).  Evaluation: the published 62 held-out
doubles per seed, on the 1,000 genes with the highest control expression, from condition means.
Models are fitted on all 19,264 genes (exactly compressed to the row space of the training
means, see ptexp.methods.RowSpace).
"""
import os

for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import argparse  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from perturbtensor import combos_to_design  # noqa: E402

from ptexp import methods as M  # noqa: E402

RANKS = (10, 20, 40, 80)
L2S = (1e-5, 1e-4, 1e-3, 1e-2)
METHODS = ("no_change", "additive", "quadratic_ridge", "factorize_recover",
           "lowrank_additive", "fm", "independent", "shared")
DATA = None


def load():
    d = np.load("data/norman_scfoundation_pb.npz")
    conds = [str(c) for c in d["conditions"]]
    row = {c: i for i, c in enumerate(conds)}
    single = {}
    for c in conds:
        g = [x for x in c.split("+") if x != "ctrl"]
        if len(g) == 1:
            single[g[0]] = c
    genes = sorted(single)
    index = {g: i for i, g in enumerate(genes)}
    doubles = [c for c in conds if c != "ctrl" and "ctrl" not in c]
    usable = sorted(c for c in doubles if all(g in index for g in c.split("+")))
    heldout = json.load(open("configs/norman_ahlmann_eltze_splits.json"))["heldout"]
    ctrl = d["Y"][row["ctrl"]]
    return dict(Y=d["Y"], n=d["n"], Ya=d["Ya"], Yb=d["Yb"], row=row, single=single,
                genes=genes, index=index, doubles=usable, n_dropped=len(doubles) - len(usable),
                heldout=heldout, ctrl=ctrl, top=np.argsort(-ctrl)[:1000])


def label_of(pert, row):
    a, b = pert.split("+")
    return pert if pert in row else b + "+" + a


def combo(label, index):
    return tuple(sorted(index[g] for g in label.split("+") if g != "ctrl"))


def run(job):
    torch.set_num_threads(1)
    warnings.simplefilter("ignore")
    seed, frac, method = job
    D = DATA
    P = len(D["genes"])
    test = [label_of(p, D["row"]) for p in D["heldout"][str(seed)]]
    pool = [c for c in D["doubles"] if c not in set(test)]
    perm = np.random.default_rng(1000 + seed).permutation(len(pool))
    train_d = [pool[i] for i in perm[: int(round(frac * len(pool)))]]  # nested subsets
    train = ["ctrl"] + [D["single"][g] for g in D["genes"]] + train_d
    rows = [D["row"][c] for c in train]
    X = combos_to_design([combo(c, D["index"]) for c in train], P)
    Y, n = D["Y"][rows], D["n"][rows]
    Xte = combos_to_design([combo(c, D["index"]) for c in test], P)
    te = [D["row"][c] for c in test]
    obs, ctrl, top = D["Y"][te], D["ctrl"], D["top"]
    # additive expectation from the observed singles (the published baseline)
    add = np.stack([D["Y"][D["row"][D["single"][a]]] + D["Y"][D["row"][D["single"][b]]] - ctrl
                    for a, b in (c.split("+") for c in test)])
    t0 = time.time()
    info = {}
    if method == "no_change":
        pred = np.tile(ctrl, (len(te), 1))
    elif method == "additive":
        pred = add
    else:
        rs = M.RowSpace(Y)
        Z = rs.compress(Y)
        if method in M.FACTOR_METHODS:
            model, best, _ = M.select_and_fit(method, X, Z, n, M.make_grid(RANKS, L2S), seed,
                                              n_folds=2)
            pred = rs.expand(model.predict(Xte))
            info = dict(params=str((best["rank"], best["l2"])), cv_mse=best["cv_mse"],
                        objective=model.objective_, converged=model.converged_,
                        restart_spread=float(np.ptp(model.restart_objectives_)))
        else:
            zp, info = M.select_baseline(method, X, Z, n, Xte, seed)
            pred = rs.expand(zp)
    seconds = time.time() - t0
    noise = ((D["Ya"][te] - D["Yb"][te])[:, top] ** 2).mean(axis=1) / 4
    out = []
    for q, label in enumerate(test):
        p, o, a = pred[q, top], obs[q, top], add[q, top]
        c = ctrl[top]
        gi_o, gi_p = o - a, p - a
        genes = label.split("+")
        out.append(dict(
            seed=seed, frac=frac, method=method, pair=label, n_cells=int(D["n"][te[q]]),
            l2=float(np.sqrt(((p - o) ** 2).sum())), mse=float(((p - o) ** 2).mean()),
            mse_additive=float(((a - o) ** 2).mean()),
            pearson_delta=float(np.corrcoef(p - c, o - c)[0, 1]) if (p - c).std() > 0 else np.nan,
            gi_pearson=float(np.corrcoef(gi_p, gi_o)[0, 1]) if gi_p.std() > 0 else np.nan,
            mse_all_genes=float(((pred[q] - obs[q]) ** 2).mean()),
            mse_additive_all_genes=float(((add[q] - obs[q]) ** 2).mean()),
            noise_floor=float(noise[q]),
            min_train_doubles_per_gene=min(sum(g in t.split("+") for t in train_d) for g in genes),
            n_train_doubles=len(train_d), seconds=seconds, **info))
    return out


def init():
    global DATA
    DATA = load()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/real_data/norman_setting_a_pairs.csv")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--fracs", type=float, nargs="+", default=[1.0, 0.5, 0.25])
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--workers", type=int, default=30)
    a = ap.parse_args()
    init()
    print(f"{len(DATA['genes'])} single perturbations, {len(DATA['doubles'])} usable doubles, "
          f"{DATA['n_dropped']} doubles dropped (a gene without single-perturbation data)")
    jobs = list(itertools.product(a.seeds, a.fracs, a.methods))
    jobs.sort(key=lambda j: j[2] not in ("shared", "independent", "fm"))  # slow jobs first
    t0 = time.time()
    res = []
    with Pool(a.workers, initializer=init) as pool:
        for rows in pool.imap_unordered(run, jobs):
            res += rows
            pd.DataFrame(res).to_csv(a.out + ".partial", index=False)  # keep partial results
    pd.DataFrame(res).sort_values(["seed", "frac", "method", "pair"]).to_csv(a.out, index=False)
    print(f"{len(jobs)} jobs, {time.time() - t0:.0f} s -> {a.out}")
