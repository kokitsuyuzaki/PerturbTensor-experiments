"""Gate 2 re-evaluation with two-stage estimation (docs/go_no_go.md, addendum).

Same data, seeds, folds and grid as scripts/synthetic/run_synthetic.py.  The results of the
other methods are reused from results/synthetic/heldout_pairs.csv."""
import os

for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import argparse  # noqa: E402
import itertools  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from perturbtensor import combos_to_design  # noqa: E402
from perturbtensor._init import estimate_additive_effects  # noqa: E402
from perturbtensor._two_stage import two_stage_estimate  # noqa: E402
from perturbtensor.simulate import all_combos  # noqa: E402

from ptexp import methods as M  # noqa: E402
from ptexp import synthetic as S  # noqa: E402
from ptexp import two_stage as T  # noqa: E402

G, P, R = 500, 20, 5
FRACS = (0.05, 0.10, 0.20, 0.40, 0.80)
NOISES = (0.3, 1.0)
GRID = M.make_grid((5, 10), (1e-3, 1e-2, 1e-1))
ORACLE_GRID = M.make_grid((5,), (1e-3, 1e-2, 1e-1))


def rel(est, ref):
    return float(((est - ref) ** 2).sum() / max((ref ** 2).sum(), 1e-300))


def run(job):
    torch.set_num_threads(1)
    warnings.simplefilter("ignore")
    scenario, frac, noise, seed, full = job
    d = S.make_dataset(G, P, R, scenario, frac, noise, seed)
    X, Y, n, f = d["X"], d["Y"], d["n"], d["factors"]
    test, train = d["test_pairs"], d["train_pairs"]
    Xte = combos_to_design(test, P)
    t2 = S.interaction(f, test)
    truth = S.condition_means(f, test)
    allp = all_combos(P, 2)
    t2_all = S.interaction(f, allp)
    A_true = f["U"] @ f["V"].T
    base = dict(scenario=scenario, frac=frac, noise=noise, seed=seed,
                n_train_pairs=len(train), n_test_pairs=len(test), t2_ms=float((t2 ** 2).mean()))
    rs = M.RowSpace(Y)
    Z = rs.compress(Y)

    # data-set level diagnostics
    diag = dict(base, **T.graph_stats(train, P))
    mu_ls, A_ls = estimate_additive_effects(X, Y, n)
    us, s, vt = np.linalg.svd(A_ls, full_matrices=False)
    diag["main_rel_ls"] = rel(A_ls, A_true)
    diag["main_rel_rank5"] = rel((us[:, :R] * s[:R]) @ vt[:R], A_true)
    ang = T.principal_angles(f["U"], us[:, :R])
    diag["angle_max_deg"], diag["angle_mean_deg"] = float(ang.max()), float(ang.mean())
    if "T2_dense" not in f and scenario != "none":
        diag["deficiency_U_known"] = T.jacobian_deficiency(f["W"], train, R, free_basis=False)
        diag["deficiency_subspace"] = T.jacobian_deficiency(f["W"], train, R, free_basis=True)

    rows = []

    def record(name, model, best, seconds):
        pred = rs.expand(model.predict(Xte))
        inter = rs.expand(model.interaction_effect(test))
        obj = np.asarray(model.restart_objectives_, dtype=float)
        ok = np.isfinite(obj)
        rows.append(dict(
            base, method=name, pred_mse=float(((pred - truth) ** 2).mean()),
            inter_mse=float(((inter - t2) ** 2).mean()),
            inter_rel_all=rel(rs.expand(model.interaction_effect(allp)), t2_all),
            main_rel=rel(rs.expand(model.main_effects().T).T, A_true),
            rank=best["rank"], l2=best["l2"], cv_mse=best["cv_mse"],
            variant=best.get("variant", ""), objective=float(model.objective_),
            stage2_objective=float(model.stage2_objective_),
            starts_at_best=float((obj[ok] <= obj[ok].min() * (1 + 1e-4)).mean()),
            starts_spread=float(np.median(obj[ok]) / obj[ok].min() - 1), seconds=seconds))

    families = [("two_stage", GRID, None)]
    if full:
        Uc = rs.compress(f["U"].T).T  # true gene factors in the compressed coordinates
        families += [("fixed_nomain", GRID, None), ("subspace_nomain", GRID, None),
                     ("oracle_U_fixed", ORACLE_GRID, Uc), ("oracle_subspace", ORACLE_GRID, Uc)]
    for family, grid, gene in families:
        t0 = time.time()
        out = T.select_family(family, X, Z, n, grid, seed, gene=gene)
        for name, (model, best) in out.items():
            record(name, model, best, time.time() - t0)

    if full:
        # does stage 2 reach the objective obtained when it is started at the truth?
        i, j = np.asarray(test).T
        for l2 in (1e-3, 1e-2, 1e-1):
            start = dict(U=rs.compress(f["U"].T).T, W=f["W"], weight=f["lam"])
            at = two_stage_estimate(X, Z, n, R, l2, l2, start=start)
            many = two_stage_estimate(X, Z, n, R, l2, l2, n_init=T.N_STARTS, seed=seed)
            for tag, e in (("truth_start", at), ("restarts", many)):
                est = rs.expand((e["weight"] * e["W"][i] * e["W"][j]) @ e["U"].T)
                diag[f"s2_{tag}_obj_l2_{l2:g}"] = e["objective"]
                diag[f"s2_{tag}_rel_l2_{l2:g}"] = rel(est, t2)
    return rows, diag


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/synthetic/two_stage.csv")
    ap.add_argument("--workers", type=int, default=28)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    # aligned (Gate 2 cells are frac <= 0.2): all variants and oracles, 10 seeds.
    # other scenarios: the two_stage family only, 3 seeds (descriptive).
    jobs = [(s, fr, nz, seed, True)
            for s, fr, nz, seed in itertools.product(["aligned"], FRACS, NOISES, range(10))]
    jobs += [(s, fr, nz, seed, False) for s, fr, nz, seed in itertools.product(
        [s for s in S.SCENARIOS if s != "aligned"], FRACS, NOISES, range(3))]
    if a.quick:
        jobs = [("aligned", 0.2, 0.3, 100, True), ("partial", 0.4, 1.0, 100, False)]
    t0 = time.time()
    rows, diags = [], []
    diag_out = a.out.replace(".csv", "_diagnostics.csv")
    with Pool(a.workers) as pool:
        for k, (rs_, dg) in enumerate(pool.imap_unordered(run, jobs)):
            rows += rs_
            diags.append(dg)
            if k % 10 == 0:
                pd.DataFrame(rows).to_csv(a.out + ".partial", index=False)
                pd.DataFrame(diags).to_csv(diag_out + ".partial", index=False)
    key = ["scenario", "frac", "noise", "seed"]
    pd.DataFrame(rows).sort_values(key + ["method"]).to_csv(a.out, index=False)
    pd.DataFrame(diags).sort_values(key).to_csv(diag_out, index=False)
    for p in (a.out, diag_out):
        if os.path.exists(p + ".partial"):
            os.remove(p + ".partial")
    print(f"{len(jobs)} data sets, {time.time() - t0:.0f} s -> {a.out}")
