"""Before reusing the previous Gate 2 results (PerturbTensor 0.2.1) next to the two-stage
results (0.3.0): refit the joint `shared` model and the `independent` model with the current
package on one data set per gate cell and compare with the stored numbers."""
import os

for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import warnings  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import pandas as pd  # noqa: E402
import perturbtensor  # noqa: E402
import torch  # noqa: E402
from perturbtensor import combos_to_design  # noqa: E402

from ptexp import methods as M  # noqa: E402
from ptexp import synthetic as S  # noqa: E402

G, P, R = 500, 20, 5
GRID = M.make_grid((5, 10), (1e-3, 1e-2, 1e-1))


def run(job):
    torch.set_num_threads(1)
    warnings.simplefilter("ignore")
    frac, noise, seed, kind = job
    d = S.make_dataset(G, P, R, "aligned", frac, noise, seed)
    test = d["test_pairs"]
    rs = M.RowSpace(d["Y"])
    model, best, _ = M.select_and_fit(kind, d["X"], rs.compress(d["Y"]), d["n"], GRID, seed,
                                      n_folds=2)
    pred = rs.expand(model.predict(combos_to_design(test, P)))
    inter = rs.expand(model.interaction_effect(test))
    return dict(frac=frac, noise=noise, seed=seed, method=kind,
                pred_mse_new=float(((pred - S.condition_means(d["factors"], test)) ** 2).mean()),
                inter_mse_new=float(((inter - S.interaction(d["factors"], test)) ** 2).mean()),
                rank_new=best["rank"], l2_new=best["l2"])


if __name__ == "__main__":
    jobs = [(fr, nz, 0, kind) for fr in (0.05, 0.10, 0.20) for nz in (0.3, 1.0)
            for kind in ("shared", "independent")]
    with Pool(4) as pool:
        new = pd.DataFrame(pool.map(run, jobs))
    old = pd.read_csv("results/synthetic/heldout_pairs.csv").query("scenario == 'aligned'")
    m = new.merge(old, on=["frac", "noise", "seed", "method"])
    m["pred_rel_diff"] = (m.pred_mse_new / m.pred_mse - 1).abs()
    m["inter_rel_diff"] = (m.inter_mse_new / m.inter_mse - 1).abs()
    m["same_grid_point"] = (m.rank_new == m["rank"]) & (m.l2_new == m.l2)
    out = m[["frac", "noise", "seed", "method", "pred_mse", "pred_mse_new", "pred_rel_diff",
             "inter_rel_diff", "same_grid_point"]]
    out.to_csv("results/synthetic/reuse_check.csv", index=False)
    print("PerturbTensor", perturbtensor.__version__)
    print(out.round(6).to_string(index=False))
    print("max relative difference:", float(m[["pred_rel_diff", "inter_rel_diff"]].max().max()))
