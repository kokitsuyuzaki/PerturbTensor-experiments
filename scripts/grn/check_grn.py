"""Checks before the GRN PoC (no new prediction of held-out pairs is looked at here except
the re-computation of the stored predictions of the existing model 7).

1. perturbtensor 0.4.0 without features reproduces the stored predictions of the final PoC
   (seed 1, pt_cv = two-stage + refine, rank 80, L2 0.01; data/final/pred).
2. The feature matrices: orthonormality, nesting in d, zero rows, spans.
3. A full-rank orthogonal feature basis gives the unrestricted model on the Norman training
   data (stage-2 objective, seed 1, rank 5).
4. The reference results that are reused refer to the same 310 evaluations.
"""
import os

# Same numerical conditions as the worker processes of the runs (single-threaded BLAS and
# torch): the fits are non-convex, and a different summation order can end in another
# local minimum.
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "1"
import sys  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)

sys.path.insert(0, os.path.dirname(__file__))
import run_grn as RG  # noqa: E402

from ptexp import featint as FI  # noqa: E402

RF = RG.RF
warnings.simplefilter("ignore")
RG.init()
ok = []


def check(name, cond, detail=""):
    ok.append(bool(cond))
    print(f"[{'ok' if cond else 'FAIL'}] {name} {detail}")


D = RF.seed_data(1)
X, Z, n = D["X"], D["Z"], D["n"]

# 1 ----------------------------------------------------------------------------------
old = np.load("data/final/pred/seed1_pt_cv.npz")
m = RF.fit("two_stage", X, Z, n, 80, 0.01, 1)["pt_two_stage_refine"]
pred = (m.predict(D["Xq"])[: len(D["pairs"])] @ D["Bt"].T).astype(np.float32)
diff = float(np.abs(pred - old["pred"]).max())
check("v0.4.0 without features = stored final-PoC predictions (seed 1)", diff < 1e-6,
      f"max abs diff {diff:.2e}")
m0 = FI.fit("two_stage", X, Z, n, 80, 0.01, 1, None)["pt_two_stage_refine"]
d0 = float(np.abs(m0.predict(D["Xq"]) - m.predict(D["Xq"])).max())
check("ptexp.featint.fit(F=None) = final-PoC fit", d0 < 1e-8, f"max abs diff {d0:.2e}")

# 2 ----------------------------------------------------------------------------------
P = D["P"]
for kind in FI.KINDS:
    F20 = RG.features(kind, 20, X, Z, n)
    for d in RG.DS:
        F = RG.features(kind, d, X, Z, n)
        from perturbtensor.features import feature_basis
        fb = feature_basis(F, P)
        H = fb.basis
        zero = int(fb.zero_rows.sum())
        good = (H.shape == (P, d) and np.allclose(H.T @ H, np.eye(d), atol=1e-10)
                and np.allclose(F, F20[:, :d]) and np.allclose(H @ (H.T @ F), F, atol=1e-10))
        if kind == "tfact":
            good = good and zero == 1 and np.all(H[fb.zero_rows] == 0)
        check(f"basis {kind:10s} d={d:2d}: orthonormal, nested, spans F; zero rows {zero}", good)
tf, sh = RG.EXT["tfact"], RG.EXT["shuffle1"]
check("shuffle = row permutation of tfact",
      np.allclose(np.sort(np.linalg.norm(tf, axis=1)), np.sort(np.linalg.norm(sh, axis=1)))
      and not np.allclose(tf, sh))
zero_gene = [g for g, z in zip(RF.DATA["genes"], ~np.any(tf != 0, axis=1)) if z]
check("zero-feature genes in tfact", zero_gene == ["CKS1B"], str(zero_gene))

# 3 ----------------------------------------------------------------------------------
from perturbtensor import PerturbTensor  # noqa: E402

kw = dict(rank=5, l2=0.01, random_state=1, estimation="two_stage", n_init_stage2=20,
          dtype="float64")
q = np.linalg.qr(np.random.default_rng(0).standard_normal((P, P)))[0]
a = PerturbTensor(**kw).fit(X, Z, sample_weight=n)
b = PerturbTensor(**kw).fit(X, Z, sample_weight=n, perturbation_features=np.eye(P))
c = PerturbTensor(**kw).fit(X, Z, sample_weight=n, perturbation_features=q)
for name, mm in (("identity", b), ("random orthogonal 101 x 101", c)):
    r = abs(mm.stage2_objective_ / a.stage2_objective_ - 1)
    check(f"full-rank basis ({name}) = unrestricted model: stage-2 objective", r < 1e-3,
          f"rel diff {r:.1e}")

# 4 ----------------------------------------------------------------------------------
fin = pd.read_csv("results/final/pairs.csv")
abl = pd.read_csv("results/ablation/pairs.csv")
bil = pd.read_csv("results/bilinear/pairs.csv.gz")
key = fin[fin.method == "additive"].set_index(["seed", "pair"]).l2
a1 = abl[abl.condition == "A1"].set_index(["seed", "pair"]).l2
check("final / ablation: same 310 evaluations, additive L2 identical",
      len(key) == 310 and key.index.sort_values().equals(a1.index.sort_values())
      and np.abs(key - a1.reindex(key.index)).max() < 1e-8,
      f"mean L2 {key.mean():.3f} / {a1.mean():.3f}")
b_ii = bil[(bil.g == "I") & (bil.h == "I") & (bil.data == 2) & (bil.kind == "selected")]
b_ii = b_ii.set_index(["seed", "pair"]).l2
b2 = abl[abl.condition == "B2"].set_index(["seed", "pair"]).l2
check("bilinear / ablation: same 310 evaluations, Ridge identical",
      len(b_ii) == 310 and np.abs(b_ii - b2.reindex(b_ii.index)).max() < 1e-8,
      f"mean L2 {b_ii.mean():.3f} / {b2.mean():.3f}")
for name, val, ref in (
        ("additive", key.mean(), 2.766), ("OLS (A2)", abl[abl.condition == "A2"].l2.mean(), 2.356),
        ("Ridge (B2)", b2.mean(), 2.321),
        ("nuclear norm", fin[fin.method == "lowrank_additive"].l2.mean(), 2.271),
        ("PerturbTensor", fin[fin.method == "pt_cv"].l2.mean(), 2.419)):
    check(f"known score {name}", abs(val - ref) < 5e-4, f"{val:.4f} (expected {ref})")
for g, h, ref in (("svd", "I", 2.316), ("I", "tf_raw", 2.344)):
    v = bil[(bil.g == g) & (bil.h == h) & (bil.data == 2) & (bil.kind == "selected")]
    check(f"known score bilinear {g} x {h}", len(v) == 310 and abs(v.l2.mean() - ref) < 5e-4,
          f"{v.l2.mean():.4f} (expected {ref})")
print(f"{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
