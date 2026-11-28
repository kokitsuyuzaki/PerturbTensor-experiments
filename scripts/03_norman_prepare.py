"""Norman et al. 2019 (GEARS-processed) -> condition means (pseudo-bulk).

Input : data/norman_dl/norman/perturb_processed.h5ad  (log-normalised, 5,045 genes)
Output: data/norman_pb.npz with, per condition, the mean profile, the cell count and the
        means of two random halves of the cells (to estimate measurement noise).
"""
import warnings

import anndata as ad
import numpy as np
import scipy.sparse as sp

warnings.simplefilter("ignore")
adata = ad.read_h5ad("data/norman_dl/norman/perturb_processed.h5ad")
X = sp.csr_matrix(adata.X)
print("cells x genes", X.shape, "max", X.max(), "integer-valued:", bool(np.allclose(X.data[:1000] % 1, 0)))


def canon(label):
    genes = sorted(g for g in str(label).split("+") if g != "ctrl")
    return "+".join(genes) if genes else "ctrl"


labels = np.array([canon(c) for c in adata.obs["condition"].astype(str)])
conds, inv = np.unique(labels, return_inverse=True)
rng = np.random.default_rng(0)
half = rng.random(len(labels)) < 0.5


def group_means(mask):
    rows = np.flatnonzero(mask)
    agg = sp.csr_matrix((np.ones(rows.size), (inv[rows], rows)), shape=(len(conds), X.shape[0]))
    n = np.asarray(agg.sum(axis=1)).ravel()
    return np.asarray((agg @ X).todense()) / np.maximum(n, 1)[:, None], n


Y, n = group_means(np.ones(len(labels), bool))
Ya, na = group_means(half)
Yb, nb = group_means(~half)
order = np.array([0 if c == "ctrl" else c.count("+") + 1 for c in conds])
print("conditions:", {k: int((order == k).sum()) for k in np.unique(order)})
print("cells per condition: min %d, median %d, max %d" % (n.min(), np.median(n), n.max()))
np.savez_compressed(
    "data/norman_pb.npz", Y=Y, n=n, Ya=Ya, na=na, Yb=Yb, nb=nb, conditions=conds,
    genes=np.asarray(adata.var["gene_name"].astype(str)),
)
