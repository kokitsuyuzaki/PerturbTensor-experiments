"""Norman et al. 2019 (K562, CRISPRa) in the scFoundation processing used by
Ahlmann-Eltze et al. 2025 -> condition means.

Input : data/norman_scfoundation/scFoundation/GEARS/data/
        gse133344_k562gi_oe_pert227_84986_19264_withtotalcount.h5ad
        (https://ndownloader.figshare.com/files/44477939; log-normalised, 19,264 genes)
Output: data/norman_scfoundation_pb.npz: per condition label the mean profile, cell count and
        the means of two random halves of the cells (measurement-noise estimate).
"""
import glob
import warnings

import anndata as ad
import numpy as np
import scipy.sparse as sp

warnings.simplefilter("ignore")
path = glob.glob("data/norman_scfoundation/**/*.h5ad", recursive=True)[0]
adata = ad.read_h5ad(path)
X = sp.csr_matrix(adata.X)
labels = adata.obs["condition"].astype(str).to_numpy()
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
n_single = sum(("ctrl" in c) and c != "ctrl" for c in conds)
print("cells x genes", X.shape, "| labels", len(conds), "| single labels", n_single,
      "| doubles", len(conds) - n_single - 1,
      "| cells per label: min %d, median %d, max %d" % (n.min(), np.median(n), n.max()))
np.savez_compressed("data/norman_scfoundation_pb.npz", Y=Y, n=n, Ya=Ya, na=na, Yb=Yb, nb=nb,
                    conditions=conds.astype(str), genes=np.asarray(adata.var["gene_name"].astype(str)))
