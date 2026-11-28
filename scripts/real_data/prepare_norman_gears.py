"""Norman et al. 2019 (K562, CRISPRa) as distributed by GEARS -> condition means.

Input : data/norman_dl/norman/perturb_processed.h5ad
        (https://dataverse.harvard.edu/api/access/datafile/6154020; log-normalised,
        5,045 genes, 91,205 cells; the file labels the cell type "A549", the cells are K562)
Output: data/norman_gears_pb.npz with one row per GEARS condition label ("A+ctrl" and
        "ctrl+A" are distinct labels in GEARS and are kept distinct here so that the official
        splits can be applied): mean profile, cell count, means of two random halves of the
        cells (measurement-noise estimate) and the GEARS top-20 DE gene indices
        (`uns['top_non_dropout_de_20']`, used only for evaluation).
"""
import warnings

import anndata as ad
import numpy as np
import scipy.sparse as sp

warnings.simplefilter("ignore")
adata = ad.read_h5ad("data/norman_dl/norman/perturb_processed.h5ad")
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
gene_ids = list(adata.var_names)
pos = {g: i for i, g in enumerate(gene_ids)}
name = dict(zip(labels, adata.obs["condition_name"].astype(str)))
de20 = np.full((len(conds), 20), -1, dtype=np.int64)
for r, c in enumerate(conds):
    if c != "ctrl":
        idx = [pos[g] for g in adata.uns["top_non_dropout_de_20"][name[c]]]
        de20[r, : len(idx)] = idx
print("cells x genes", X.shape, "| condition labels", len(conds),
      "| cells per label: min %d, median %d, max %d" % (n.min(), np.median(n), n.max()))
np.savez_compressed(
    "data/norman_gears_pb.npz", Y=Y, n=n, Ya=Ya, na=na, Yb=Yb, nb=nb, conditions=conds.astype(str),
    de20=de20, gene_ids=np.array(gene_ids), genes=np.asarray(adata.var["gene_name"].astype(str)),
)
