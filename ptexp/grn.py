"""TFActProfiler prior network as gene-side and perturbation-side feature matrices.

Shared loader for every experiment that uses the TF-target regulatory weights
(bilinear regression; a GRN-informed PerturbTensor would use the same matrices).

Source: TFactprofiler_all.csv of Sugimoto et al. (2026, Nucleic Acids Res. 54, gkag897),
Zenodo record 20779282 (md5 2e171c71fdb561a84eec69c333ac6a01); columns source (TF), target,
weight (signed regression coefficient).  The file is not redistributed here:

    python -m ptexp.grn            # downloads it to data/tfactprofiler/

The resource was learned from expression atlases (DISCO, Tabula Sapiens, Human Cell Atlas,
ARCHS4), not from the Norman data; no expression value of this benchmark enters the features.
"""
from __future__ import annotations

import hashlib
import os
import urllib.request

import numpy as np
import pandas as pd

URL = "https://zenodo.org/api/records/20779282/files/TFactprofiler_all.csv/content"
MD5 = "2e171c71fdb561a84eec69c333ac6a01"
PATH = "data/tfactprofiler/TFactprofiler_all.csv"


def download(path=PATH):
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        urllib.request.urlretrieve(URL, path)
    md5 = hashlib.md5(open(path, "rb").read()).hexdigest()
    if md5 != MD5:
        raise ValueError(f"{path}: md5 {md5}, expected {MD5}")
    return path


def load_edges(path=PATH):
    """Edge list with one row per (source, target); duplicates averaged as in TFActProfiler."""
    t = pd.read_csv(download(path))
    return t.groupby(["source", "target"], as_index=False)["weight"].mean()


def unit_spectral_norm(M):
    s = np.linalg.norm(M, 2) if min(M.shape) else 0.0
    return M / s if s > 0 else M


def gene_features(edges, genes):
    """(len(genes), n_TF): weight of every TF on the gene as a target.  Genes that are not a
    target in the resource get a zero row.  Returns (matrix, TF names, covered mask)."""
    tfs = sorted(edges.source.unique())
    gi = {g: k for k, g in enumerate(genes)}
    ti = {t: k for k, t in enumerate(tfs)}
    e = edges[edges.target.isin(gi)]
    M = np.zeros((len(genes), len(tfs)))
    M[e.target.map(gi).to_numpy(), e.source.map(ti).to_numpy()] = e.weight.to_numpy()
    return M, tfs, np.abs(M).sum(1) > 0


def perturbation_features(edges, perts):
    """(len(perts), n_target + n_TF): for every perturbed gene, its weights on its targets
    (as a TF; zero if it is not a TF in the resource) next to the weights of the TFs that
    regulate it (as a target).  Each block is scaled to spectral norm 1 before joining.
    Returns (matrix, dict of coverage masks)."""
    targets = sorted(edges.target.unique())
    tfs = sorted(edges.source.unique())
    pi = {g: k for k, g in enumerate(perts)}
    out = np.zeros((len(perts), len(targets)))
    e = edges[edges.source.isin(pi)]
    out[e.source.map(pi).to_numpy(),
        e.target.map({t: k for k, t in enumerate(targets)}).to_numpy()] = e.weight.to_numpy()
    inc = np.zeros((len(perts), len(tfs)))
    e = edges[edges.target.isin(pi)]
    inc[e.target.map(pi).to_numpy(),
        e.source.map({t: k for k, t in enumerate(tfs)}).to_numpy()] = e.weight.to_numpy()
    cover = dict(as_tf=np.abs(out).sum(1) > 0, as_target=np.abs(inc).sum(1) > 0)
    return np.hstack([unit_spectral_norm(out), unit_spectral_norm(inc)]), cover


if __name__ == "__main__":
    print(download())
