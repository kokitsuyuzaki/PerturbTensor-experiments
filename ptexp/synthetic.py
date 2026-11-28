"""Synthetic pseudo-bulk data with a controlled relation between the gene factors of
the main effects (U) and of the pairwise interactions (U2)."""
from __future__ import annotations

import numpy as np
from perturbtensor import combos_to_design
from perturbtensor.simulate import all_combos

SCENARIOS = ("aligned", "partial", "subspace", "unrelated", "fullrank", "none")


def make_factors(G, P, R, scenario, interaction_scale, rng):
    U = rng.standard_normal((G, R))
    V = rng.standard_normal((P, R))
    W = interaction_scale * rng.standard_normal((P, R))
    lam = rng.choice([-1.0, 1.0], size=R)
    if scenario == "aligned":
        U2 = U.copy()
    elif scenario == "partial":
        U2 = U.copy()
        k = R - (R * 3) // 5  # 3 of 5 components shared
        U2[:, R - k:] = rng.standard_normal((G, k))
    elif scenario == "subspace":
        Q, _ = np.linalg.qr(rng.standard_normal((R, R)))
        U2 = U @ Q
    elif scenario == "unrelated":
        U2 = rng.standard_normal((G, R))
    elif scenario in ("fullrank", "none"):
        U2 = U.copy()
    else:
        raise ValueError(scenario)
    f = dict(mu=rng.standard_normal(G), U=U, V=V, U2=U2, W=W, lam=lam)
    if scenario == "none":  # purely additive truth
        f["W"] = np.zeros_like(W)
    if scenario == "fullrank":
        # no low-rank structure: every pair has an independent interaction profile with the
        # same expected squared norm as in the low-rank scenarios (R * interaction_scale^4 per gene)
        T = rng.standard_normal((P, P, G)) * np.sqrt(R) * interaction_scale ** 2
        f["T2_dense"] = (T + T.transpose(1, 0, 2)) / np.sqrt(2)
    return f


def interaction(f, pairs):
    """True pairwise coefficients T2[:, i, j], shape (n_pairs, G)."""
    i, j = np.asarray(pairs).T
    if "T2_dense" in f:
        return f["T2_dense"][i, j]
    return (f["W"][i] * f["W"][j] * f["lam"]) @ f["U2"].T


def condition_means(f, combos):
    out = np.tile(f["mu"], (len(combos), 1))
    A = f["U"] @ f["V"].T
    for row, c in enumerate(combos):
        for i in c:
            out[row] += A[:, i]
    pairs = [(row, c) for row, c in enumerate(combos) if len(c) == 2]
    if pairs:
        rows, cs = zip(*pairs)
        out[list(rows)] += interaction(f, cs)
    return out


def make_dataset(G, P, R, scenario, frac_pairs, noise, seed, interaction_scale=0.5):
    """Controls, all singles and a random fraction of the pairs, one noisy mean per condition."""
    rng = np.random.default_rng(seed)
    f = make_factors(G, P, R, scenario, interaction_scale, rng)
    pairs = all_combos(P, 2)
    perm = rng.permutation(len(pairs))
    n_train = max(3, int(round(frac_pairs * len(pairs))))
    train_pairs = [pairs[i] for i in perm[:n_train]]
    test_pairs = [pairs[i] for i in perm[n_train:]]
    combos = [()] + all_combos(P, 1) + train_pairs
    Y = condition_means(f, combos) + noise * rng.standard_normal((len(combos), G))
    X = combos_to_design(combos, P)
    return dict(X=X, Y=Y, n=np.ones(len(combos)), factors=f,
                train_pairs=train_pairs, test_pairs=test_pairs)
