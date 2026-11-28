"""(a) random init, (b) start from the truth with one gene program sign-flipped."""
import itertools, json, sys, warnings
from multiprocessing import Pool
import numpy as np, torch
from perturbtensor import PerturbTensor, pseudobulk, simulate_data
from perturbtensor.simulate import all_combos, evaluate_factors
from perturbtensor.factors import FactorModule
from perturbtensor.design import padded_indices

def inter(f, combos):
    z = {**f, "intercept": 0 * f["intercept"], "perturbation": {1: 0 * f["perturbation"][1], 2: f["perturbation"][2]}}
    return evaluate_factors(combos, z)

def run(job):
    torch.set_num_threads(1); warnings.simplefilter("ignore")
    P, R, seed = job
    pairs = all_combos(P, 2)
    sim = simulate_data(n_genes=20, n_perturbations=P, rank=R, combos=[()] + all_combos(P, 1) + pairs,
                        n_cells_per_combo=10, noise=0.1, seed=seed, signed_weights=True)
    Xp, Yp, n = pseudobulk(sim.X, sim.Y); f = sim.factors; truth = inter(f, pairs)
    out = []
    for signed, n_init in itertools.product([False, True], [1, 5]):
        m = PerturbTensor(rank=R, signed_weights=signed, init="random", n_init=n_init, random_state=seed).fit(Xp, Yp, sample_weight=n)
        err = np.linalg.norm(m.interaction_effect(pairs) - truth) / np.linalg.norm(truth)
        out.append(dict(exp="random", P=P, R=R, seed=seed, signed=signed, n_init=n_init, err=err))
    # (b) wrong-sign start: truth, but component 0 of T2 has the wrong sign
    for signed in [False, True]:
        est = PerturbTensor(rank=R, signed_weights=signed, random_state=seed)
        mod = FactorModule(20, P, {1: R, 2: R}, signed_weights=signed, dtype=torch.float64)
        lam = np.asarray(f["weight"][2])
        with torch.no_grad():
            mod.intercept.copy_(torch.as_tensor(f["intercept"]))
            U = np.array(f["gene"][1]); V = np.array(f["perturbation"][1])
            if signed:
                l0 = lam.copy(); l0[0] *= -1       # wrong sign in lambda
                mod.order_weight(2).copy_(torch.as_tensor(l0))
            else:
                s = lam.copy(); s[0] *= -1         # wrong sign folded into (u, v)
                U = U * s; V = V * s
            mod.gene_factor(1).copy_(torch.as_tensor(U)); mod.pert_factor(1).copy_(torch.as_tensor(V))
            mod.pert_factor(2).copy_(torch.as_tensor(f["perturbation"][2]))
        from perturbtensor.model import _TrainingData
        from perturbtensor.losses import get_loss
        data = _TrainingData(csr=Xp, Y=Yp, weights=n, idx=torch.from_numpy(padded_indices(Xp)),
                             y=torch.as_tensor(Yp, dtype=torch.float64), w=torch.as_tensor(n, dtype=torch.float64))
        g = torch.Generator().manual_seed(seed)
        final, hist, ep, conv = est._optimize(mod, data, get_loss("gaussian"), 1e-3, {1: 1e-3, 2: 1e-3}, "lbfgs", None, g)
        with torch.no_grad():
            w = mod.pert_factor(2); u = mod.gene_factor(2)
            if signed: u = u * mod.order_weight(2)
            T = np.stack([(u @ (w[i] * w[j])).numpy() for i, j in pairs])
        err = np.linalg.norm(T - truth) / np.linalg.norm(truth)
        out.append(dict(exp="flipped", P=P, R=R, seed=seed, signed=signed, n_init=1, err=err))
    return out

if __name__ == "__main__":
    jobs = [(P, R, s) for (P, R) in [(8, 2), (10, 3), (12, 4)] for s in range(30)]
    with Pool(24) as pool:
        res = [r for rs in pool.imap_unordered(run, jobs, chunksize=2) for r in rs]
    json.dump(res, open(sys.argv[1], "w"))
