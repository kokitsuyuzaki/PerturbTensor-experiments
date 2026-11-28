"""Frequency of poor local minima at exact rank, with and without signed weights."""
import itertools, json, sys, warnings
from multiprocessing import Pool
import numpy as np, torch
from perturbtensor import PerturbTensor, pseudobulk, simulate_data, combos_to_design
from perturbtensor.simulate import all_combos, evaluate_factors

def run(job):
    torch.set_num_threads(1); warnings.simplefilter("ignore")
    P, R, noise, frac, truth_signed, seed = job
    rng = np.random.default_rng(seed)
    pairs = all_combos(P, 2); perm = rng.permutation(len(pairs))
    n_test = int(round(frac * len(pairs)))
    test = [pairs[i] for i in perm[:n_test]]; train = [pairs[i] for i in perm[n_test:]]
    sim = simulate_data(n_genes=20, n_perturbations=P, rank=R, combos=[()] + all_combos(P, 1) + train,
                        n_cells_per_combo=10, noise=noise, seed=seed, signed_weights=truth_signed)
    Xp, Yp, n = pseudobulk(sim.X, sim.Y)
    f = sim.factors
    def inter(combos):
        z = dict(f); z = {**f, "intercept": 0 * f["intercept"], "perturbation": {1: 0 * f["perturbation"][1], 2: f["perturbation"][2]}}
        return evaluate_factors(combos, z)
    out = []
    for signed, n_init in itertools.product([False, True], [1, 5]):
        m = PerturbTensor(rank=R, signed_weights=signed, n_init=n_init, random_state=seed).fit(Xp, Yp, sample_weight=n)
        tr = m.interaction_effect(train); t_tr = inter(train)
        err_tr = np.linalg.norm(tr - t_tr) / np.linalg.norm(t_tr)
        if test:
            te = m.interaction_effect(test); t_te = inter(test)
            err_te = np.linalg.norm(te - t_te) / np.linalg.norm(t_te)
        else:
            err_te = float("nan")
        out.append(dict(P=P, R=R, noise=noise, frac=frac, truth_signed=truth_signed, seed=seed, signed=signed,
                        n_init=n_init, obj=m.objective_, err_train=err_tr, err_test=err_te,
                        restarts=list(map(float, m.restart_objectives_)), converged=bool(m.converged_)))
    return out

if __name__ == "__main__":
    jobs = [(P, R, noise, frac, ts, seed)
            for (P, R) in [(8, 2), (10, 2), (10, 3), (12, 4)]
            for noise in [0.1] for frac in [0.0, 0.25] for ts in [False, True] for seed in range(30)]
    with Pool(24) as pool:
        res = [r for rs in pool.imap_unordered(run, jobs, chunksize=2) for r in rs]
    json.dump(res, open(sys.argv[1], "w"))
