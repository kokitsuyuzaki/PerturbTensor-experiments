import json, sys, warnings
from multiprocessing import Pool
import numpy as np, torch
from perturbtensor import PerturbTensor, pseudobulk, simulate_data
from perturbtensor.factors import FactorModule
def run(job):
    torch.set_num_threads(1); warnings.simplefilter("ignore")
    rank, seed = job
    sim = simulate_data(n_genes=50, n_perturbations=8, rank=3, max_order=3, orders=(0,1,2,3), n_cells_per_combo=5, noise=0.3, seed=seed, signed_weights=True)
    X,Y,n = pseudobulk(sim.X, sim.Y); out=[]
    for name, signed, even in [("none",False,True),("all",True,False),("even",True,True)]:
        pass  # "all" (weights for odd orders too) was a development variant, removed in v0.2.0
        for n_init in (1,5):
            m = PerturbTensor(rank=rank, max_order=3, l2_orders={3:1e-2}, signed_weights=signed, n_init=n_init, random_state=0).fit(X,Y,sample_weight=n)
            r = m.predict(sim.X) - sim.Y_mean
            out.append(dict(rank=rank, seed=seed, variant=name, n_init=n_init, mse=float((r**2).mean()), data_loss=m.history_["data_loss"][-1]))
    return out
if __name__ == "__main__":
    jobs=[(r,s) for r in (3,6) for s in range(24)]
    with Pool(24) as pool: res=[x for xs in pool.imap_unordered(run, jobs) for x in xs]
    json.dump(res, open("order3.json","w"))
    import pandas as pd
    d=pd.DataFrame(res); d["fail"]=d.mse>0.05
    print(d.groupby(["rank","variant","n_init"]).agg(n=("mse","size"), fail=("fail","sum"), med_mse=("mse","median"), mean_mse=("mse","mean"), med_loss=("data_loss","median")).to_string())
