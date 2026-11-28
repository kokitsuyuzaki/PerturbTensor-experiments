"""Official GEARS 'simulation' splits of the Norman data set, written to configs/.

Run in the `ptexp-gears` environment (cell-gears 0.1.2). Calls the same
`gears.data_utils.DataSplitter` that `PertData.prepare_split(split='simulation', seed=s)`
uses, with the GEARS defaults (train_gene_set_size=0.75, combo_seen2_train_frac=0.75),
so the condition lists are identical to those of a GEARS run with that seed.
"""
import json
import warnings

import anndata as ad
from importlib.metadata import version
from gears.data_utils import DataSplitter

warnings.simplefilter("ignore")
adata = ad.read_h5ad("data/norman_dl/norman/perturb_processed.h5ad", backed="r")
obs = adata.obs[["condition"]].copy()
obs["condition"] = obs["condition"].astype(str)
shell = ad.AnnData(obs=obs)
out = {"gears_version": version("cell-gears"), "train_gene_set_size": 0.75,
       "combo_seen2_train_frac": 0.75, "splits": {}}
for seed in (1, 2, 3, 4, 5):
    splitter = DataSplitter(shell.copy(), split_type="simulation")
    a, subgroup = splitter.split_data(train_gene_set_size=0.75, combo_seen2_train_frac=0.75,
                                      seed=seed)
    sets = {k: sorted(v["condition"].unique()) for k, v in a.obs.groupby("split")}
    out["splits"][str(seed)] = {
        "train": sets["train"], "val": sets["val"], "test": sets["test"],
        "test_subgroup": {k: sorted(v) for k, v in subgroup["test_subgroup"].items()},
        "val_subgroup": {k: sorted(v) for k, v in subgroup["val_subgroup"].items()},
    }
    print(seed, {k: len(v) for k, v in sets.items()},
          {k: len(v) for k, v in subgroup["test_subgroup"].items()})
json.dump(out, open("configs/norman_gears_splits.json", "w"), indent=1)
