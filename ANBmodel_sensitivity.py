#%%
import ANBmodel as anb

PRESSURES = [4]            # extend to [0, 1, 2, 4, 8, 16] for the full sensitivity figures
SEEDS = list(range(100))

# ---- one-at-a-time sensitivity sweeps (all four model variants) ----
SWEEPS = {
    # "N_AGENTS":          [50, 200],
    # "N_BELIEFS":         [5, 15],
    # "ACTIVATION_MEMORY": [2, 5],
    # "avg_nbs":           [5, 15],  
    # "beta":              [1.0, 2.0, 4.0, 5.0],
    # "eps":               [0.5, 2.0],
    # "init_w":            [0.0, 0.6],
}
sens_experiments = [(f"{k}={v}", {k: v}) for k, vals in SWEEPS.items() for v in vals]

# ---- social adaptation sweep (fully adaptive networks only) ----
MUS =  [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5,1.0]
social_experiments = [(f"mu={mu}", {"mu": mu}) for mu in MUS]
adaptive_only = [c for c in anb.CONFIGS if c[0] == "adaptive_throughout"]

jobs = (
    anb.build_jobs(sens_experiments, anb.CONFIGS, PRESSURES, SEEDS)
    + anb.build_jobs(social_experiments, adaptive_only, PRESSURES, SEEDS)
)
#%%
if __name__ == "__main__":
    anb.run_jobs(jobs)