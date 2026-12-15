# %%
"""
Adaptive Networks of Beliefs Model
version 2026-12, Peter Steiglechner, steiglechner@csh.ac.at
"""

import multiprocessing
import os
from itertools import combinations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

# %% ------------------------------------------------------------------
# STRUCTURAL PARAMETERS (global because they set array shapes / column layout)
# Change them only through configure(), which recomputes everything derived from them.
# ---------------------------------------------------------------------
BASELINE_GLOBALS = dict(
    N_AGENTS=100,          # N
    N_BELIEFS=10,          # M
    ACTIVATION_MEMORY=1,   # tau
)

META_NAMES = ["t", "id"]
METRIC_NAMES = [
    "n_nbs", "H_pers_nonfoc", "H_pers_foc", "H_soc", "H_ext",
    "triBalance_tot", "triBalance_foc", "connectedness_tot", "connectedness_foc",
    "clustering", "expectedInfluence_foc",
    "x_focal", "extremity_nonfoc",
]  # fmt: skip
RESPONSE_NAMES = ["persistPos", "nonpersistPos", "compliant", "resilient", "resistant", "latecompliant"]
FOCAL = 0
EDGE_DECAY = 0.0  # lambda: decay of edge weights (regularisation)

TWO_PRESSURE_EVENTS = False  # if True: run to t=300, second pressure event at t=201-250
SAVE_ALL_STEPS = False  # if True: save every time step of every agent (large!)
OUTPUT_DIR = "simOut/"
 
PRESSURE_STEPS = list(range(101, 151)) + (list(range(201, 251)) if TWO_PRESSURE_EVENTS else [])
PRESSURE_START = PRESSURE_STEPS[0]
T_FINAL = 200 if not TWO_PRESSURE_EVENTS else 300
 
# Windows over which each agent's beliefs are averaged to classify its response
PRE_WINDOW = list(range(91, 101))  # just before the (first) event
DURING_WINDOW = list(range(141, 151))  # end of the first event
POST_WINDOW = list(range(191, 201))  # well after the first event
DURING_WINDOW_2 = list(range(241, 251))  # second event
POST_WINDOW_2 = list(range(291, 301))
 
# Time steps at which metrics are recorded
RECORDED_STEPS = (
    set(range(T_FINAL + 1))
    if SAVE_ALL_STEPS
    else {0, 1, 100, 200, T_FINAL, *PRE_WINDOW, *DURING_WINDOW, *POST_WINDOW}
    | ({*DURING_WINDOW_2, *POST_WINDOW_2, 300} if TWO_PRESSURE_EVENTS else set())
)
 
BELIEF_VALUES = np.linspace(-1, 1, 21)  # possible values of a belief
N_BELIEF_VALUES = len(BELIEF_VALUES)

def configure(**overrides):
    """(Re)build all module-level quantities that depend on N_AGENTS, N_BELIEFS, ACTIVATION_MEMORY.
    Unspecified values fall back to BASELINE_GLOBALS, so every call starts from a clean state."""
    global N_AGENTS, N_BELIEFS, ACTIVATION_MEMORY
    global ALL_BELIEFS, OTHER_BELIEFS, EDGES, EDGE_ENDS, EDGE_INDEX, EDGES_OF_BELIEF, FOCAL_EDGE_BOOL
    global BELIEF_NAMES, EDGE_NAMES, ALL_NAMES, COL
    global BELIEF_COLS, EDGE_COLS, CHANGE_COLS, N_OUTPUT_COLS, FOCAL_COL, NONFOCAL_COLS

    unknown = set(overrides) - set(BASELINE_GLOBALS)
    if unknown:
        raise ValueError(f"Not a structural global: {unknown}. Allowed: {list(BASELINE_GLOBALS)}")
    cfg = {**BASELINE_GLOBALS, **overrides}
    N_AGENTS, N_BELIEFS, ACTIVATION_MEMORY = (
        cfg["N_AGENTS"], cfg["N_BELIEFS"], cfg["ACTIVATION_MEMORY"]
    )

    # indexing helpers
    ALL_BELIEFS = list(range(N_BELIEFS))
    OTHER_BELIEFS = {b: [o for o in ALL_BELIEFS if o != b] for b in ALL_BELIEFS}
    EDGES = list(combinations(ALL_BELIEFS, 2))
    EDGE_ENDS = np.array(EDGES)
    EDGE_INDEX = {e: k for k, e in enumerate(EDGES)}
    EDGES_OF_BELIEF = {
        b: [EDGE_INDEX[tuple(sorted((b, o)))] for o in OTHER_BELIEFS[b]] for b in ALL_BELIEFS
    }
    FOCAL_EDGE_BOOL = np.array([FOCAL in e for e in EDGES]).astype(float)
    
    # column layout
    BELIEF_NAMES = [str(b) for b in ALL_BELIEFS]
    EDGE_NAMES = [f"w{i}{j}" for i, j in EDGES]
    ALL_NAMES = META_NAMES + METRIC_NAMES + RESPONSE_NAMES + BELIEF_NAMES + EDGE_NAMES
    COL = {name: i for i, name in enumerate(ALL_NAMES)}
    BELIEF_COLS = range(len(META_NAMES + METRIC_NAMES + RESPONSE_NAMES), len(ALL_NAMES) - len(EDGE_NAMES))
    EDGE_COLS = range(BELIEF_COLS.stop, BELIEF_COLS.stop + len(EDGE_NAMES))
    CHANGE_COLS = range(EDGE_COLS.stop, EDGE_COLS.stop + ACTIVATION_MEMORY * N_BELIEFS)
    N_OUTPUT_COLS = EDGE_COLS.stop
    FOCAL_COL = BELIEF_COLS[FOCAL]
    NONFOCAL_COLS = [c for c in BELIEF_COLS if c != FOCAL_COL]


configure()  # baseline on import

# %% ------------------------------------------------------------------
# INITIALISATION
# ---------------------------------------------------------------------
def init_agents(init_w):
    agents = np.full((N_AGENTS, CHANGE_COLS.stop), np.nan)
    agents[:, COL["t"]] = 0
    agents[:, COL["id"]] = np.arange(N_AGENTS)
    agents[:, EDGE_COLS] = init_w
    agents[:, CHANGE_COLS] = 0
    for a in range(N_AGENTS):
        # (keep p=...: it determines which random numbers are drawn)
        agents[a, BELIEF_COLS] = np.random.choice(
            BELIEF_VALUES, size=N_BELIEFS, p=np.ones(N_BELIEF_VALUES) / N_BELIEF_VALUES
        )
    return agents


def init_social_network(seed, avg_nbs):
    """Erdos-Renyi graph. Returns, for each agent, the array of its contacts' ids.
    NOTE: this re-seeds the global RNG, so the simulation continues from the
    state right after the graph was drawn."""
    np.random.seed(seed)
    link_prob = avg_nbs/N_AGENTS
    upper = np.triu(np.random.random((N_AGENTS, N_AGENTS)) <= link_prob, k=1)
    adjacency = upper | upper.T
    return [np.flatnonzero(adjacency[i]) for i in range(N_AGENTS)]


# %% ------------------------------------------------------------------
# BELIEF AND EDGE-WEIGHT UPDATES
# ---------------------------------------------------------------------
def network_field(agent, belief):
    """sum_{o != belief} w_{belief,o} * x_o : pull of the agent's belief network on `belief`."""
    return np.sum(
        agent[BELIEF_COLS][OTHER_BELIEFS[belief]] * agent[EDGE_COLS][EDGES_OF_BELIEF[belief]]
    )


def adoption_probabilities(belief, agent, pressure_field, social_field, beta):
    """Probability of adopting each value in BELIEF_VALUES for `belief` (Glauber dynamics)."""
    old_value = agent[BELIEF_COLS][belief]
    delta_D = -(BELIEF_VALUES - old_value) * (
        network_field(agent, belief) + pressure_field + social_field
    )
    p = 0.5 * (1 + np.tanh( - beta * delta_D / 2))  # = 1.0 / (1.0 + np.exp(beta * delta_D))
    return p / p.sum()


def update_beliefs(agent, pressure, beta, rho, summed_contact_beliefs, belief_order):
    """Update all beliefs of one agent (in place) in random order."""
    prior_beliefs = np.copy(agent[BELIEF_COLS])
    for belief in belief_order:
        if belief == FOCAL:  # only the focal belief is socially exchanged and targeted by pressure
            pressure_field = pressure    # presurre to +1
            social_field = rho * summed_contact_beliefs
        else:
            pressure_field, social_field = 0, 0
        probabilities = adoption_probabilities(belief, agent, pressure_field, social_field, beta)
        agent[BELIEF_COLS[belief]] = np.random.choice(BELIEF_VALUES, p=probabilities)

    # shift stored belief changes by one time step, then store the newest change
    agent[CHANGE_COLS[N_BELIEFS:]] = agent[CHANGE_COLS[:-N_BELIEFS]]
    agent[CHANGE_COLS[:N_BELIEFS]] = agent[BELIEF_COLS] - prior_beliefs

# def mean_contact_cooccurrence(contact_beliefs):
#     """Mean over contacts of x_i * x_j for every belief pair (i, j), ordered like EDGES."""
#     return (contact_beliefs[:, EDGE_ENDS[:, 0]] * contact_beliefs[:, EDGE_ENDS[:, 1]]).mean(axis=0)


# def update_edge_weights(agent, eps, mu, contact_cooccurrence):
#     """New edge weights: internal (Hebbian) adaptation + social adaptation - decay.
#     Social adaptation pulls w_ij toward the contacts' mean co-occurrence x_i * x_j."""
#     edge_weights = agent[EDGE_COLS]
#     recent_changes = agent[CHANGE_COLS].reshape((ACTIVATION_MEMORY, N_BELIEFS)).mean(axis=0)
#     return np.clip(
#         edge_weights
#         + eps * recent_changes[EDGE_ENDS[:, 0]] * recent_changes[EDGE_ENDS[:, 1]]
#         + mu * (contact_cooccurrence - edge_weights)
#         - EDGE_DECAY * edge_weights, 
#         a_min=-1,
#         a_max=1
#         )
    
def update_edge_weights(agent, eps, mu, contact_mean_edges):
    """New edge weights: internal (Hebbian) adaptation + social adaptation - decay."""
    edge_weights = agent[EDGE_COLS]
    recent_changes = agent[CHANGE_COLS].reshape((ACTIVATION_MEMORY, N_BELIEFS)).mean(axis=0)
    return np.clip(
        edge_weights
        + eps * recent_changes[EDGE_ENDS[:, 0]] * recent_changes[EDGE_ENDS[:, 1]]
        + mu * (contact_mean_edges - edge_weights)
        - EDGE_DECAY * edge_weights, 
        a_min=-1,
        a_max=1
    )


# %% ------------------------------------------------------------------
# METRICS
# ---------------------------------------------------------------------
def compute_dissonances(t, agents, contacts, params):
    """Personal, focal-personal, social and external dissonance of every agent."""
    personal, personal_focal, social, external = [], [], [], []
    for n in range(N_AGENTS):
        agent = agents[n]
        x_foc = agent[FOCAL_COL]

        # personal = -0.5 * sum_m sum_{n != m} w_mn x_m x_n  (each pair counted twice -> 0.5)
        personal.append(
            -0.5 * np.sum([agent[BELIEF_COLS[b]] * network_field(agent, b) for b in ALL_BELIEFS])
        )
        personal_focal.append(-x_foc * network_field(agent, FOCAL))
        external.append(-params["ext_strength"] * x_foc if t in PRESSURE_STEPS else 0)

        if len(contacts[n]) > 0:
            social.append(-params["rho"] * x_foc * np.nansum(agents[contacts[n]][:, FOCAL_COL]))
        else:
            social.append(0)
    return personal, personal_focal, social, external


def compute_network_metrics(agents):
    """Structural metrics of every agent's belief network."""
    W = agents[:, EDGE_COLS]  # (n_agents, n_edges)

    # structural balance: number of balanced triangles (positive product of edge weights)
    tribalanced_all = np.zeros(len(agents))
    tribalanced_focal = np.zeros(len(agents))
    for a, b, c in combinations(ALL_BELIEFS, 3):
        tribalanced = (
            W[:, EDGE_INDEX[(a, b)]] * W[:, EDGE_INDEX[(a, c)]] * W[:, EDGE_INDEX[(b, c)]]
        ) > 0
        tribalanced_all += tribalanced
        if FOCAL in (a, b, c):
            tribalanced_focal += tribalanced

    # connectedness: mean absolute edge weight (overall / around the focal belief)
    connectedness_all = np.abs(W).mean(axis=1)
    connectedness_focal = np.abs(W[:, EDGES_OF_BELIEF[FOCAL]]).mean(axis=1)

    # full symmetric weight matrices, (n_agents, M, M)
    A = np.zeros((len(agents), N_BELIEFS, N_BELIEFS))
    A[:, EDGE_ENDS[:, 0], EDGE_ENDS[:, 1]] = W
    A[:, EDGE_ENDS[:, 1], EDGE_ENDS[:, 0]] = W
    absA = np.abs(A)

    # weighted clustering coefficient (Onnela et al.)
    if (absA.max(axis=(1, 2), keepdims=True)>0).all():
        absA_norm = (absA / absA.max(axis=(1, 2), keepdims=True))
    else: 
        absA_norm = absA
    absA_norm_cbrt = absA_norm ** (1 / 3)
    triangle_intensity = np.einsum("aij,ajk,aki->ai", absA_norm_cbrt, absA_norm_cbrt, absA_norm_cbrt)
    degrees = (absA > 0).sum(axis=2)  # (n_agents, M)
    node_clustering =  triangle_intensity / (degrees * (degrees - 1)) if (degrees>1).all() else np.zeros_like(triangle_intensity) 
    clustering = np.nanmean(node_clustering, axis=1)

    # expected influence of the other beliefs on the focal belief
    expected_influence = (A[:, FOCAL, :] * agents[:, BELIEF_COLS]).sum(axis=1)

    # # betweenness centrality of the focal belief (distance = 1 / |weight|)
    # dist_eps = 1e-6
    # graph = ig.Graph(n=N_BELIEFS, edges=EDGES, directed=False)
    # def focal_betweenness(a):
    #     w = absA[a, EDGE_ENDS[:, 0], EDGE_ENDS[:, 1]]
    #     distance = np.where(w > 0, 1.0 / (w + dist_eps), 1e9)
    #     return graph.betweenness(vertices=FOCAL, weights=distance.tolist(), directed=False)
    # betweenness_focal = np.array([focal_betweenness(a) for a in range(len(agents))])

    return (
        tribalanced_all, tribalanced_focal, connectedness_all, connectedness_focal,
        clustering, expected_influence
    )  # fmt: skip


def record_metrics(t, agents, contacts, params):
    """Compute all metrics and write them into the agent array (in place)."""
    personal, personal_focal, social, external = compute_dissonances(t, agents, contacts, params)
    balanced_all, balanced_focal, conn_all, conn_focal, clustering, exp_infl = (
        compute_network_metrics(agents)
    )
    metrics = {
        "n_nbs": [len(c) for c in contacts],
        "H_pers_nonfoc": np.array(personal) - np.array(personal_focal),
        "H_pers_foc": personal_focal,
        "H_soc": social,
        "H_ext": external,
        "triBalance_tot": balanced_all,
        "triBalance_foc": balanced_focal,
        "connectedness_tot": conn_all,
        "connectedness_foc": conn_focal,
        "clustering": clustering,
        # "bc_foc": betw_focal,
        "expectedInfluence_foc": exp_infl,
        "x_focal": agents[:, FOCAL_COL],
        "extremity_nonfoc": np.mean(np.abs(agents[:, NONFOCAL_COLS]), axis=1),
    }
    for name, values in metrics.items():
        agents[:, COL[name]] = values


# %% ------------------------------------------------------------------
# OUTPUT
# ---------------------------------------------------------------------
def classify_responses(focal_pivot):
    """Response type of each agent, based on its mean focal belief before / during / after pressure."""
    before = focal_pivot.loc[focal_pivot.index.isin(PRE_WINDOW)].mean(axis=0)
    during = focal_pivot.loc[focal_pivot.index.isin(DURING_WINDOW)].mean(axis=0)
    after = focal_pivot.loc[focal_pivot.index.isin(POST_WINDOW)].mean(axis=0)
    return {
        "persistPos": (before >= 0) * (during >= 0) * (after >= 0),
        "nonpersistPos": (before >= 0) * (after < 0),
        "compliant": (before < 0) * (during >= 0) * (after >= 0),
        "resilient": (before < 0) * (during >= 0) * (after < 0),
        "resistant": (before < 0) * (during < 0) * (after < 0),
        "latecompliant": (before < 0) * (during < 0) * (after >= 0),
    }


def snapshot_at(df, t):
    return df.loc[df.t == t][META_NAMES + METRIC_NAMES + BELIEF_NAMES + EDGE_NAMES]


def window_average(df, window):
    """Per-agent average of metrics, beliefs and edge weights over a time window."""
    out = (
        df.loc[df.t.isin(window)]
        .groupby("id")[METRIC_NAMES + BELIEF_NAMES + EDGE_NAMES]
        .mean()
        .reset_index()
    )
    out["t"] = np.mean(window)
    return out


def build_output(snapshots):
    df_full = pd.DataFrame(snapshots[:, :N_OUTPUT_COLS], columns=ALL_NAMES)
    focal_pivot = df_full.pivot_table(index="t", columns="id", values=BELIEF_NAMES[FOCAL])
    responses = classify_responses(focal_pivot)

    if SAVE_ALL_STEPS:  # response dummies are stored in the rows of the final time step
        final_rows = df_full.index[-N_AGENTS:]
        for name, flag in responses.items():
            df_full.loc[final_rows, name] = flag.astype(int).values
        return df_full

    # response dummies are stored once per agent, in the 'before' window
    before_df = window_average(df_full, PRE_WINDOW)
    for name, flag in responses.items():
        before_df[name] = flag

    frames = [
        snapshot_at(df_full, 0),
        before_df,
        snapshot_at(df_full, 100),
        window_average(df_full, DURING_WINDOW),
        window_average(df_full, POST_WINDOW),
        snapshot_at(df_full, 200),
    ]
    if TWO_PRESSURE_EVENTS:
        frames += [
            window_average(df_full, DURING_WINDOW_2),
            window_average(df_full, POST_WINDOW_2),
            snapshot_at(df_full, 300),
        ]
    return pd.concat(frames)


# %% ------------------------------------------------------------------
# SIMULATION
# ---------------------------------------------------------------------

def run_simulation(params):
    agent_order = list(range(N_AGENTS))
    belief_order = ALL_BELIEFS.copy()
    eps, mu, beta, rho, ext_strength = (
        params["eps"], params["mu"], params["beta"], params["rho"], params["ext_strength"],
    )  # fmt: skip
    np.random.seed(params["seed"])
    agents = init_agents(params["init_w"])
    contacts = init_social_network(params["seed"], params["avg_nbs"])  # re-seeds, see above

    record_metrics(0, agents, contacts, params)
    snapshots = np.copy(agents)

    for t in range(1, T_FINAL + 1):
        pressure = ext_strength if t in PRESSURE_STEPS else 0
        # optionally freeze belief networks once the first pressure event has started
        edges_frozen = params["fixedBNat100"] and t >= PRESSURE_START

        np.random.shuffle(agent_order)
        for n in agent_order:
            my_contacts = contacts[n]
            summed_contact_beliefs = agents[my_contacts][:, FOCAL_COL].sum()
            np.random.shuffle(belief_order)
            update_beliefs(agents[n], pressure, beta, rho, summed_contact_beliefs, belief_order)

            if not edges_frozen:
                if len(my_contacts) > 0:
                    # EALRY VERSION: contact_mean_edges = agents[my_contacts][:, EDGE_COLS].mean(axis=0)
                    contact_mean_edges = agents[my_contacts][:, EDGE_COLS].mean(axis=0)    
                    # contact_cooccurrence = mean_contact_cooccurrence(agents[:][:, BELIEF_COLS])  
                    mu_n = mu
                else:
                    contact_mean_edges, mu_n = 0, 0
                agents[n, EDGE_COLS] = update_edge_weights(agents[n], eps, mu_n, contact_mean_edges)

        agents[:, COL["t"]] = t
        if t in RECORDED_STEPS:
            record_metrics(t, agents, contacts, params)
            snapshots = np.concatenate([snapshots, agents])

    return build_output(snapshots)


def make_filename(params, outdir):
    parts = []
    for k, v in params.items():
        if k in ("seed", "ext_strength"):
            parts.append(f"{k}{v}")
        elif k == "mu":
            parts.append(f"{k}{v:.3f}")
        elif k == "fixedBNat100":
            if v:
                parts.append(k)
        else:
            parts.append(f"{k}{v:.2f}")
    fname = outdir + "sim_" + "_".join(parts)
    fname += "_2events" if TWO_PRESSURE_EVENTS else ""
    fname += f"_lambda{EDGE_DECAY:.4f}" if EDGE_DECAY > 0 else ""
    return fname + ("_detailed" if SAVE_ALL_STEPS else "") + ".csv"


def run_one(job):
    """job = dict(exp_name=str, globals=structural overrides, params=run_simulation params)."""
    configure(**job["globals"])  # first: sets array shapes for THIS job
    params, exp_name = job["params"], job["exp_name"]

    outdir = OUTPUT_DIR + ("detailed/" if SAVE_ALL_STEPS else "") + exp_name + "/"
    os.makedirs(outdir, exist_ok=True)
    fname = make_filename(params, outdir)
    if os.path.exists(fname):  # allows restarting a killed array without redoing work
        return fname

    out = run_simulation(params)
    out["exp_name"] = exp_name
    for k, v in {"N_AGENTS": N_AGENTS, "N_BELIEFS": N_BELIEFS,
                 "ACTIVATION_MEMORY": ACTIVATION_MEMORY, **params}.items():
        out[k] = v
    out.to_csv(fname)
    return fname


# %% ------------------------------------------------------------------
# JOB BUILDING (shared by the baseline script and the sensitivity script)
# ---------------------------------------------------------------------
BASE_PARAMS = dict(avg_nbs=10, beta=3.0, rho=1.0 / 3.0, init_w=0.0, eps=1.0, mu=0.0)

# model variants: (name, overrides on BASE_PARAMS, fixedBNat100)
CONFIGS = [
    ("static_low",  dict(init_w=0.0, eps=0.0), False),   
    ("static_high", dict(init_w=0.6, eps=0.0), False),   
    ("adaptive_until_pressure", dict(), True),
    ("adaptive_throughout",     dict(), False),
]


def build_jobs(experiments, configs, pressures, seeds):
    """experiments: list of (exp_name, {param_or_global: value}) one-at-a-time changes."""
    jobs = []
    for exp_name, change in experiments:
        g = {**BASELINE_GLOBALS, **{k: v for k, v in change.items() if k in BASELINE_GLOBALS}}
        for cfg_name, cfg_over, fixed in configs:
            is_static = cfg_name.startswith("static")
            # static variants define their own init_w and eps=0 -> sweeping these is meaningless
            if is_static and ("init_w" in change or "eps" in change or "mu" in change):
                continue
            p = {**BASE_PARAMS, **cfg_over,
                 **{k: v for k, v in change.items() if k not in BASELINE_GLOBALS}}
            for s in pressures:
                for seed in seeds:
                    jobs.append(dict(
                        exp_name=f"{exp_name}/{cfg_name}",
                        globals=g,
                        params=dict(**p, fixedBNat100=fixed, ext_strength=s, seed=seed),
                    ))
    return jobs


def run_jobs(jobs):
    """Runs jobs in parallel; slices them if running as a SLURM array."""
    task_id = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
    task_min = int(os.environ.get("SLURM_ARRAY_TASK_MIN", task_id))
    n_tasks = int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1))
    jobs = jobs[(task_id - task_min) % n_tasks :: n_tasks]
    n_jobs = int(os.environ.get("SLURM_CPUS_PER_TASK", max(1, multiprocessing.cpu_count() - 1)))
    print(f"array task {task_id}/{n_tasks}: {len(jobs)} sims on {n_jobs} workers")
    Parallel(n_jobs=n_jobs)(delayed(run_one)(j) for j in jobs)


# %% ------------------------------------------------------------------
# MAIN: baseline only
# ---------------------------------------------------------------------
if __name__ == "__main__":
    PRESSURES = [0, 1, 2, 4, 8, 16]
    SEEDS = list(range(100))
    run_jobs(build_jobs([("baseline", {})], CONFIGS, PRESSURES, SEEDS))
    

# %%
