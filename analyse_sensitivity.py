# %%
import importlib
import os
import string
from functools import lru_cache

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

import ANBmodel as anb

importlib.reload(anb)
import ANBmodel_sensitivity as S  # SWEEPS, PRESSURES, SEEDS: single source of truth
importlib.reload(S)
import analyse_consts as C

importlib.reload(C)
os.makedirs("figs", exist_ok=True)

# %% ------------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------------
PRESSURE = 4
assert PRESSURE in S.PRESSURES, f"s={PRESSURE} not simulated (S.PRESSURES={S.PRESSURES})"
SEEDS = S.SEEDS

# columns: the four model variants, in the order of Fig. 3
CONFIG_NAMES = [name for name, _, _ in anb.CONFIGS]
TITLES = {name: C.namesTex[(w, e, 0.0, fixed)] for (w, e, fixed), name in C.EXPNAME.items()}

# rows: one per sweep (order = order in the figure)
ROW_LABELS = {
    "N_BELIEFS": r"nr of beliefs $\boldsymbol{M}$",
    "N_AGENTS": r"nr of agents $\boldsymbol{N}$" + "\n" + r"(with const. avg." + "\n" + r"nr of contacts)",
    "beta": r"attention to" + "\n" + r"dissonance $\boldsymbol{\beta}$",
    "avg_nbs": r"average nr of" + "\n" + r"social contacts",
    "ACTIVATION_MEMORY": r"activation" + "\n" + r"memory $\boldsymbol{\tau}$",
    "eps": r"internal" + "\n" + r"adaptation" + "\n" + r"rate $\boldsymbol{\epsilon}$",
    "init_w": r"initial edge" + "\n" + r"weight $\boldsymbol{\omega_0}$",
}
unknown = set(S.SWEEPS) - set(ROW_LABELS)
if unknown:
    raise ValueError(f"No row label for sweep(s) {unknown}: add them to ROW_LABELS")
ROWS = [k for k in ROW_LABELS if k in S.SWEEPS]

# values shown on the x axis of each row: swept values + the baseline value
BASE_VALUES = {**anb.BASELINE_GLOBALS, **anb.BASE_PARAMS}
LEVELS = {k: sorted(set(S.SWEEPS[k]) | {BASE_VALUES[k]}) for k in ROWS}

# static variants have a fixed init_w / eps -> build_jobs does not sweep these for them
STATIC_SKIPS = ("init_w", "eps")


# %% ------------------------------------------------------------------
# LOAD DATA
# ---------------------------------------------------------------------
def job_path(job):
    """Same path logic as ANBmodel.run_one."""
    outdir = anb.OUTPUT_DIR + ("detailed/" if anb.SAVE_ALL_STEPS else "") + job["exp_name"] + "/"
    return anb.make_filename(job["params"], outdir)


@lru_cache(maxsize=None)  # the baseline files are shared by all rows
def response_counts(path):
    """Nr of agents per response type (classified from the 'before' window, t=95.5)."""
    df = pd.read_csv(path, usecols=["t"] + C.response_cols)
    return df.loc[df.t == 95.5, C.response_cols].astype(float).sum().to_dict()


rows = []
for key in ROWS:
    for v in LEVELS[key]:
        is_base = v == BASE_VALUES[key]
        experiment = ("baseline", {}) if is_base else (f"{key}={v}", {key: v})
        for job in anb.build_jobs([experiment], anb.CONFIGS, [PRESSURE], SEEDS):
            cfg = job["exp_name"].split("/")[1]
            if key in STATIC_SKIPS and cfg.startswith("static"):
                continue
            rows.append(
                dict(
                    sweep=key,
                    value=v,
                    label=f"{v:g}",
                    config=cfg,
                    seed=job["params"]["seed"],
                    **response_counts(job_path(job)),
                )
            )
res = pd.DataFrame(rows)

# relative response frequencies among agents with x_foc<0 before the pressure
# (same normalisation as Fig. 3)
RESP = ["compliant", "resilient", "resistant"]
FOUR = RESP + ["latecompliant"]
rel = res[FOUR].div(res[FOUR].sum(axis=1), axis=0)[RESP]
long = (
    pd.concat([res[["sweep", "label", "config", "seed"]], rel], axis=1)
    .melt(
        id_vars=["sweep", "label", "config", "seed"],
        value_vars=RESP,
        var_name="response",
        value_name="share",
    )
    .dropna(subset=["share"])
)

# %% ------------------------------------------------------------------
# PLOT
# ---------------------------------------------------------------------
n_rows, n_cols = len(ROWS), len(CONFIG_NAMES)
fig, axs = plt.subplots(
    n_rows, n_cols, sharex=False, sharey=True, figsize=(18 / 2.54, 18 / 2.54), squeeze=False
)
present = set(zip(res.sweep, res.config))
letters = iter(string.ascii_uppercase)

for r, key in enumerate(ROWS):
    labels = [f"{v:g}" for v in LEVELS[key]]
    base_label = f"{BASE_VALUES[key]:g}"
    visible = [c for c, cfg in enumerate(CONFIG_NAMES) if (key, cfg) in present]

    for c, cfg in enumerate(CONFIG_NAMES):
        ax = axs[r, c]
        if c not in visible:
            ax.axis("off")
            continue

        sub = long.query("sweep == @key and config == @cfg")
        common = dict(
            x="label",
            y="share",
            hue="response",
            order=labels,
            hue_order=RESP,
            palette=C.cmapType,
            dodge=True,
            legend=False,
            ax=ax,
        )
        # every simulation (small dots) ...
        sns.stripplot(data=sub, jitter=True, size=2, alpha=0.4, **common)
        # ... and the median over simulations (squares)
        med = sub.groupby(["response", "label"], as_index=False)["share"].median()
        sns.stripplot(data=med, jitter=False, size=4, alpha=0.8, marker="s", **common)
        for coll in ax.collections:
            coll.set_clip_on(False)

        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=C.smallfs)
        for tick, tickval in zip(ax.get_xticklabels(), ax.get_xticks()):  # baseline value in bold
            if tick.get_text() == base_label:
                tick.set_fontweight("bold")
                ax.fill_between([tickval-0.45, tickval+0.45], [-0.05]*2, [1.05]*2, color="gainsboro", zorder=-1)
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_ylim(-0.05, 1.05)
        ax.set_yticks([0.0, 0.5, 1.0])
        ax.set_yticklabels([rf"${int(x * 100)}\,\%$" for x in [0, 0.5, 1.0]])

        if c == visible[0]:  # y tick labels on the first visible column of each row
            ax.tick_params(axis="y", which="both", left=True, labelleft=True)
        if c == visible[-1]:  # row label (= swept parameter) on the right
            ax.text(
                1.02,
                0.5,
                ROW_LABELS[key],
                va="center",
                ha="left",
                transform=ax.transAxes,
                fontsize=C.smallfs,
                fontdict={"weight": "bold"},
            )
        if r == 0:
            ax.set_title(TITLES[cfg], fontsize=C.smallfs, pad=0)
        ax.text(
            0,
            1.01,
            next(letters),
            fontsize=C.bigfs,
            fontdict={"weight": "bold"},
            va="bottom",
            ha="left",
            transform=ax.transAxes,
        )

axs[n_rows // 2 - 1, 0].set_ylabel("response frequency", fontsize=C.bigfs, va="center")

filename = "figs/AppendixFig_ofat"
print(filename)
fig.subplots_adjust(hspace=0.6, wspace=0.05, top=0.91, left=0.08, right=0.83, bottom=0.05)
plt.savefig(filename + ".png", dpi=600)
plt.savefig(filename + ".pdf")
# %%