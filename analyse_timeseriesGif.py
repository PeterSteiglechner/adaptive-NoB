# %%
import importlib
import os
import string

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import patches
from PIL import Image

import analyse_consts as C

importlib.reload(C)

# %% ------------------------------------------------------------------
# SETTINGS: which simulation / which agents
# ---------------------------------------------------------------------
init_w, eps, mu, fixedBNat100 = 0.0, 1.0, 0.0, False  # = adaptive_throughout
seed = 1
s = 4  # external pressure
T0, T_FINAL = 0, 200
FRAMES_DIR = "figs/gif"
os.makedirs(FRAMES_DIR, exist_ok=True)

# one example agent per response type for seed=1, s=4 (same agents as in Fig. 3)
EXAMPLES = dict(zip(["resistant", "resilient", "compliant"], C.EXAMPLEAGENTS_SEED1))
GIF_ORDER = ["resistant", "compliant", "resilient"]
LAYOUT_SEED = {}  # optional: seed of the spring layout per agent, e.g. {34: 7}

# %% ------------------------------------------------------------------
# DATA
# ---------------------------------------------------------------------
folder = "simOut/detailed/baseline/" + C.EXPNAME[(init_w, eps, fixedBNat100)]
df = pd.read_csv(
    f"{folder}/sim_avg_nbs10.00_beta3.00_rho0.33_init_w{init_w:.2f}_eps{eps:.2f}_mu{mu:.3f}"
    f"_{'fixedBNat100_' if fixedBNat100 else ''}ext_strength{s}_seed{seed}_detailed.csv"
)

# the example ids are only valid for seed=1, s=4: check they have the expected response
final = df.loc[df.t == T_FINAL].set_index("id")
for response, ag in EXAMPLES.items():
    if final.loc[ag, response] != 1:
        print(f"WARNING: agent {ag} is not '{response}' in this simulation (seed={seed}, s={s})")

# focal belief of every agent over time (rows: t, columns: agent id)
beliefs = df.pivot_table(index="t", columns="id", values=str(C.focal))


# %% ------------------------------------------------------------------
# PLOTTING
# ---------------------------------------------------------------------
def plot_BN_ax(
    ag_b,
    ag_e,
    ax,
    t,
    intStart=100,
    intEnd=150,
    scaleE=1,
    scaleN=100,
    highlightfocal=True,
    layout="spring",
    seed=1,
    k=1.25,
):
    G = nx.complete_graph(len(C.belief_dimensions))
    nx.set_edge_attributes(G, dict(zip(C.edgelist, ag_e.values)), name="weight")

    widths = [scaleE * G.edges[e]["weight"] for e in C.edgelist]
    edge_colors = [C.cmapE(C.normE(G.edges[e]["weight"])) for e in C.edgelist]
    amin, amax = (0.5, 0.95)
    alphas = [
        np.clip(amin + (amax - amin) * np.abs(G.edges[e]["weight"]) / 5, 0, 1)
        for e in C.edgelist
    ]
    if layout == "circle":
        pos = nx.circular_layout(G)
    else:
        pos = nx.spring_layout(G, weight="weight", seed=seed, k=k)
    nx.draw_networkx_edges(
        G=G,
        pos=pos,
        edge_color=edge_colors,
        width=widths,
        alpha=alphas,
        edgelist=C.edgelist,
        ax=ax,
    )
    node_colors = [C.cmapN(C.normN(ag_b[dim])) for dim in C.belief_columns]
    nx.draw_networkx_nodes(
        G=G,
        pos=pos,
        nodelist=C.belief_dimensions,
        node_color=node_colors,
        node_size=scaleN,
        ax=ax,
    )
    nodelistMod = [int(dim) for dim in C.belief_columns if abs(ag_b[dim]).values < 0.7]
    nodelistEx = [int(dim) for dim in C.belief_columns if abs(ag_b[dim]).values >= 0.7]
    nodelabelsMod = [dim if not dim == C.focal else r"foc" for dim in nodelistMod]
    nodelabelsEx = [dim if not dim == C.focal else r"foc" for dim in nodelistEx]
    nx.draw_networkx_labels(
        G=G,
        pos=pos,
        labels=dict(zip(nodelistEx, nodelabelsEx)),
        font_size=7,
        font_color="whitesmoke",
        ax=ax,
    )
    nx.draw_networkx_labels(
        G=G,
        pos=pos,
        labels=dict(zip(nodelistMod, nodelabelsMod)),
        font_size=7,
        font_color="k",
        ax=ax,
    )
    if highlightfocal:
        ax.plot(
            pos[C.focal][0],
            pos[C.focal][1],
            marker="o",
            ms=12,
            markerfacecolor="None",
            markeredgecolor="gold",
            markeredgewidth=4,
            zorder=-1,
        )
    if intStart is not None and intStart < t <= intEnd:
        ax.text(
            0.5,
            1,
            "pressure",
            va="top",
            ha="center",
            transform=ax.transAxes,
            color="orange",
        )
    ax.axis(False)
    ax.set_facecolor((0, 0, 0, 0))
    y0, yh = ax.get_ylim()
    ax.set_ylim(y0 * 1.1, yh * 1.1)
    x0, xh = ax.get_xlim()
    ax.set_xlim(x0 * 1.1, xh * 1.1)
    return ax


def make_frame(T, ag, col, outfile):
    """One GIF frame: focal-belief time series up to T + belief network of `ag` at T0 and T."""
    fig, axs = plt.subplot_mosaic(
        [
            ["t", "hist", ".", f"a{T0}", ".", f"a{T}"],
            [".", ".", ".", f"a{T0}", ".", f"a{T}"],
        ],
        width_ratios=[0.45, 0.1, 0.04, 0.2, 0.06, 0.2],
        height_ratios=[1.6, 0.3],
        figsize=(16 / 2.54, 6 / 2.54),
    )
    ax_t, ax_hist = axs["t"], axs["hist"]

    # --- A: focal beliefs of all agents up to T, example agent highlighted
    past = beliefs.loc[beliefs.index <= T]
    for a in past.columns:
        g = 0.8 - 0.5 * a / past.shape[1]
        ax_t.plot(past.index, past[a], lw=0.4, alpha=0.2, color=(g, g, g, 1))
    ax_t.plot(past.index, past[ag], lw=3, color=col, clip_on=False)
    ax_t.set_xlabel("time $t$")
    ax_t.set_ylabel(r"focal belief $x_\mathrm{foc}$", va="center")
    ax_t.set_xlim(0, T_FINAL)
    ax_t.set_ylim(-1.0, 1.0)
    ax_t.set_yticks([-1, 0, 1])
    if s > 0:
        ax_t.fill_between(
            [100, 150],
            [-1] * 2,
            [1] * 2,
            color="red",
            alpha=C.EXTERNALPRESSURE_SATURATION[s],
            zorder=-1,
            lw=0,
        )

    # --- histogram of the focal belief at time T
    ax_hist.sharey(ax_t)
    sns.histplot(
        pd.DataFrame({"x": beliefs.loc[T].values}),
        y="x",
        bins=np.linspace(-1.001, 1.001, 21),
        orientation="horizontal",
        color="grey",
        edgecolor="black",
        ax=ax_hist,
    )
    for patch in ax_hist.patches:
        y = patch.get_y() + patch.get_height() / 2
        patch.set_facecolor(C.cmapN(C.normN(y)))
    ax_hist.set_ylabel("")
    ax_hist.grid(False)
    ax_hist.axis("off")
    ax_hist.text(
        0.5,
        0.5,
        "focal belief distribution\n" + rf"at $t={T}$",
        ha="center",
        va="center",
        rotation=270,
        fontsize=C.smallfs,
        transform=ax_hist.transAxes,
    )

    # --- B: belief network of the example agent at T0 and T
    for t in [T0, T]:
        ag_b_t = df.query(f"id=={ag} & t=={t}")[C.belief_columns]
        ag_e_t = df.loc[(df.t == t) & (df.id == ag), C.edges_columns].iloc[0]
        plot_BN_ax(
            ag_b_t,
            ag_e_t,
            axs[f"a{t}"],
            t,
            intStart=100,
            intEnd=150,
            scaleN=80,
            scaleE=1.4,
            highlightfocal=True,
            layout="spring" if eps > 0 and t > 0 else "circle",
            seed=LAYOUT_SEED.get(ag, 1),
        )

    arrow = patches.ConnectionPatch(
        (1.1, 0.5),
        (0, 0.5),
        coordsA=axs[f"a{T0}"].transAxes,
        coordsB=axs[f"a{T}"].transAxes,
        color="black",
        arrowstyle="-|>",
        mutation_scale=10,
        linewidth=1,
    )
    fig.patches.append(arrow)
    for t in [T0, T]:
        axs[f"a{t}"].text(
            1.07,
            0.02,
            rf"$t={t}$",
            ha="right",
            va="bottom",
            transform=axs[f"a{t}"].transAxes,
            fontsize=C.smallfs,
            rotation=40,
        )

    fig.subplots_adjust(
        wspace=0.05, hspace=0.05, top=0.91, bottom=0.02, left=0.07, right=0.99
    )

    fig.text(
        0.77,
        0.93,
        f"agent {ag}",
        fontdict={
            "fontsize": C.smallfs,
            "color": "white",
            "bbox": dict(boxstyle="round", facecolor=col, edgecolor=col, alpha=1),
        },
    )
    for n, ax in enumerate([ax_t, axs[f"a{T0}"]]):
        ax.text(
            -0.12 if n == 0 else 0,
            0.975,
            string.ascii_uppercase[n],
            fontsize=C.hugefs,
            fontdict={"weight": "bold"},
            va="top",
            ha="left",
            transform=ax.transAxes,
        )
    for nn, n in enumerate([-1, 1]):
        axs[f"a{T0}"].text(
            -0.2,
            0.0 + 0.11 * nn,
            r"$\omega_{ij}>0$" if n == 1 else r"$\omega_{ij}<0$",
            ha="left",
            va="bottom",
            fontsize=C.smallfs,
            transform=axs[f"a{T0}"].transAxes,
            color=C.cmapE(C.normE(n)),
        )
    ax_t.set_title(
        f"example simulation with {C.namesTex[(init_w, eps, mu, fixedBNat100)]} belief networks",
        fontsize=C.smallfs,
    )
    fig.savefig(outfile, dpi=300)
    plt.close(fig)


# %% ------------------------------------------------------------------
# RENDER FRAMES + ASSEMBLE GIFS
# ---------------------------------------------------------------------
for response in GIF_ORDER:
    ag, col = EXAMPLES[response], C.cmapType[response]
    tag = f"fig2_{C.names[(init_w, eps, mu, fixedBNat100)]}_ag{ag}"

    for T in range(1, T_FINAL + 1):
        make_frame(T, ag, col, f"{FRAMES_DIR}/{tag}_t{T}.png")

    images = [Image.open(f"{FRAMES_DIR}/{tag}_t{T}.png") for T in range(1, T_FINAL + 1)]
    images += [images[-1]] * 9  # hold the last frame
    gifname = f"{FRAMES_DIR}/{tag}.gif"
    images[0].save(
        gifname,
        save_all=True,
        append_images=images[1:],
        optimize=True,
        duration=50,
        loop=0,
    )
    print(gifname)
# %%