# %%
import importlib
import os
import string
from itertools import combinations
import matplotlib as mpl
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.spatial.distance import pdist
from scipy.stats import kurtosis

from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics import silhouette_score
import ANBmodel as anb
import ANBmodel_sensitivity as S  # MUS, PRESSURES, SEEDS, adaptive_only
anb.SAVE_ALL_STEPS = False
import analyse_consts as C

importlib.reload(S)
importlib.reload(C)
S.MUS = [mu for mu in S.MUS if mu<=0.2]
os.makedirs("figs", exist_ok=True)

def add_bracket_with_tick(fig, axs_list, mu_ax, mu_x, color="black"):
    fig.canvas.draw()  # needed to get correct positions

    def bot_center(ax):
        bb = ax.get_position()
        return bb.x0 + bb.width / 2, bb.y0

    points = [bot_center(ax) for ax in axs_list]
    xs = [p[0] for p in points]
    y_bot = points[0][1]  # all same row
    gap = -0.0  # small gap below axes
    brace_y = y_bot - gap
    tr = fig.transFigure
    x_arr = np.linspace(
        xs[0] - 0.2 * (xs[1] - xs[0]), xs[-1] + 0.2 * (xs[1] - xs[0]), 300
    )
    y_arr = brace_y - 0.02 * np.sin(np.pi * (x_arr - xs[0]) / (xs[-1] - xs[0]))
    fig.add_artist(
        plt.Line2D(
            x_arr,
            y_arr - gap,
            transform=tr,
            color=color,
            lw=0.8,
            linestyle="--",
            clip_on=False,
        )
    )
    x_mid = (xs[0] + xs[-1]) / 2
    mu_bb = mu_ax.get_position()
    mu_xlim = mu_ax.get_xlim()
    mu_fig_x = mu_bb.x0 + (mu_x - mu_xlim[0]) / (mu_xlim[1] - mu_xlim[0]) * mu_bb.width

    fig.add_artist(
        plt.Line2D(
            [x_mid, mu_fig_x],
            [brace_y - gap - 0.02, mu_bb.y1],
            transform=tr,
            color=color,
            lw=0.8,
            clip_on=False,
            linestyle="--",
        )
    )
    
    
# %% ------------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------------
PRESSURE = 4
assert PRESSURE in S.PRESSURES, f"s={PRESSURE} not simulated (S.PRESSURES={S.PRESSURES})"
SEEDS = S.SEEDS
SEED_EXAMPLE = 99  # simulation used for the example networks / edge-weight distributions
assert SEED_EXAMPLE in SEEDS, f"seed {SEED_EXAMPLE} not in S.SEEDS={SEEDS}"
MUS = [0.0] + list(S.MUS)  # mu=0 is the baseline run (adaptive_throughout)

init_w, eps = anb.BASE_PARAMS["init_w"], anb.BASE_PARAMS["eps"]
s = PRESSURE
fixedBNat100 = False


# %% ------------------------------------------------------------------
# FILE LOOKUP (built with the model's own job logic, so names cannot drift)
# ---------------------------------------------------------------------
def mu_job(mu, seed):
    experiment = ("baseline", {}) if mu == 0 else (f"mu={mu}", {"mu": mu})
    (job,) = anb.build_jobs([experiment], S.adaptive_only, [PRESSURE], [seed])
    return job


def job_path(job, detail):
    outdir = anb.OUTPUT_DIR + ("detailed/" if detail else "") + job["exp_name"] + "/"
    fname = anb.make_filename(job["params"], outdir)
    if detail: 
        fname = fname.replace(".csv", "_detailed.csv")
    return fname


def sim_path(mu, seed, detail=False):
    return job_path(mu_job(mu, seed), detail)



# %% ------------------------------------------------------------------
# LOAD DATA
# ---------------------------------------------------------------------
meta_cols = ["t", "id"]
res, metrics_list = [], []

for mu in MUS:
    print("mu =", mu)
    for seed in SEEDS:
        df = pd.read_csv(sim_path(mu, seed, detail=False))

        # distances between belief networks (edge weights at t=100)
        W = df.loc[df.t == 100, C.edges_columns].values
        Wfoc = df.loc[df.t == 100, [c for e,c in zip(C.edgelist, C.edges_columns) if C.focal in e]].values
        nr_neg_edges = np.sum(W < 0)
        norms = np.linalg.norm(W, axis=1, keepdims=True)
        W_normed = W / np.maximum(norms, 1e-12)
        sim_matrix = W_normed @ W_normed.T
        iu, ju = np.triu_indices(anb.N_AGENTS, k=1)
        cosines = sim_matrix[iu, ju]        
        mean_cosine = np.mean(cosines)
        normsFoc = np.linalg.norm(Wfoc, axis=1, keepdims=True)
        Wfoc_normed = Wfoc / np.maximum(normsFoc, 1e-12)
        sim_matrix_foc = Wfoc_normed @ Wfoc_normed.T
        cosines_foc = sim_matrix_foc[iu, ju]        
        mean_cosine_foc = np.mean(cosines_foc)
        sd_cosine = np.std(cosines)
        dists = pdist(W, metric="euclidean")  # pairwise L2 dists of the agents' BNs
        groupishness = 0 if eps == 0 else dists.var() / dists.mean()
        varPdist = dists.std()
        distsFoc = pdist(Wfoc, metric="euclidean")  # pairwise L2 dists of the agents' BNs
        varPdistfoc = distsFoc.std()
        meanPdist = dists.mean()
        k = -kurtosis(dists)

        # metrics + response type of each agent, from the 'before' window (t=95.5)
        at = df.loc[df.t == 95.5]
        vals = at[meta_cols + C.METRIC_NAMES].copy()
        vals["response"] = None
        for col in C.response_cols:
            vals.loc[at[col] == 1, "response"] = col
        metrics_list.append(vals.assign(init_w=init_w, eps=eps, mu=mu, s=s, seed=seed))

        res.append(
            [seed, init_w, eps, mu, s, fixedBNat100, f"eps{eps}_mu{mu}"]
            + at[C.response_cols].astype(float).sum().to_list()
            + [groupishness, meanPdist, varPdist, varPdistfoc, k, nr_neg_edges, mean_cosine, mean_cosine_foc, sd_cosine]
            + [np.abs(W).mean()]
        )

metrics = pd.concat(metrics_list)
res = pd.DataFrame(
    res,
    columns=["seed", "init_w", "eps", "mu", "s_ext", "fixedBNat100", "name"]
    + C.response_cols
    + [
        "groupishness",
        "meanPdist",
        "varPdist",
        "varPdistfoc",
        "kurtosis",
        "nr_negative_edges", 
        "mean_cosine", 
        "mean_cosine_foc", 
        "sd_cosine",
        "mean_abs_edges",
    ],
)
negcols = C.negcols
relres = res[negcols].div(res[negcols].sum(axis=1), axis=0)
for c in [
    "eps",
    "mu",
    "init_w",
    "s_ext",
    "fixedBNat100",
    "seed",
    "groupishness",
    "nr_negative_edges",
]:
    relres[c] = res[c]

# %% ------------------------------------------------------------------
# APPENDIX FIG: edge-weight distributions for three values of mu
# ---------------------------------------------------------------------
fig, axs = plt.subplots(3, 1, sharex=True, sharey=False, figsize=(12 / 2.54, 6 / 2.54))
for row, mu in enumerate([0.0, 0.005, 0.2]):
    df = pd.read_csv(sim_path(mu, SEED_EXAMPLE, detail=False)).query("t==100")
    sns.kdeplot(
            df[C.edges_columns] , #[c for c in C.edges_columns if c[1]=="0"]],
            legend=False,
            ax=axs[row],
            alpha=0.4,
            cut=0,
            palette="gist_rainbow"
        )
    axs[row].set_title(
        rf"$\mu={mu}$",
        x=0.99,
        ha="right",
        y=0.8,
        va="top",
    )
    axs[row].set_xlabel(r"edge weights $\omega_{mn}$ at $t=100$")
    axs[row].yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.2f"))
    axs[row].set_ylabel(r"Density" if row == 1 else "")
    axs[row].set_yticks([])
    axs[row].vlines(
        init_w, 0, axs[row].get_ylim()[1], color="grey", zorder=-1, linestyles="--"
    )
    axs[row].set_xlim(-1.04, 1.04)
axs[-1].text(
    0.02,
    0.95,
    r"color = pair of beliefs $(m,n)$",
    fontsize=C.smallfs,
    va="top",
    ha="left",
    transform=axs[-1].transAxes,
)
fig.subplots_adjust(bottom=0.18, left=0.05, right=0.97, top=0.97)
plt.savefig("figs/AppendixFig_edgeweight_distributions.png", dpi=600)
plt.savefig("figs/AppendixFig_edgeweight_distributions.pdf")

# %% ------------------------------------------------------------------
# MAIN FIG: social adaptation
# ---------------------------------------------------------------------
fig, axs = plt.subplot_mosaic(
    [
        [f"a{i}" for i in range(4)] + ["."] + [f"b{i}" for i in range(4)],
        [f"a{i}" for i in range(4, 8)] + ["."] + [f"b{i}" for i in range(4, 8)],
        [".."] * 9,
        ["metric"] * 9,
        ["mu"] * 9,
    ],
    height_ratios=[1, 1, 0.001, 1.8, 1.8],
    width_ratios= [1] * 4 + [0.6] + [1]*4,
    figsize=(16 / 2.54, 9 / 2.54),
)

G0 = nx.complete_graph(len(C.belief_dimensions))
pos0 = nx.circular_layout(G0)

mus_networks = [0.005, 0.2]
np.random.seed(42)

# ── Example belief networks ────────────────────────────────────────────────────
net_df = { 
    mu: pd.read_csv(sim_path(mu, SEED_EXAMPLE, detail=False)).query("t == 100").set_index("id")
    for mu in mus_networks
}
# closest_ags={}
# for mu in mus_networks:
#     dist = squareform(pdist(net_df[mu].loc[:, C.edges_columns], metric="minkowski", p=1))
#     best_subset = None
#     best_cost = np.inf
#     for seed in range(100):
#         subset = list(np.argsort(dist[seed])[:8])
#         cost = dist[np.ix_(subset, subset)].sum()
#         # Local search: swap members in/out if it lowers total pairwise distance
#         improved = True
#         while improved:
#             improved = False
#             for i in range(8):
#                 for candidate in range(100):
#                     if candidate in subset:
#                         continue
#                     trial = subset[:i] + [candidate] + subset[i+1:]
#                     trial_cost = dist[np.ix_(trial, trial)].sum()
#                     if trial_cost < cost - 1e-12:
#                         subset = trial
#                         cost = trial_cost
#                         improved = True
                        
#         if cost < best_cost:
#             best_cost = cost
#             best_subset = sorted(subset)
#     closest_ags[mu]= best_subset
mus = MUS
relResLong = relres.melt(
    id_vars=["eps", "mu"], value_vars=negcols, value_name="count", var_name="response"
)

# social_network_example = anb.init_social_network(SEED_EXAMPLE,anb.BASE_PARAMS["avg_nbs"])
# G = nx.from_dict_of_lists({i: n for i,n in enumerate(social_network_example)})

    # agent_id = np.random.randint(anb.BASELINE_GLOBALS["N_AGENTS"])
for i, agent_id in enumerate(np.random.choice(range(anb.N_AGENTS), 8)):
    for mu, letter in zip(mus_networks, ["a", "b"]):
        ax = axs[letter + str(i)]
        # ax.axis("off")
        ax.set_frame_on(False)
        ax.set_xticks([])
        ax.set_yticks([])

        edges = net_df[mu].loc[agent_id, C.edges_columns]
        G = nx.complete_graph(len(C.belief_dimensions))
        nx.set_edge_attributes(G, dict(zip(C.edgelist, edges.values)), name="weight")

        edge_colors = [C.cmapE(C.normE(G.edges[e]["weight"])) for e in C.edgelist]
        widths = [min(5, 0.8 * G.edges[e]["weight"]) for e in C.edgelist]
        pos =pos0# nx.spring_layout(G, k=1)
        nx.draw_networkx_edges(
            G=G,
            # pos=pos0,
            pos = pos,
            edgelist=C.edgelist,
            edge_color=edge_colors,
            width=widths,
            ax=ax,
        )
        nx.draw_networkx_nodes(G=G, pos=pos, node_color="grey", node_size=1, ax=ax)

        # Highlight focal node
        ax.plot(
            *pos[C.focal],
            marker="o",
            ms=3,
            markerfacecolor="None",
            markeredgecolor="k",
            markeredgewidth=1,
            zorder=-1,
        )

# ── Metric line plot ───────────────────────────────────────────────────────────
ax_metric = axs["metric"]
plt.setp(ax_metric.get_xticklabels(), visible=False)
ax_metric.sharex(axs["mu"])

res2 = res.loc[res.eps == eps].copy()
res2["mu"] = pd.Categorical(res2["mu"], categories=mus, ordered=True)
res2["mu_idx"] = res2["mu"].cat.codes
for k in ["meanPdist", "groupishness", "kurtosis", "varPdist", "varPdistfoc", "mean_cosine", "sd_cosine"]:
    res2[k+"_z"] = (res2[k] - res2[k].mean()) / res2[k].std()
    res2[k+"_rel"] = (res2[k] / res2.loc[res2.mu==0, k].mean())
sns.lineplot(
    res2,
    x="mu_idx",
    y="meanPdist_rel",
    color="#2E7D32",
    marker="o",
    errorbar = "sd",
    ax=ax_metric,
    label="avg. between-agent BN distance",
    err_kws={"alpha": 0.1},
)
# sns.lineplot(
#     res2,
#     x="mu_idx",
#     y="mean_cosine",
#     color="#6D4C41",
#     marker="o",
#     errorbar="sd",
#     ax=ax_metric,
#     label="avg. between-agent BN cosine sim",
#     err_kws={"alpha": 0.1},
# )

selected_metrics = ["connectedness_foc", "triBalance_foc"]

metricsByMu = (
    metrics.loc[
        (metrics.eps == eps) & (metrics.init_w == init_w) & (metrics.s == s),
        ["mu"] + C.METRIC_NAMES + ["seed", "id"],
    ]
    .assign(mu=lambda d: pd.Categorical(d["mu"], categories=mus, ordered=True))
    .melt(id_vars=["mu"], value_vars=C.METRIC_NAMES, var_name="metric", value_name="value")
)
metricsByMu["mu"] = pd.Categorical(metricsByMu["mu"], categories=mus, ordered=True)

df_plot = metricsByMu[metricsByMu["metric"].isin(selected_metrics)].copy()
df_plot["value_z"] = df_plot.groupby("metric")["value"].transform(
    lambda x: (x - x.mean()) / x.std()
)
df_plot["mu_idx"] = df_plot["mu"].cat.codes

for met, col in zip(selected_metrics, ['#EF6C00', '#00838F']): 
    df_plot.loc[df_plot.metric==met, "value_rel"] =  df_plot.loc[df_plot.metric==met, "value"] / df_plot.loc[(df_plot.metric==met)& (df_plot.mu==0)]["value"].mean()

    sns.lineplot(
        data=df_plot[df_plot["metric"] == met],
        x="mu_idx",
        y="value_rel",
        marker="o",
        errorbar="sd",
        ax=ax_metric,
        label=C.metric2titleVerb[met],
        color=col,
        err_kws={"alpha": 0.1},
    )

ax_metric.legend(loc="upper right", ncols=3)
ax_metric.set_ylim(0, 1.5)
ax_metric.axhline(1,color='grey')
# ax_metric.set_yticks([-2, -1, 0, 1, 2])
ax_metric.set_ylabel("metric value\n")
ax_metric.text(
    0.01,  # adjust horizontally to line up with your y-label
    0.25,   # adjust vertically just below the centered y-label
    r"relative to metric value with $\mu=0$",
    transform=ax_metric.transAxes,
    fontsize=C.smallfs,
    ha="left",
    va="top",
)
ax_metric.set_yticks([0,0.5,1,1.5])
ax_metric.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.1f"))

# ── Response frequency box/strip plot ─────────────────────────────────────────
ax_mu = axs["mu"]

relResLong_filtered = relResLong.loc[relResLong.eps == eps].copy()
relResLong_filtered["mu"] = pd.Categorical(
    relResLong_filtered["mu"], categories=mus, ordered=True
)

sns.boxplot(
    relResLong_filtered,
    x="mu",
    y="count",
    hue="response",
    palette=C.cmapType,
    fliersize=0,
    fill=True,
    linewidth=0.0,
    whis=0,
    ax=ax_mu,
)
sns.stripplot(
    relResLong_filtered,
    x="mu",
    y="count",
    hue="response",
    palette=C.cmapType,
    dodge=True,
    size=1.5,
    edgecolor="white",
    linewidth=0.2,
    legend=False,
    ax=ax_mu,
)

ax_mu.get_legend().set_title("")
ax_mu.get_legend().set_loc("center right")
ax_mu.set_ylabel("response\nfrequency")
ax_mu.set_xlabel(r"social adaptation $\mu$ (log-scale)")
ax_mu.set_xticks(range(len(mus)))
ax_mu.set_xticklabels([f"{m:g}" for m in mus])
ax_mu.set_ylim(-0.08, 1.08)
ax_mu.set_xlim(-0.5, len(mus) - 0.5)
ax_mu.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(xmax=1))
# alternating background stripes (every second mu value)
ylimMetlo, ylimMethi = ax_metric.get_ylim()
for i in range(1, len(mus), 2):
    ax_mu.fill_between(
        [i - 0.5, i + 0.5], [-0.08, -0.08], [1.08, 1.08], color="gainsboro", zorder=-1
    )
    ax_metric.fill_between([i - 0.5, i + 0.5], [ylimMetlo]*2, [ylimMethi]*2, color="gainsboro", zorder=-1)

# ── Bracket annotations ────────────────────────────────────────────────────────
axs[".."].axis("off")

fig.subplots_adjust(left=0.13, bottom=0.12, top=0.99, right=0.99)

add_bracket_with_tick(
    fig,
    [axs[f"a{i}"] for i in range(4, 8)],
    ax_metric,
    mu_x=mus.index(mus_networks[0]),
    color="darkgrey",
)
add_bracket_with_tick(
    fig,
    [axs[f"b{i}"] for i in range(4, 8)],
    ax_metric,
    mu_x=mus.index(mus_networks[1]),
    color="darkgrey",
)

# ── Figure text labels ─────────────────────────────────────────────────────────
axs["a0"].set_ylabel(
    "example\nbelief networks\n\n",fontsize=C.bigfs, y=-0.05
)

# fig.text(
#     0.02,
#     0.84,
#     "example\nbelief networks",
#     fontdict={"size": C.bigfs, "weight": "normal"},
#     transform=fig.transFigure,
#     ha="left",
#     va="center",
#     rotation=90,
# )
fig.text(
    0.2,
    0.84,
    rf"with $\mu={mus_networks[0]}$",
    fontdict={"size": C.bigfs, "weight": "normal"},
    transform=fig.transFigure,
    ha="center",
    va="center",
)
fig.text(
    0.66,
    0.84,
    rf"with $\mu={mus_networks[1]}$",
    fontdict={"size": C.bigfs, "weight": "normal"},
    transform=fig.transFigure,
    ha="center",
    va="center",
)
fig.text(
    0.525,
    0.74,
    "focal\nbelief",
    fontdict={"size": C.smallfs, "weight": "normal"},
    transform=fig.transFigure,
    ha="left",
    va="center",
)
fig.text(0.02, 0.02, fr"(external pressure $s={PRESSURE}$)", va="bottom", ha="left", fontsize=C.smallfs)

# ── Panel letter labels ────────────────────────────────────────────────────────
for n, key in enumerate(["a0", "b0", "metric", "mu"]):
    axs[key].text(
        -0.2 if n < 2 else 0.01,
        0.975,
        string.ascii_uppercase[n],
        fontsize=C.hugefs,
        fontdict={"weight": "bold"},
        va="top",
        ha="left",
        transform=axs[key].transAxes,
    )


fname = "figs/fig6_socialAdaptation"
plt.savefig(fname + ".png", dpi=600)
# plt.savefig(fname + ".pdf")


# %%