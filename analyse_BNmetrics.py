# %%

from scipy import stats
import numpy as np
import pandas as pd
from itertools import combinations
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib as mpl
import matplotlib.patches as mpatches
from scipy.spatial.distance import pdist
import os 
import matplotlib.path as mpath
import numpy as np
import importlib
import analyse_consts as C 
importlib.reload(C)


selected_metricsl_cols = C.METRIC_NAMES.copy()
selected_metricsl_cols.remove("H_ext")
selected_metricsl_cols.remove("expectedInfluence_foc")
selected_metricsl_cols[C.METRIC_NAMES.index("H_pers")] = "H_pers_nonfoc"

meta_cols = ["t", "id"]

# ----------------------------------------------
# -------    LOAD DATA
# ----------------------------------------------
res = []
mean_absedges = []
init_w, eps, mu, fixedBNat100 = (0.0, 1.0, 0.0, False)
res = pd.DataFrame()
all_pressures = C.PRESSURES if mu==0 else [4]
seeds = list(range(100))
for s in all_pressures:
    for seed in seeds:
        df = pd.read_csv(
            f"simOut/sim_link_prob0.10_init_w{init_w:.2f}_beta3.00_rho0.33_eps{eps:.2f}_mu{mu:.3f}{'_fixedBNat100' if fixedBNat100 else ''}_ext_strength{s}_seed{seed}.csv"
        )
        # df = df.rename(columns={"bc":"bc_foc"})
        # W = df.loc[df.t == 100, edges_columns].values
        # dists = pdist(W, metric="cityblock")
        # groupishness = 0 if eps == 0 else dists.std() / dists.mean()
        for t_eval in [95.5, 145.5, 195.5]:
            responses = (
                df.loc[df.t == t_eval][["id"] + C.response_cols]
                .melt(id_vars=["id"])
                .replace({False: np.nan})
                .dropna()
            )

            vals = df.loc[df.t == t_eval][meta_cols + C.METRIC_NAMES].reset_index()
            vals["response"] = None
            for col in C.response_cols:
                vals.loc[
                    (df.loc[df.t == 95.5, col] == 1).reset_index()[col], "response"
                ] = col

            for x in ["init_w", "eps", "mu", "s", "seed", "t_eval"]:
                vals[x] = eval(x)
            res = pd.concat([res, vals])


res["H_pers_nonfoc"] = res.H_pers - res.H_pers_foc
C.METRIC_NAMES[C.METRIC_NAMES.index("H_pers")] = "H_pers_nonfoc"
res = res.drop(columns=["H_pers"])


# %%

# ----------------------------------------------
# -------    PRINT TABLE
# ----------------------------------------------

def fmt_mean_std(m, s):
    if pd.isna(m):
        return ""
    d = 1 if abs(m) > 10 else 2
    return rf"${m:.{d}f} \pm {s:.{d}f}$"

def build_table(res, s_ext, t_eval):
    # mean/std per response for all metrics at once
    g = res[(res.s == s_ext) & (res.t_eval == t_eval)].groupby("response")[C.metrics_table_sort]
    mean = g.mean().reindex(C.negcols)   # missing responses -> NaN -> ""
    std = g.std().reindex(C.negcols)

    table = pd.DataFrame(
        {r: [fmt_mean_std(mean.at[r, m], std.at[r, m]) for m in C.metrics_table_sort]
         for r in C.negcols},
        index=[C.metric2titleVerb[m] for m in C.metrics_table_sort],
    )

    # proportion row
    props = (
        res.loc[res.s == s_ext, "response"].value_counts()
        / (res.id.nunique() * res.seed.nunique())
    )
    neg = C.negcols if "resistant" in props.index else ["compliant", "resilient"]
    total = props.reindex(neg, fill_value=0).sum()
    props = props.reindex(C.negcols, fill_value=0)

    table.loc["proportion"] = [
        rf"${100 * props[r] / total:.1f}\,\%$" if total > 0 else "NA"
        for r in C.negcols
    ]
    return table


t_eval = 95.5
pressures = C.PRESSURES[1:] if mu == 0 else [4]

for s_ext in pressures:
    bar = "% " + "#" * 50
    print(f"{bar}\n% time = {t_eval-4.5} - {t_eval+4.5}\n{bar}\n% s_ext = {s_ext}\n{bar}")

    table = build_table(res, s_ext, t_eval)
    print(table.to_latex(
        escape=False,                                  # keep $, \pm, \% as-is
        column_format="l" + "c" * len(C.negcols),
    ))


# %%


# ----------------------------------------------
# -------    PRINT CHANGE TABLE
# ----------------------------------------------

def select(res, group, s_ext, t):
    """Rows for one column group at one time. 'RRC' = the no-pressure reference (s == 0)."""
    if group == "RRC":
        mask = (res.s == 0) & (res.t_eval == t)
    else:
        mask = (res.response == group) & (res.s == s_ext) & (res.t_eval == t)
    return res.loc[mask]

def build_change_table(res, s_ext, times, C):
    metrics = C.metrics_table_sort
    groups = list(C.negcols) + ["RRC"]

    # ---- compute stats once, feed both the long table and the LaTeX table
    stats, long_rows = {}, []
    for g in groups:
        for t in times:
            sub = select(res, g, s_ext, t)
            if sub.empty:
                continue
            mean, std = sub[metrics].mean(), sub[metrics].std()
            stats[(g, t)] = (mean, std)
            s_val = 0 if g == "RRC" else s_ext
            for m in metrics:
                long_rows.append([C.metric2title[m], g, t, s_val, "mean", mean[m]])
                long_rows.append([C.metric2title[m], g, t, s_val, "std", std[m]])

    # ---- formatted table
    columns = pd.MultiIndex.from_tuples(
        [(g, f"{t:g}") for g in groups for t in times], names=[None, None]
    )
    table = pd.DataFrame(
        "", index=[C.metric2titleVerb[m] for m in metrics], columns=columns
    )
    for (g, t), (mean, std) in stats.items():
        table[(g, f"{t:g}")] = [fmt_mean_std(mean[m], std[m]) for m in metrics]

    # ---- proportion row (value sits in the first time column of each group)
    props = (
        res.loc[res.s == s_ext, "response"].value_counts()
        / (res.id.nunique() * res.seed.nunique())
    )
    neg = C.negcols if "resistant" in props.index else ["compliant", "resilient"]
    total = props.reindex(neg, fill_value=0).sum()
    table.loc["proportion"] = ""
    for r in C.negcols:
        p = props.get(r, 0.0)
        table.loc["proportion", (r, f"{times[0]:g}")] = (
            rf"${100 * p / total:.1f}\,\%$" if total > 0 else "NA"
        )

    return table, long_rows


times = [95.5, 145.5, 195.5]
pressures = [4]
metric_change_table = []

for s_ext in pressures:
    print("% Change over time")
    table, long_rows = build_change_table(res, s_ext, times, C)
    metric_change_table += long_rows

    print(table.to_latex(
        escape=False,
        column_format="l" + "c" * table.shape[1],
        multicolumn_format="c",
    ))

metric_change_df = pd.DataFrame(
    metric_change_table,
    columns=["metric", "response", "time", "s", "stat", "value"],
)


#%%
# metric_change_table = pd.DataFrame(metric_change_table, columns=columns)
C.cmapType["RRC"] = "darkgrey"
######## PLOT   #####

s_ext = 4
# melt res from wide (one col per metric) to long format
plot_df = pd.concat([
    res.loc[(res.s == s_ext)][["response", "t_eval", "seed"] + C.metrics_table_sort],
    res.loc[(res.s == 0)][["response", "t_eval", "seed"] + C.metrics_table_sort].assign(response="RRC"),
]).melt(
    id_vars=["response", "t_eval", "seed"],
    var_name="metric", value_name="value"
)
plot_df["metric"] = plot_df["metric"].map(C.metric2titleVerb)

g = sns.FacetGrid(
    plot_df,
    col="metric",
    col_wrap=4,
    sharey=False,
    sharex=True,
    height=4/2.54,
    aspect=1.2,
)

g.map_dataframe(
    sns.lineplot,
    x="t_eval",
    y="value",
    hue="response",
    palette=C.cmapType,
    hue_order=["RRC"]+C.negcols,
    errorbar="sd",        # seaborn computes mean ± sd directly from raw data
    marker="o",
    markersize=5,
    linewidth=2,
    err_kws={"alpha": 0.1},
)

g.set_titles(col_template="{col_name}", size=C.smallfs, pad=2)
g.set_axis_labels("", "", fontsize=C.smallfs)
g.tick_params(labelsize=C.smallfs)

for ax in g.axes.flat:
    ax.yaxis.set_major_locator(plt.MaxNLocator(3))
    ax.grid(True, linestyle=":", alpha=0.4)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    ax.set_xticks([95.5, 145.5, 195.5])
    ax.set_xticklabels(["before", "during", "after"])
    ax.yaxis.set_major_locator(plt.MaxNLocator(3, min_n_ticks=3))  # max 3 yticks
# handles, labels = g.axes[0].get_legend_handles_labels()
# g.figure.legend(handles, labels, title="response", fontsize=C.smallfs,
#                 title_fontsize=C.smallfs, loc="lower center",
#                 ncol=len(C.cmapType), bbox_to_anchor=(0.5, -0.05))
g.figure.set_size_inches(16/2.54, 10/2.54)
plt.subplots_adjust(hspace=0.3, wspace=0.3, left=0.06,right=0.99, top=0.95, bottom=0.06)

ax = g.axes.flat[0]
ax.text(153, 0.58, "compliant", color=C.cmapType["compliant"], fontsize=C.smallfs, ha="left")
ax.text(150, -0.5, "resilient", color=C.cmapType["resilient"], fontsize=C.smallfs, ha="left", rotation=-55)
ax.text(140, -0.7, "resistant", color=C.cmapType["resistant"], fontsize=C.smallfs, ha="center", va="bottom" )
import string
for n, ax in enumerate(g.axes.flat):
    ax.text(
        0.03,
        0.975,
        string.ascii_uppercase[n],
        fontsize=12,
        fontdict={"weight": "bold"},
        va="top",
        ha="left",
        transform=ax.transAxes,
    )
plt.savefig(f"figs/fig5_metricChange_mu{mu}.png", dpi=600)
plt.savefig(f"figs/fig5_metricChange_mu{mu}.pdf",)

#%%


# %%

# ----------------------------------------------
# -------    COHENS D
# ----------------------------------------------
resBefore = res.loc[res.t==95.5]

def cohens_d(a, b):
    n_a = a.shape[0]
    n_b = b.shape[0]
    var_a = a.var(ddof=1)  # unbiased (n-1) estimator
    var_b = b.var(ddof=1)
    
    pooled_var = ((n_a - 1) * var_a + (n_b - 1) * var_b) / (n_a + n_b - 2)
    # Treat near-zero variance as zero
    pooled_var[pooled_var < 1e-10] = 0
    with np.errstate(invalid="ignore", divide="ignore"):
        d = (a.mean() - b.mean()) / pooled_var**0.5
    return d.where(pooled_var > 0, other=np.nan)


resBefore["noncompliant"] = np.nan
resBefore.loc[resBefore.response.isin(["resistant", "resilient"]), "noncompliant"] = 1
resBefore.loc[resBefore.response.isin(["compliant"]), "noncompliant"] = 0

C.PRESSURES = [0,1,2,4,8,16]
pressures =  C.PRESSURES[1:] if mu==0 else [4]
cds_df = []
for s in pressures:
    res_s = resBefore.query(f"s=={s} and eps=={eps}")
    allagents = res_s.dropna(subset=["noncompliant"])
    for ty in ["rR-C", "R-r"]:
        if ty == "rR-C":
            group = allagents.loc[allagents["noncompliant"] == 1, selected_metricsl_cols]
            base = allagents.loc[allagents["noncompliant"] == 0, selected_metricsl_cols]
        elif ty == "R-r":
            group = allagents.loc[allagents.response == "resistant", selected_metricsl_cols]
            base = allagents.loc[allagents.response == "resilient", selected_metricsl_cols]
        cds = cohens_d(group, base)
        for metric in selected_metricsl_cols:
            cds_df.append(
                [s, C.metric2title[metric],C.metric2titleVerb[metric], ty, cds.loc[metric]]
            )
cohensd_df = pd.DataFrame(cds_df, columns=["s", "metricMath", "metric", "type", "d"])

# %%
# ----------------------------------------------
# -------    REGRESSION
# ----------------------------------------------
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm

dependent_vars = [
    "n_nbs",
    # "tb_tot",
    "triBalance_foc",
    # "absOm_tot",
    "connectedness_foc",
    "clustering",
    # "clust_foc",
    # 'bc_foc',
    # 'extr_nonfoc'
]
control_vars = ["x_focal"]
coef_df = pd.DataFrame()

table_rows = []
for s in pressures:
    for ty in ["rR-C", "R-r"]:
        if not (ty=="R-r" and s>=8):
            df = resBefore.query(f"s=={s} and eps=={eps}")
            label_map = dict(zip(C.response_cols, [np.nan] * 6))
            if ty == "R-r":
                label_map["resistant"] = 1
                label_map["resilient"] = 0
            elif ty == "rR-C":
                label_map["resistant"] = 1
                label_map["resilient"] = 1
                label_map["compliant"] = 0
                label_map["latecompliant"] = 0

            df["response_group"] = df["response"].map(label_map)
            df = df.dropna(subset=["response_group"])
            # print(len(df))

            X = df[dependent_vars + control_vars]
            scaler = StandardScaler()
            X_scaled_df = pd.DataFrame(
                scaler.fit_transform(X), columns=dependent_vars + control_vars
            )
            y = df["response_group"].values
            X_scaled_df = X_scaled_df.loc[:, X.std() > 1e-6]

            model = sm.Logit(y, sm.add_constant(X_scaled_df)).fit()

            coefs = pd.DataFrame(
                {
                    "coefficient": model.params[1:],  # exclude intercept
                    "odds_ratio": np.exp(model.params[1:]),
                    "pvalue": model.pvalues[1:],
                    "ci_low": model.conf_int(alpha=0.05)[0][1:],
                    "ci_high": model.conf_int(alpha=0.05)[1][1:],
                },
                index=dependent_vars + control_vars,
            )
            coefs["type"] = ty
            coefs["s"] = s

            # --- Metrics ---
            pseudo_r2 = model.prsquared
            y_hat = model.predict()
            tjur_r2 = y_hat[y == 1].mean() - y_hat[y == 0].mean()

            model_null = sm.Logit(y, sm.add_constant(X_scaled_df[control_vars])).fit(disp=0)
            model_full = sm.Logit(y, sm.add_constant(X_scaled_df)).fit(disp=0)
            lr_stat = 2 * (model_full.llf - model_null.llf)
            p_val = stats.chi2.sf(lr_stat, df=len(dependent_vars))

            # --- Group proportions ---
            counts = df["response_group"].value_counts()
            total = counts.sum()
            prop_str = f"{counts.get(1, 0)/total:.2f} / {counts.get(0, 0)/total:.2f}"

            # --- Store row ---
            row = {
                "ty": ty,
                "s": s,
                "pseudo_r2": pseudo_r2,
                "tjur_r2": tjur_r2,
                "lr_stat": lr_stat,
                "lr_p": p_val,
                "prop_str": prop_str,
                "n": int(total),
            }
            table_rows.append(row)

            print("Coefficients")
            print(coefs[coefs["type"] == ty].sort_values("pvalue"))

            coef_df = pd.concat([coef_df, coefs])

coef_df["metric"] = coef_df.index.map(C.metric2titleVerb)


combined = (
    cohensd_df.set_index(["type", "metric", "s"])
    .join(coef_df.set_index(["type", "metric", "s"])[["coefficient", "ci_low", "ci_high"]])
    .reset_index()
)

#%%
# ----------------------------------------------
# -------    Table Performance
# ----------------------------------------------

# ── Build LaTeX tables ──────────────────────────────────────────────────────

# def p_stars(p):
#     if p < 0.001: return "***"
#     if p < 0.01:  return "**"
#     if p < 0.05:  return "*"
#     return ""

def make_latex_table(rows, ty_label, caption, label):
    header = r"""\begin{table}[ht]
\centering
\caption{""" + caption + r"""}
\label{""" + label + r"""}
\begin{tabular}{ccccccc}
\toprule
$s$ & $N$ & Proportions & McFadden $R^2$ & Tjur $R^2$ & LR $\chi^2$ & LR $p$ \\
     &     & (group 1 / group 0) &          &            &             &        \\
\midrule"""

    body_lines = []
    for r in rows:
        # stars = p_stars(r["lr_p"])
        p_fmt = f"{r['lr_p']:.2e}" if r['lr_p']>0.001 else "<0.001"
        line = (
            f"  {r['s']} & {r['n']} & {r['prop_str']} & "
            f"{r['pseudo_r2']:.3f} & {r['tjur_r2']:.3f} & "
            f"{r['lr_stat']:.2f} & {p_fmt} \\\\"
        )
        body_lines.append(line)

    footer = r"""\bottomrule
\end{tabular}
\end{table}"""

    return "\n".join([header] + body_lines + [footer])

# Split by type
rows_rRC = [r for r in table_rows if r["ty"] == "rR-C"]
rows_Rr  = [r for r in table_rows if r["ty"] == "R-r"]

print(make_latex_table(
    rows_rRC,
    ty_label="rR-C",
    caption=r"Model fit statistics across pressure levels --- \textit{Resistant/Resilient-Compliant} classification (Resistant+Resilient vs.\ Compliant)",
    label="tab:fit_rRC"
))

print()

print(make_latex_table(
    rows_Rr,
    ty_label="R-r",
    caption=r"Model fit statistics across pressure levels --- \textit{Resistant-Resilient} classification (Resistant vs.\ Resilient)",
    label="tab:fit_Rr"
))

# ----------------------------------------------
# -------    PLOTTING
# ----------------------------------------------

# %%
showRegression = True
diss = False
nmetric = len(combined.metric.unique())
fig, axs = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(16 / 2.54, 8 / 2.54))
# axs[0].scatter([],[],marker="o", c="grey", s=5, edgecolor="grey", label="regression\ncoefficient")
if showRegression:
    dotpatch = mpl.lines.Line2D(
        [0],
        [0],
        marker="o",
        linestyle="None",
        markerfacecolor="lightgrey",
        markeredgecolor="grey",
        markeredgewidth=0.7,
        markersize=4,
        label="regression\ncoefficient",
    )
patch = mpatches.Patch(color="grey", label=r"Cohen's $d$")
axs[0].legend(
    handles=[patch] if not showRegression else [patch, dotpatch],
    fontsize=C.smallfs,
    borderpad=0.25,
    handlelength=1,
    handleheight=0.5,
    handletextpad=0.7,
    facecolor="gainsboro",
    loc="lower right",
    edgecolor="none",
    framealpha=0.5,
)
for n, ty in enumerate(["rR-C", "R-r"]):
    ax = axs[n]
    ss = ([1, 2, 4] if ty == "R-r" else pressures) if mu==0 else [4]
    plot_df = combined.loc[(combined.type == ty) & (combined.s.isin(ss))].sort_values(
        "s", ascending=False
    )
    metric_order = list(C.metric2titleVerb.values())[::-1]
    sns.barplot(
        plot_df,
        x="d",
        y="metric",
        hue="s",
        hue_order=pressures[::-1],
        dodge=True,
        ax=ax,
        palette=C.cmapS,
        legend=False,
        zorder=10,
        order=metric_order,
        errorbar=None,
        alpha=0.8,
        lw=0,
    )
    if showRegression:
        ax2 = ax.twiny()
        if C.metric2titleVerb["x_focal"] in plot_df.metric.values:
            print("control for x_focal")
            # plot_df = plot_df.loc[
            #     ~(plot_df.metric ==C.metric2titleVerb["x_focal"])
            # ].copy()

        plot_df_reg = plot_df.dropna(subset=["coefficient"]).copy()

        # Get y positions matching the stripplot dodge logic
        n_hues = len(ss)
        metric_positions = {m: i for i, m in enumerate(metric_order)}
        hue_offsets = (-0.4 + np.arange(pressures[::-1].index(ss[-1]), pressures[::-1].index(ss[0])+1) * 1/len(pressures)) if mu==0 else [0]  # same as seaborn's dodge spacing
        hue_order = ss[::-1]

        for hi, s_val in enumerate(hue_order):
            sub = plot_df_reg[plot_df_reg.s == s_val]
            color = C.cmapS[s_val]
            for _, row in sub.iterrows():
                y_pos = metric_positions.get(row["metric"])
                if y_pos is None:
                    continue
                y_dodge = y_pos + hue_offsets[hi]
                ax2.errorbar(
                    x=row["coefficient"],
                    y=y_dodge,
                    xerr=[[row["coefficient"] - row["ci_low"]],
                        [row["ci_high"] - row["coefficient"]]],
                    fmt="o",
                    color="k",
                    markersize=3,
                    markeredgecolor="k",
                    markeredgewidth=0.4,
                    markerfacecolor=color,
                    elinewidth=0.8,
                    capsize=2,
                    capthick=0.8,
                    zorder=20,
                )
        ax2.set_xlabel("Regression Coefficient (dots)", fontsize=C.smallfs)
    
        if diss:
            ax2.set_xlim(-1, 1)
        else:
            ax2.set_xlim(-3, 3)
    ax.set_xlabel(r"Cohen's $d$ (bars)", fontsize=C.smallfs)
    ax.set_title(
        (
            "\nResistant/Resilient vs. Compliant"
            if ty == "rR-C"
            else "\nResistant vs. Resilient"
        ),
        fontsize=C.bigfs + 1,
    )
    ax.set_ylabel("")
    maxy = (
        np.argsort(
            [p.get_y() for p in ax.patches],
        )[-10:-5]
        if n == 0
        else np.argsort(
            [p.get_y() for p in ax.patches],
        )[-6:-3]
    )
    for kk, (barind, text) in enumerate(zip(maxy, [rf"$s={s}$" for s in ss[::-1]])):
        bar = ax.patches[barind]
        h = bar.get_width()
        if np.isnan(h):
            continue

        y = bar.get_y() + bar.get_height() / 2
        x = bar.get_width()
        bar_fc = bar.get_facecolor()
        if mu == 0:
            ax.annotate(
                text,
                xy=(x + 0.1, y),
                xytext=(
                    1.8,
                    y
                    + (1.3 if n == 0 else 1)
                    - (0.56 if n == 0 else 0.46) * (len(maxy) - kk),
                ),
                ha="left",
                va="center",
                rotation=0,
                fontsize=C.smallfs - 1,
                arrowprops=dict(
                    arrowstyle="-",
                    lw=1,
                    connectionstyle="arc,rad=0.1",  # vertical then tilt
                    color=bar_fc,
                ),
                bbox={"pad": 0.02, "fc": "white", "ec": "none"},
                color=bar_fc,
                zorder=20,
            )
        if mu>0:
            ax.text(1.8,len(selected_metricsl_cols)-2.15, rf"$s={4}$", color= C.cmapS[4])

    ax.vlines([0], -0.5, nmetric + 0.5, lw=0.5, color="grey")
    xlim = 2.5
    ax.hlines([0.5 + k for k in range(nmetric)], -xlim, xlim, lw=0.5, color="grey")
    ax.hlines(
        [nmetric - 2.5, nmetric - 3.5, nmetric - 9.5], -xlim, xlim, lw=1.5, color="grey"
    )
    ax.set_ylim(-0.5, nmetric - 0.5)
    ax.set_xlim(-xlim, xlim)
    if showRegression:
        ax2.set_ylim(ax.get_ylim())

# draw once so tick labels exist
fig.canvas.draw()
if showRegression:
    for label in axs[0].get_yticklabels():
        if label.get_text() in list(coef_df.metric.unique()):
            label.set_fontweight("bold")


fig.subplots_adjust(
    left=0.23, top=0.82 if showRegression else 0.92, right=0.98, bottom=0.12
)
fname = (
    f"figs/fig4_mu{mu}{C.names[(init_w,eps,mu,fixedBNat100)] if eps!=1 else ''}"
)

if not os.path.isdir(fname.split("/")[0]):
    os.mkdir(fname.split("/")[0])
print(fname)
plt.savefig(fname + ".png", dpi=600)
plt.savefig(fname + ".pdf")
# baseline{'staticBNafterBurnIn' if staticBNafterBurnIn else ''}{'_withDiss' if showRegression and diss else ''}

# %%
import os, re
import numpy as np
import pandas as pd

def esc(s):
    """Escape LaTeX special characters outside of $...$ math."""
    parts = re.split(r"(\$[^$]*\$)", s)
    return "".join(p if p.startswith("$") else re.sub(r"([&%#_])", r"\\\1", p) for p in parts)

def num(x, nd=2):
    return f"{x:.{nd}f}".replace("-", "$-$")

def fmt_d(row):
    return "--" if row is None or pd.isna(row["d"]) else num(row["d"])

def fmt_coef(row):
    """Regression coefficient [95% CI]; bold if the CI excludes zero. '--' if metric not in regression."""
    if row is None or pd.isna(row["coefficient"]):
        return "--"
    txt = f'{num(row["coefficient"])} [{num(row["ci_low"])}, {num(row["ci_high"])}]'
    if row["ci_low"] > 0 or row["ci_high"] < 0:
        txt = rf"\textbf{{{txt}}}"
    return txt

def get_row(df, ty, s, metric):
    sub = df.loc[(df.type == ty) & (df.s == s) & (df.metric == metric)]
    return sub.iloc[0] if len(sub) else None

def make_effect_table(combined, s=4, mu=0, caption="", label="tab:effectsize_differences",
                      path=None,
                      # same metric order as the old figure (top to bottom)
                      metric_order=None,
                      # same group boundaries as the old hlines: after rows 2, 3, 9 (top-down)
                      group_breaks=(2, 3, 8),
                      group_labels=("Belief extremity", "Social embeddedness",
                                    "Belief-network structure", "Dissonance")):
    metric_order = metric_order or list(C.metric2titleVerb.values())  # top-down order
    bounds = [0, *group_breaks, len(metric_order)]

    lines = [
        r"\begin{table}[t]", r"\centering", r"\small",
        rf"\caption{{{caption}}}", rf"\label{{{label}}}",
        r"\begin{tabular}{lcccc}", r"\toprule",
        r" & \multicolumn{2}{c}{Non-compliant vs.\ compliant} & \multicolumn{2}{c}{Resistant vs.\ resilient} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"Metric & Cohen's $d$ & Regression coef.\ [95\% CI] & Cohen's $d$ & Regression coef.\ [95\% CI] \\",
    ]
    for g, (lo, hi) in enumerate(zip(bounds[:-1], bounds[1:])):
        lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{5}}{{l}}{{\textit{{{group_labels[g]}}}}} \\")
        for m in metric_order[lo:hi]:
            r1 = get_row(combined, "rR-C", s, m)
            r2 = get_row(combined, "R-r", s, m)
            lines.append(rf"\hspace{{1em}}{esc(m)} & {fmt_d(r1)} & {fmt_coef(r1)} & {fmt_d(r2)} & {fmt_coef(r2)} \\")
            # print("nonresistant-compliant: ", get_row(combined, "rR-C", s, m))
            # print("Resistant-resilient: ", get_row(combined, "R-r", s, m))
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]

    tex = "\n".join(lines)
    if path:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(tex)
    return tex

# main text: s = 4
caption = (r"Belief-network properties of non-compliant vs.\ compliant and resistant vs.\ resilient agents "
           r"before the external pressure event ($s=4$; averages over $t=91$--$100$). "
           r"Cohen's $d$ is positive if the property is higher for non-compliant (resistant) agents. "
           r"Regression coefficients come from logistic regressions including the metrics with an entry "
           r"(controlling for the focal belief); bold: 95\,\% CI excludes zero; ``--'': not included in the regression.")
make_effect_table(combined, s=4, mu=mu, caption=caption,
                  path=f"tables/effectsize_mu{mu}.tex")

# appendix: one table per pressure strength (R-r rows show '--' for s without that comparison)
if mu == 0:
    for s_val in pressures:
        make_effect_table(combined, s=s_val, mu=mu,
                          caption=caption.replace("$s=4$", f"$s={s_val}$"),
                          label=f"tab:effectsize_differences_s{s_val}",
                          path=f"tables/effectsize_mu{mu}_s{s_val}.tex")

print(f"output written to tables/effectsize_mu{mu}_s{s_val}.tex")
#%%

# %%


fig, axs = plt.subplots(1,1, sharex=True, sharey=True, figsize=(12/2.54, 12/2.54))
axs=np.array([axs])
pressures = [0] if mu==0 else [4]

for s, ax in zip(pressures, axs.flatten()):
    df = res.query(f"s=={s} and eps=={eps}")
    a = df[selected_metricsl_cols].corr().loc[C.metrics_table_sort, C.metrics_table_sort]
    a = a.rename(columns=C.metric2titleVerb, index=C.metric2titleVerb)
    mask = np.triu(np.ones_like(a))
    sns.heatmap(a, ax=ax, cbar=False, cmap="coolwarm", vmin=-1,vmax=1, annot=True, fmt=".2f", annot_kws={'fontsize':6}, mask=mask, )
    ax.set_xticklabels(ax.get_xticklabels(), fontsize=C.smallfs-1)
    ax.set_yticklabels(ax.get_yticklabels(), fontsize=C.smallfs-1) 
    ax.set_aspect("equal")
    # ax.set_title(fr"$s={s}$", y=0.9, x=0.45, va="top", fontsize=12)
    ax.set_title("correlation of variables\nacross agents &\nsimulations\n"+f"at $t={int(df.t.unique()[0]-4.5)}-{int(df.t.unique()[0]+4.5)}$", y=0.9, x=0.8, va="top", fontsize=C.bigfs, ha="right")
    # Draw X on diagonal cells
    n = len(a)
    for i in range(n):
        ax.add_patch(plt.Circle((i+0.5,i+0.5), 0.1, color='gainsboro'))
# fig.autofmt_xdate(rotation=30, ha="right")
# fig.tight_layout()
fig.subplots_adjust(hspace=0.01, wspace=0.02, top=1, right=1, left=0.27, bottom=0.27 )
plt.savefig(f"figs/AppendixFig_metricCorrelations{f'_mu{mu}' if mu>0 else ''}.png", dpi=600)
plt.savefig(f"figs/AppendixFig_metricCorrelations{f'_mu{mu}' if mu>0 else ''}.pdf",)
# %%

def greedy_uncorrelated_subset(corr_matrix, n):
    abs_corr = corr_matrix.abs()
    # Start with the variable that has the lowest average correlation
    avg_corr = abs_corr.mean()
    selected = [avg_corr.idxmin()]
    
    while len(selected) < n:
        remaining = [c for c in corr_matrix.columns if c not in selected]
        # For each candidate, find its max correlation with already selected
        max_corr_with_selected = {
            c: abs_corr.loc[c, selected].max() for c in remaining
        }
        # Pick the one with the lowest max correlation to selected set
        next_var = min(max_corr_with_selected, key=max_corr_with_selected.get)
        selected.append(next_var)
    
    return selected

metrics_considered = [C.metric2titleVerb[m] for m in ["x_focal", "n_nbs", "triBalance_tot", "triBalance_foc", "connectedness_tot", "connectedness_foc", "clustering", "extremity_nonfoc"]]
chosen = greedy_uncorrelated_subset(a.loc[metrics_considered, metrics_considered], n=len(metrics_considered))

print("best metrics: ", chosen)
print("hand-chosen: ", [C.metric2title[m] for m in dependent_vars])
# %%


import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

# %%
