from itertools import combinations
import matplotlib.pyplot as plt
import matplotlib as mpl
cmapS = dict(
    zip(
        [1, 2, 4, 8, 16],
        [
            (0.0000, 0.4470, 0.7410),
            (0.8500, 0.3250, 0.0980),
            (0.9290, 0.6940, 0.1250),
            (0.4940, 0.1840, 0.5560),
            (0.4660, 0.6740, 0.1880),
            (0.3010, 0.7450, 0.9330),
            (0.6350, 0.0780, 0.1840),
        ],
    )
)
METRIC_NAMES = [
    "n_nbs", "H_pers_nonfoc", "H_pers_foc", "H_soc", "H_ext",
    "triBalance_tot", "triBalance_foc", "connectedness_tot", "connectedness_foc", 
    "clustering", "expectedInfluence_foc",
    "x_focal", "extremity_nonfoc",
]  # fmt: skip

metrics_table_sort = [
        "x_focal",
        "extremity_nonfoc",
        "n_nbs",
        "connectedness_tot",
        "connectedness_foc",
        "triBalance_tot",
        "triBalance_foc",
        "clustering",
        # "clust_foc",
        "H_pers_nonfoc",
        "H_pers_foc",
        "H_soc",
    ]

metric2title = dict(
    x_focal=r"$x_{foc}$",
    extremity_nonfoc=r"$|X_{non\text{-}foc}|$",
    n_nbs=r"$|\mathcal{K}|$",
    connectedness_tot=r"BN-$|\Omega|$",
    connectedness_foc=r"BN-$|\Omega_{foc}|$",
    triBalance_tot=r"BN-$\alpha$",
    triBalance_foc=r"BN-$\alpha_{foc}$",
    clustering=r"BN-clust",
    # clust_foc=r"BN-clust$_{foc}$",
    # bc_foc=r"BN-centr$_{foc}$",
    # bn_expected_influence = r"$\langle\delta x_{foc}\rangle$",
    H_pers_foc=r"$D_\mathrm{BN\text{-}foc}$",
    H_pers_nonfoc=r"$D_\mathrm{BN\text{-}non\text{-}foc}$",
    H_soc=r"$D_{social}$",
    # external_energy = r"$D_{ext}$",
    # energy = r"$D_{tot}$",
)
metric2titleVerb = dict(
    x_focal=r"focal belief",
    extremity_nonfoc=r"extremity non-focal beliefs",
    n_nbs=r"nr social contacts",
    connectedness_tot=r"connectedness BN",
    connectedness_foc=r"connectedness focal BN",
    triBalance_tot=r"balance BN",
    triBalance_foc=r"balance focal BN",
    clustering=r"clustering BN",
    # clust_foc=r"clustering focal BN",
    # bc_foc=r"centrality focal BN",
    H_pers_foc=r"dissonance focal BN",
    H_pers_nonfoc=r"dissonance non-focal BN",
    H_soc=r"dissonance focal social",
)

response_cols = [
    "persistPos",
    "nonpersistPos",
    "compliant",
    "resilient",
    "resistant",
    "latecompliant",
]

cmapType = dict(
    zip(
        response_cols + ["NA"],
        ["#4CAF50", "#AED581", "#2196F3", "#9C27B0", "#F44336", "#90CAF9", "#9E9E9E"],
    )
)
import matplotlib as mpl
cmapE = mpl.colors.LinearSegmentedColormap.from_list(
    "edge_diverge",
    [
        (0.00, "#2ec4b6"),  # -1 : teal
        (0.50, "#d0d0d0"),  #  0 : light grey
        (1.00, "#f4a139"),  # +1 : amber-orange
    ],
)
normE = plt.Normalize(vmin=-1, vmax=1)
cmapN = plt.get_cmap("coolwarm")
normN = plt.Normalize(vmin=-1, vmax=1)


negcols = ["compliant", "resilient", "resistant"]


belief_dimensions = [int(a) for a in range(10)]
belief_columns = [str(int(a)) for a in belief_dimensions]
edgelist = list(combinations(belief_dimensions, 2))
edges_columns = [f"w{a}{b}" for a, b in edgelist]


names = {
    (0.0, 0.0, 0.0, False): r"staticlow",
    (0.6, 0.0, 0.0, False): r"statichigh",
    (0.0, 1.0, 0.0, True): r"adaptive2static",
    (0.0, 1.0, 0.0, False): r"adaptive",
}
namesTex = {
    (0.0, 0.0, 0.0, False): r"static ($\omega_0=0.0$)",
    (0.6, 0.0, 0.0, False): r"static ($\omega_0=0.6$)",
    (0.0, 1.0, 0.0, True): r"adaptive until $t=100$",
    (0.0, 1.0, 0.0, False): r"adaptive",
}
namesTexNL = namesTex.copy()
namesTexNL[(0.0, 1.0, 0.0, True)] =  r"adaptive"+"\n"+r"until $t=100$"

PRESSURES = [0,1,2,4,8,16]

EXAMPLEAGENTS_SEED1 = [34, 53, 7] # resistant, resilient, compliant

import matplotlib.pyplot as plt

bigfs = 9
smallfs = 7
hugefs = 12
plt.rcParams.update({"font.size": bigfs})
plt.rcParams.update({"axes.titlesize": bigfs})
plt.rcParams.update({"axes.labelsize": bigfs})
plt.rcParams.update({"legend.fontsize": smallfs})
plt.rcParams.update({"xtick.labelsize": smallfs})
plt.rcParams.update({"ytick.labelsize": smallfs})


focal = 0


BASE_PARAMS = dict(avg_nbs=10, beta=3.0, rho=1.0 / 3.0, init_w=0.2, eps=1.0, mu=0.0)

# model variants: (name, overrides on BASE_PARAMS, fixedBNat100)
CONFIGS = [
    ("static_low",  dict(init_w=0.0, eps=0.0), False),   # paper: omega0 = 0.2
    ("static_high", dict(init_w=0.6, eps=0.0), False),   # paper: omega0 = 0.8
    ("adaptive_until_pressure", dict(), True),
    ("adaptive_throughout",     dict(), False),
]
EXPNAME = {
    (0.0,0.0,False): "static_low",
    (0.6,0.0,False): "static_high",
    (0.0,1.0,True): "adaptive_until_pressure",
    (0.0,1.0,False): "adaptive_throughout",
}

EXTERNALPRESSURE_SATURATION = dict(zip(PRESSURES, [0, 0.1, 0.2, 0.3, 0.4, 0.5]))
    