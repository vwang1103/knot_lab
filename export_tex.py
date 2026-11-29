"""Write the LaTeX tables and figures used by tex/results.tex.

Inputs: results/*.npz (run.py), results/paired.csv and results/thin_limit.json (analyze.py).
Outputs: tex/tables/*.tex, tex/figures/*.pdf. Also prints the summary numbers quoted in the text of results.tex.
"""

import csv
import json
import os
from itertools import pairwise

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from experiments import CONFIGS, RATIOS, name
from knot_model import LABELS
from simulation.statistics import diff_p, ratio_ci, relative_half_width, wilson

plt.switch_backend("Agg")  # Report generation is non-interactive and may run headless.

os.makedirs("tex/tables", exist_ok=True)
os.makedirs("tex/figures", exist_ok=True)


def load_counts(config):
    """Load one result and immediately reduce its codes to counts."""
    with np.load(f"results/{name(config)}.npz", allow_pickle=False) as result:
        return np.bincount(result["codes"], minlength=len(LABELS))


def load_mismatch_count(config):
    with np.load(f"results/{name(config)}.npz", allow_pickle=False) as result:
        return int(result["c2_mismatch"])


CNT = {config: load_counts(config) for config in CONFIGS}
BAD = sum(load_mismatch_count(config) for config in CONFIGS)
SPH = {n: (0, None, n) for n in (6, 7, 8)}
GEN = {n: [SPH[n], (1, 0.5, n), (2, 0.5, n), (3, 0.5, n)] for n in (7, 8)}
TOR = {n: [(1, r, n) for r in RATIOS] for n in (7, 8)}
GNAME = [
    "Sphere ($g=0$)",
    "Torus ($g=1$)",
    "Double torus ($g=2$)",
    "Triple torus ($g=3$)",
]
TEX = {
    "0_1": "$0_1$",
    "3_1 left": "$3_1$ left",
    "3_1 right": "$3_1$ right",
    "granny": "$3_1\\#3_1$",
    "granny*": "$(3_1\\#3_1)^*$",
    "square": "$3_1\\#{-3_1}$",
}
TEX |= {
    lab: f"${lab[0]}_{{{lab[2:].rstrip('*')}}}{'^*' if lab.endswith('*') else ''}$"
    for lab in LABELS
    if lab not in TEX
}
CLASSES = {
    7: {"$3_1$": [1, 2], "$4_1$": [3]},  # chirality pooled
    8: {
        "$3_1$": [1, 2],
        "$4_1$": [3],
        "$5_1$": [4, 5],
        "$5_2$": [6, 7],
        "6 crossings": [8, 9, 10, 11, 12],
        "$3_1\\#\\pm 3_1$, $8_{19}$, $8_{20}$": list(range(13, 20)),
    },
}
OLD = {
    7: (2_000_000 - 1_961_667, 2_000_000),
    8: (1_000_000 - 961_372, 1_000_000),
}  # earlier sphere study, knotted / m
SERIES = {
    7: ("#2a78d6", "o"),
    8: ("#eb6834", "s"),
}  # n = 7 blue circles, n = 8 orange squares


def m_of(cfg):
    return CNT[cfg].sum()


def knotted(cfg):
    return m_of(cfg) - CNT[cfg][0]


def fmt(x, m, scale=100):
    """Estimate and Wilson interval (in percent by default), decimals chosen so the half width has 2 digits."""
    lo, hi = wilson(x, m)
    h = max((hi - lo) / 2, 1e-12) * scale
    d = int(min(6, max(0, 1 - np.floor(np.log10(h)))))
    return f"{scale * x / m:.{d}f} [{scale * lo:.{d}f}, {scale * hi:.{d}f}]"


def num(v, d):
    s = f"{v:.{d}f}"
    return f"${s}$" if s.startswith("-") else s


def write(fname, colspec, header, rows, size="\\small"):
    body = "\n".join(
        " & ".join(map(str, r)) + " \\\\" if r != "mid" else "\\midrule" for r in rows
    )
    with open(f"tex/tables/{fname}.tex", "w") as output_file:
        output_file.write(
            f"{{{size}\n\\begin{{tabular}}{{{colspec}}}\n\\toprule\n{header} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}}}\n"
        )


# ---------- validation ----------
v = SPH[6]
x6 = CNT[v][1] + CNT[v][2]
lo6, hi6 = wilson(x6, m_of(v))
rows = [
    [
        "Row V: $P(3_1)$, sphere, $n=6$",
        fmt(x6, m_of(v)),
        f"{100 / (16 * np.pi**2):.4f} (exact)",
        "covered",
    ]
]
for n in (7, 8):
    x, m = knotted(SPH[n]), m_of(SPH[n])
    xo, mo = OLD[n]
    z = (x / m - xo / mo) / np.sqrt(
        x / m * (1 - x / m) / m + xo / mo * (1 - xo / mo) / mo
    )
    rows.append(
        [
            f"$P(\\text{{knotted}})$, sphere, $n={n}$",
            fmt(x, m),
            fmt(xo, mo) + " (earlier study)",
            f"$z = {z:.2f}$",
        ]
    )
write(
    "validation",
    "@{}llll@{}",
    "Check & This study (\\%) & Reference (\\%) & Agreement",
    rows,
)

chi = []
for cfg in CONFIGS:
    for a, b in [
        (1, 2),
        (4, 5),
        (6, 7),
        (8, 9),
        (10, 11),
        (13, 14),
        (16, 17),
        (18, 19),
    ]:
        if CNT[cfg][a] + CNT[cfg][b]:
            chi.append(
                stats.binomtest(int(CNT[cfg][a]), int(CNT[cfg][a] + CNT[cfg][b])).pvalue
            )
chi = np.array(chi)
print(f"V: {x6}/{m_of(v)} = {x6 / m_of(v):.6f} [{lo6:.6f}, {hi6:.6f}]")
print(
    f"identified knotted polygons: {sum(knotted(c) for c in CONFIGS)}, c2 disagreements: {BAD}, other: {sum(CNT[c][-1] for c in CONFIGS)}"
)
print(
    f"chirality tests: {len(chi)}, p < 0.05: {(chi < 0.05).sum()}, min p = {chi.min():.4f}"
)
print(f"total polygons: {sum(m_of(c) for c in CONFIGS):,}")

# ---------- experiment (i): genus at r/R = 0.5 ----------
rows = [
    [
        GNAME[i],
        f"{m_of(GEN[7][i]):,}",
        fmt(knotted(GEN[7][i]), m_of(GEN[7][i])),
        f"{m_of(GEN[8][i]):,}",
        fmt(knotted(GEN[8][i]), m_of(GEN[8][i])),
    ]
    for i in range(4)
]
write("genus_knotted", "@{}lrlrl@{}", "Surface & $m$ & $n=7$ & $m$ & $n=8$", rows)

rows = []
for i, j in [(0, 1), (1, 2), (2, 3), (1, 3)]:
    row = [f"{GNAME[j].split(' (')[0]} vs {GNAME[i].split(' (')[0].lower()}"]
    for n in (7, 8):
        a, b = GEN[n][i], GEN[n][j]
        rr, lo, hi = ratio_ci(knotted(b), m_of(b), knotted(a), m_of(a))
        p = diff_p(knotted(b), m_of(b), knotted(a), m_of(a))
        row += [
            f"{num(100 * (rr - 1), 2)} [{num(100 * (lo - 1), 2)}, {num(100 * (hi - 1), 2)}]",
            f"{p:.2g}" if p >= 1e-4 else "$<10^{-4}$",
        ]
    rows.append(row)
write(
    "genus_diff",
    "@{}lllll@{}",
    "Comparison & $n=7$: change (\\%) & $p$ & $n=8$: change (\\%) & $p$",
    rows,
)

for n, labs in ((7, LABELS[1:4]), (8, LABELS[1:20])):
    rows = [
        [TEX[lab]] + [fmt(CNT[c][LABELS.index(lab)], m_of(c)) for c in GEN[n]]
        for lab in labs
    ]
    write(
        f"genus_types_n{n}",
        "@{}lllll@{}",
        "Knot & $g=0$ & $g=1$ & $g=2$ & $g=3$",
        rows,
        "\\footnotesize",
    )

rows, tests = [], []
for n in (7, 8):
    for cls, idx in CLASSES[n].items():
        rows.append(
            [f"$n={n}$", cls] + [fmt(CNT[c][idx].sum(), knotted(c)) for c in GEN[n]]
        )
    tab = np.array(
        [
            [
                CNT[c][idx].sum()
                for idx in list(CLASSES[n].values())[: 4 if n == 8 else 2]
            ]
            for c in GEN[n]
        ]
    )
    if n == 8:
        tab = np.column_stack(
            [tab, [knotted(c) - tab[k].sum() for k, c in enumerate(GEN[n])]]
        )  # pool 6+ crossings
    p03, p13 = stats.chi2_contingency(tab)[1], stats.chi2_contingency(tab[1:])[1]
    tests.append((n, p03, p13))
    rows.append("mid")
write(
    "genus_shares",
    "@{}llllll@{}",
    " & Knot & $g=0$ & $g=1$ & $g=2$ & $g=3$",
    rows[:-1],
    "\\footnotesize",
)
print(
    "share homogeneity chi2 p (g=0..3, g=1..3):",
    [(n, f"{a:.2g}", f"{b:.2g}") for n, a, b in tests],
)

# ---------- experiment (ii): torus sweep ----------
with open("results/thin_limit.json") as input_file:
    thin = json.load(input_file)
rows = [
    [
        "$\\to 0$ (cylinder limit)",
        f"{thin['7']['m']:,}",
        fmt(thin["7"]["p"] * thin["7"]["m"], thin["7"]["m"]),
        "",
        fmt(thin["8"]["p"] * thin["8"]["m"], thin["8"]["m"]),
        "",
    ]
]
for r in RATIOS:
    row = [f"{r:g}"]
    for n in (7, 8):
        c = (1, r, n)
        rr, lo, hi = ratio_ci(knotted(c), m_of(c), knotted(SPH[n]), m_of(SPH[n]))
        row += ([f"{m_of(c):,}"] if n == 7 else []) + [
            fmt(knotted(c), m_of(c)),
            f"{rr:.3f} [{lo:.3f}, {hi:.3f}]",
        ]
    rows.append(row)
rows += [
    "mid",
    [
        "Sphere",
        f"{m_of(SPH[7]):,}",
        fmt(knotted(SPH[7]), m_of(SPH[7])),
        "1",
        fmt(knotted(SPH[8]), m_of(SPH[8])),
        "1",
    ],
]
write(
    "torus_knotted",
    "@{}lrllll@{}",
    "$r/R$ & $m$ ($n=7$) & $n=7$: $P(\\text{knotted})$ (\\%) & vs sphere & $n=8$: $P(\\text{knotted})$ (\\%) & vs sphere",
    rows,
    "\\footnotesize",
)

for fname, n, labs in (
    ("torus_types_n7", 7, LABELS[1:4]),
    ("torus_types_n8a", 8, LABELS[1:4]),
    ("torus_types_n8b", 8, LABELS[4:8]),
):
    rows = [
        [f"{r:g}"]
        + [fmt(CNT[(1, r, n)][LABELS.index(lab)], m_of((1, r, n))) for lab in labs]
        for r in RATIOS
    ]
    write(
        fname,
        "@{}l" + "l" * len(labs) + "@{}",
        "$r/R$ & " + " & ".join(TEX[label] for label in labs),
        rows,
        "\\footnotesize",
    )

cols = [(7, "$4_1$"), (8, "$3_1$"), (8, "$4_1$"), (8, "$5_1$"), (8, "$5_2$")]
rows = [
    [f"{r:g}"]
    + [fmt(CNT[(1, r, n)][CLASSES[n][k]].sum(), knotted((1, r, n))) for n, k in cols]
    + [fmt(knotted((1, r, 8)) - CNT[(1, r, 8)][1:8].sum(), knotted((1, r, 8)))]
    for r in RATIOS
]
rows += [
    "mid",
    ["Sphere"]
    + [fmt(CNT[SPH[n]][CLASSES[n][k]].sum(), knotted(SPH[n])) for n, k in cols]
    + [fmt(knotted(SPH[8]) - CNT[SPH[8]][1:8].sum(), knotted(SPH[8]))],
]
write(
    "torus_shares",
    "@{}lllllll@{}",
    "$r/R$ & $n=7$: $4_1$ & $n=8$: $3_1$ & $n=8$: $4_1$ & $n=8$: $5_1$ & $n=8$: $5_2$ & $n=8$: 6+ crossings",
    rows,
    "\\footnotesize",
)

with open("results/paired.csv", newline="") as input_file:
    paired_rows = list(csv.DictReader(input_file))
paired_knotted = {
    (int(row["n"]), float(row["r1"])): row
    for row in paired_rows
    if row["knot"] == "knotted"
}
rows = []
for r1, r2 in pairwise(RATIOS):
    row = [f"{r1:g} $\\to$ {r2:g}"]
    for n in (7, 8):
        comparison = paired_knotted[(n, r1)]
        row += [
            (
                f"{num(100 * float(comparison['diff']), 3)} "
                f"[{num(100 * float(comparison['low']), 3)}, "
                f"{num(100 * float(comparison['high']), 3)}]"
            ),
            f"{float(comparison['variance_reduction']):.1f}",
        ]
    rows.append(row)
write(
    "paired",
    "@{}lllll@{}",
    "Step & $n=7$: change (pp) & VR & $n=8$: change (pp) & VR",
    rows,
    "\\footnotesize",
)
vr = [float(row["variance_reduction"]) for row in paired_knotted.values()]
print(f"CRN variance reduction range: {min(vr):.1f} to {max(vr):.1f}")

# ---------- Monte Carlo outcomes ----------
rows = []
for n, labs in ((7, LABELS[1:4]), (8, LABELS[1:20])):
    configs = [config for config in CONFIGS if config[2] == n]
    sample_sizes = [m_of(config) for config in configs]
    for lab in ["knotted"] + labs:
        counts = [
            knotted(config) if lab == "knotted" else CNT[config][LABELS.index(lab)]
            for config in configs
        ]
        relative_widths = [
            relative_half_width(count, sample_size)
            for count, sample_size in zip(counts, sample_sizes)
        ]
        lo_s = f"{100 * min(relative_widths):.1f}"
        hi_s = f"{100 * max(relative_widths):.1f}"
        rr = (
            "undefined (some counts are 0)"
            if not np.isfinite(max(relative_widths))
            else lo_s
            if lo_s == hi_s
            else f"{lo_s} to {hi_s}"
        )
        rows.append(
            [
                f"$n={n}$" if lab == "knotted" else "",
                "$P(\\text{knotted})$" if lab == "knotted" else TEX[lab],
                f"{min(counts):,} to {max(counts):,}",
                rr,
            ]
        )
    rows.append("mid")
write(
    "precision",
    "@{}lllr@{}",
    " & Estimand & Count per configuration & Relative half width (\\%)",
    rows[:-1],
    "\\footnotesize",
)
print(
    "n=7 m range:",
    min(m_of(c) for c in CONFIGS if c[2] == 7),
    max(m_of(c) for c in CONFIGS if c[2] == 7),
)


# ---------- appendix: raw counts ----------
def cname(c):
    g, r, _n = c
    return (
        "Sphere"
        if g == 0
        else ["", "Torus", "Double torus", "Triple torus"][g] + f" {r:g}"
    )


for n, labs in ((7, LABELS[:4]), (8, LABELS[:-1])):
    cfgs = [SPH[n], (2, 0.5, n), (3, 0.5, n)] + TOR[n]
    rows = [
        [cname(c), f"{m_of(c):,}"]
        + [f"{CNT[c][LABELS.index(label)]:,}" for label in labs]
        for c in cfgs
    ]
    write(
        f"counts_n{n}",
        "@{}lr" + "r" * len(labs) + "@{}",
        "Surface & $m$ & " + " & ".join(TEX[label] for label in labs),
        rows,
        "\\scriptsize",
    )

# ---------- figures ----------
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e5e5e5",
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
    }
)


def errbar(ax, x, cfgs, scale, color, marker, **kw):
    y = np.array([knotted(c) / m_of(c) for c in cfgs]) * scale
    ci = np.array([wilson(knotted(c), m_of(c)) for c in cfgs]) * scale
    ax.errorbar(
        x,
        y,
        yerr=[y - ci[:, 0], ci[:, 1] - y],
        color=color,
        marker=marker,
        ms=4.5,
        lw=1.5,
        capsize=2,
        **kw,
    )


fig, axes = plt.subplots(1, 2, figsize=(7, 2.9))
for ax, n in zip(axes, (7, 8)):
    col, mk = SERIES[n]
    errbar(ax, RATIOS, TOR[n], 100, col, mk, label="torus")
    t = thin[str(n)]
    ax.errorbar(
        [0],
        [100 * t["p"]],
        yerr=[[100 * (t["p"] - t["low"])], [100 * (t["high"] - t["p"])]],
        color=col,
        marker=mk,
        mfc="white",
        ms=5,
        capsize=2,
        ls="none",
        label="cylinder limit ($r/R \\to 0$)",
    )
    errbar(
        ax, [0.47], [(2, 0.5, n)], 100, "#5c5c5c", "^", ls="none"
    )  # both at r/R = 0.5, offset
    errbar(
        ax, [0.53], [(3, 0.5, n)], 100, "#5c5c5c", "v", ls="none", mfc="white"
    )  # horizontally for visibility
    ax.axhline(100 * knotted(SPH[n]) / m_of(SPH[n]), color="#5c5c5c", ls="--", lw=1)
    ax.set(title=f"$n = {n}$", xlabel="$r/R$", xlim=(-0.03, 1.03))
axes[0].set_ylabel("$P(\\mathrm{knotted})$ (%)")
gray = {"color": "#5c5c5c", "ms": 5}
handles = [
    plt.Line2D([], [], marker="o", lw=1.5, **gray),
    plt.Line2D([], [], marker="o", mfc="white", ls="none", **gray),
    plt.Line2D([], [], marker="^", ls="none", **gray),
    plt.Line2D([], [], marker="v", mfc="white", ls="none", **gray),
    plt.Line2D([], [], ls="--", lw=1, color="#5c5c5c"),
]
fig.legend(
    handles,
    [
        "torus",
        "cylinder limit ($r/R \\to 0$)",
        "double torus",
        "triple torus",
        "sphere",
    ],
    loc="lower center",
    ncol=5,
    fontsize=7.5,
    frameon=False,
)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig("tex/figures/fig_torus.pdf")
plt.close(fig)

fig, ax = plt.subplots(figsize=(4.6, 2.9))
for n in (7, 8):
    col, mk = SERIES[n]
    rr = np.array(
        [ratio_ci(knotted(c), m_of(c), knotted(SPH[n]), m_of(SPH[n])) for c in TOR[n]]
    )
    ax.errorbar(
        RATIOS,
        rr[:, 0],
        yerr=[rr[:, 0] - rr[:, 1], rr[:, 2] - rr[:, 0]],
        color=col,
        marker=mk,
        ms=4.5,
        lw=1.5,
        capsize=2,
        label=f"$n = {n}$",
    )
    k = RATIOS.index(0.3)  # label where the curves are furthest apart
    ax.text(
        0.3,
        rr[k, 2] + 0.004 if n == 8 else rr[k, 1] - 0.004,
        f"$n={n}$",
        ha="center",
        va="bottom" if n == 8 else "top",
        fontsize=8,
        color="#3d3d3d",
    )
ax.set(
    xlabel="$r/R$",
    ylabel="$P_{\\mathrm{torus}} / P_{\\mathrm{sphere}}$ (knotted)",
    xlim=(-0.03, 1.03),
    ylim=(0.775, 0.945),
)
ax.legend(fontsize=8, frameon=False, loc="upper center")
fig.tight_layout()
fig.savefig("tex/figures/fig_ratio.pdf")
plt.close(fig)
print("wrote tex/tables and tex/figures")
