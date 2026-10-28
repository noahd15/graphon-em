"""The proposal's key figure, from the confirmatory results (results/confirm_*.json, confirm_gibbs_*.json); no new runs.
  left   e per family, one bar per method, mean over the 3 seeds with a 95% t interval (H1: soft EM below the orderings
         and hard EM on sbm5 and ring)
  right  worst cut (relative to observed pairs x density) against e, one point per seed and family, soft EM joined to the
         cut-norm E step from it, true positions at e = 0 (H2: cut-norm points sit left of soft EM, not lower)
  python3 figure_key.py          -> writeup/figures/key_figure.{pdf,png}
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent
R, OUT = ROOT / "results", ROOT / "writeup/figures"
FAMILIES = [("sbm5", "five-block"), ("ring", "ring"), ("smooth_decay", "smooth"), ("powerlaw", "power law")]
METHODS = [("soft EM", "soft EM", "#2a78d6"), ("cut-norm E step", "cut-norm E step", "#eb6834"), ("hard EM", "hard EM", "#1baf7a"),
           ("degree rank", "degree order", "#eda100"), ("fiedler rank", "Fiedler order", "#e87ba4"),
           ("angular rank", "angular order", "#008300"), ("Gibbs, S-K readout", "MCMC (S–K readout)", "#6250d6")]
MARKERS = dict(sbm5="o", ring="s", smooth_decay="^", powerlaw="D")
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def per_seed(fam, arm):
    if arm.startswith("Gibbs"):
        return np.array([s[arm] for s in json.load(open(R / f"confirm_gibbs_gph_{fam}_n300.json"))["per_seed"]])
    return np.array([s[arm]["e"] for s in json.load(open(R / f"confirm_gph_{fam}_n300.json"))["per_seed"]])


def ci(x):
    return stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw=dict(width_ratios=[1.45, 1]))

width = 0.8 / len(METHODS)
for j, (arm, label, color) in enumerate(METHODS):
    xs = np.arange(len(FAMILIES)) + (j - (len(METHODS) - 1) / 2) * width
    e = [per_seed(f, arm) for f, _ in FAMILIES]
    ax.bar(xs, [x.mean() for x in e], width * 0.86, color=color, label=label, zorder=2)
    ax.errorbar(xs, [x.mean() for x in e], [ci(x) for x in e], fmt="none", ecolor=INK, elinewidth=0.8, capsize=0, zorder=3)
ax.set_xticks(range(len(FAMILIES)), [name for _, name in FAMILIES], color=INK)
ax.tick_params(axis="x", length=0)
ax.set_ylabel(r"$e = \|\hat P - P\|_F \,/\, \|P\|_F$")
ax.set_ylim(0, None)
ax.yaxis.grid(True, color=GRID, lw=0.6, zorder=0); ax.set_axisbelow(True)
ax.set_title("Position recovery at the true W (lower is better)", loc="left", fontsize=8.5, color=INK)
ax.legend(ncol=3, frameon=False, fontsize=6.8, loc="upper left", bbox_to_anchor=(0, -0.1), handlelength=1, columnspacing=1)

for fam, _ in FAMILIES:
    d = json.load(open(R / f"confirm_gph_{fam}_n300.json"))
    cut, soft, cutnorm = d["worst_cut_per_seed"], per_seed(fam, "soft EM"), per_seed(fam, "cut-norm E step")
    m = MARKERS[fam]
    for c, s, k in zip(cut, soft, cutnorm):
        bx.annotate("", (c["soft_after"], k), (c["soft_before"], s), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.6, shrinkA=3, shrinkB=3))
    bx.scatter([c["soft_before"] for c in cut], soft, marker=m, s=22, color="#2a78d6", edgecolor="white", lw=0.6, zorder=3)
    bx.scatter([c["soft_after"] for c in cut], cutnorm, marker=m, s=22, color="#eb6834", edgecolor="white", lw=0.6, zorder=3)
    bx.scatter([c["truth"] for c in cut], np.zeros(len(cut)), marker=m, s=22, facecolor="white", edgecolor=INK, lw=0.8, zorder=3)
bx.set_xlabel("worst cut / (observed pairs × density)")
bx.set_ylabel("$e$")
bx.set_xlim(0, None); bx.set_ylim(-0.03, None)
bx.grid(True, color=GRID, lw=0.6, zorder=0); bx.set_axisbelow(True)
bx.set_title("Cut norm vs. error, per seed", loc="left", fontsize=8.5, color=INK)
handles = [Line2D([], [], ls="", marker="o", color="#2a78d6", label="soft EM"),
           Line2D([], [], ls="", marker="o", color="#eb6834", label="cut-norm E step"),
           Line2D([], [], ls="", marker="o", mfc="white", mec=INK, label="true positions (overlap)")]
handles += [Line2D([], [], ls="", marker=MARKERS[f], color=MUTED, label=name) for f, name in FAMILIES]
bx.legend(handles=handles, ncol=3, frameon=False, fontsize=6.8, loc="upper left", bbox_to_anchor=(-0.05, -0.2), handlelength=1, columnspacing=0.8)

fig.tight_layout()
OUT.mkdir(parents=True, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"key_figure.{ext}", dpi=200, bbox_inches="tight")
print(f"wrote {OUT}/key_figure.pdf, .png")
