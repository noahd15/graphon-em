"""The midway report's key figure (Fig. 1), drawn at its placed size (0.72\linewidth = 3.96 in) so text prints at 8-9 pt; same data
and marks as figure_key.py (the proposal's key figure), from the confirmatory results (results/confirm_*.json, confirm_gibbs_*.json); no new runs.
  left   e per family, one bar per method, mean over the 3 seeds with a 95% t interval (H1: soft EM below the orderings
         and hard EM on sbm5 and ring)
  right  worst cut (relative to observed pairs x density; log axis) against e, the mean over the 3 seeds per family, an
         arrow from soft EM to the cut-norm E step started from it, a dashed line at the truth worst cut (mean over families;
         the truth has e = 0) (H2: cut-norm points sit left of soft EM, not lower)
  python3 figure_key_midway.py   -> writeup/figures/key_figure_postfix.{pdf,png}
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.lines import Line2D
import numpy as np
from scipy import stats

SRC = Path(__file__).resolve().parent            # src/: the scripts
ROOT = SRC.parent                                  # the repo: results/, writeup/, data/
R, OUT = ROOT / "results", ROOT / "writeup/figures"
FAMILIES = [("sbm5", "five-block"), ("ring", "ring"), ("smooth_decay", "smooth"), ("powerlaw", "power law")]
METHODS = [("soft EM", "soft EM", "#2a78d6"), ("cut-norm E step", "cut-norm E step", "#eb6834"), ("hard EM", "hard EM", "#1baf7a"),
           ("degree rank", "degree order", "#eda100"), ("fiedler rank", "Fiedler order", "#e87ba4"),
           ("angular rank", "angular order", "#008300"), ("Gibbs, S-K readout", "MCMC (S–K readout)", "#6250d6")]
MARKERS = dict(sbm5="o", ring="s", smooth_decay="^", powerlaw="D")
# family label: anchor (soft EM point or the arrow midpoint on the log axis), offset in pt, alignment
LABEL_AT = dict(sbm5=("soft", (5, 0), "left"), ring=("soft", (5, 0), "left"), smooth_decay=("soft", (-2, -9), "left"),
                powerlaw=("mid", (0, -13), "center"))
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def per_seed(fam, arm):
    if arm.startswith("Gibbs"):
        return np.array([s[arm] for s in json.load(open(R / f"confirm_gibbs_gph_{fam}_n300.json"))["per_seed"]])
    return np.array([s[arm]["e"] for s in json.load(open(R / f"confirm_gph_{fam}_n300.json"))["per_seed"]])


def ci(x):
    return stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
K = 0.72   # the 5.5 in version printed at 0.72 scale: marks are scaled by K so they print as they did
fig, (ax, bx) = plt.subplots(1, 2, figsize=(3.96, 2.29), layout="constrained", gridspec_kw=dict(width_ratios=[1.45, 1]))

width = 0.8 / len(METHODS)
for j, (arm, label, color) in enumerate(METHODS):
    xs = np.arange(len(FAMILIES)) + (j - (len(METHODS) - 1) / 2) * width
    e = [per_seed(f, arm) for f, _ in FAMILIES]
    ax.bar(xs, [x.mean() for x in e], width * 0.86, color=color, label=label, zorder=2)
    ax.errorbar(xs, [x.mean() for x in e], [ci(x) for x in e], fmt="none", ecolor=INK, elinewidth=0.8 * K, capsize=0, zorder=3)
ax.set_xticks(range(len(FAMILIES)), [name.replace("-", "-\n").replace(" ", "\n") for _, name in FAMILIES], color=INK)
ax.tick_params(axis="x", length=0)
ax.set_ylabel(r"$e = \|\hat P - P\|_F \,/\, \|P\|_F$")
ax.set_ylim(0, None)
ax.yaxis.grid(True, color=GRID, lw=0.6, zorder=0); ax.set_axisbelow(True)
ax.set_title("Recovery at the true $W$", loc="left", fontsize=8.5, color=INK)
fig.legend(ncol=3, frameon=False, fontsize=8, loc="outside lower center", handlelength=1, columnspacing=0.8, handletextpad=0.4,
           labelspacing=0.25)   # the methods, one legend for both panels (soft EM and cut-norm keep their colors on the right)

truth_cut = []
for fam, name in FAMILIES:   # one point per family and method: the mean over the 3 seeds
    d = json.load(open(R / f"confirm_gph_{fam}_n300.json"))
    cut = d["worst_cut_per_seed"]
    x0, x1 = np.mean([c["soft_before"] for c in cut]), np.mean([c["soft_after"] for c in cut])
    y0, y1 = per_seed(fam, "soft EM").mean(), per_seed(fam, "cut-norm E step").mean()
    truth_cut += [c["truth"] for c in cut]
    bx.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.1, shrinkA=3.5, shrinkB=3.5,
                                                        mutation_scale=7), zorder=2)
    bx.scatter([x0], [y0], marker=MARKERS[fam], s=24, color="#2a78d6", edgecolor="white", lw=0.5, zorder=3)
    bx.scatter([x1], [y1], marker=MARKERS[fam], s=24, color="#eb6834", edgecolor="white", lw=0.5, zorder=3)
    anchor, offset, ha = LABEL_AT[fam]
    at = (x0, y0) if anchor == "soft" else (np.sqrt(x0 * x1), (y0 + y1) / 2)
    bx.annotate(name.replace("-", "-\n").replace(" ", "\n"), at, xytext=offset, textcoords="offset points", fontsize=8, color=INK,
                ha=ha, va="center", linespacing=0.95)
truth_cut = float(np.mean(truth_cut))
bx.axvline(truth_cut, color=INK, lw=0.8, ls=(0, (3, 2)), zorder=1)
bx.text(truth_cut * 1.04, 0.5, "truth ($e = 0$)", transform=bx.get_xaxis_transform(), rotation=90, ha="left", va="center",
        fontsize=8, color=INK)
bx.set_xscale("log")
bx.set_xlim(0.005, 0.2); bx.set_ylim(0.18, 0.49)
bx.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
bx.set_xlabel("worst cut")
bx.set_ylabel("$e$")
bx.grid(True, which="major", color=GRID, lw=0.6, zorder=0); bx.set_axisbelow(True)
bx.set_title("Cut norm vs. error", loc="left", fontsize=8.5, color=INK)

fig.canvas.draw()   # everything drawn (labels, both legends) must lie inside the canvas: nothing cropped
tight, (w, h) = fig.get_tightbbox(), fig.get_size_inches()
assert tight.x0 >= -0.01 and tight.y0 >= -0.01 and tight.x1 <= w + 0.01 and tight.y1 <= h + 0.01, (tight, w, h)
OUT.mkdir(parents=True, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"key_figure_postfix.{ext}", dpi=300)
print(f"wrote {OUT}/key_figure_postfix.pdf, .png")
