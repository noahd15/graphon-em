"""Scaling figure, from the scaling results (results/confirm_gph_*_n300{_n100,,_n1000}.json and
confirm_learned_gph_*_n300{_ktrain1,_ktrain5,,_ktrain20}.json); no new runs.
  left   e against n at the true W (density fixed), soft EM and the cut-norm E step from it, mean over 3 seeds with a
         95% t interval
  right  e against the number of training graphs K with W learned, the likelihood and the cut-norm loop
  python3 figure_scaling.py          -> writeup/figures/scaling.{pdf,png}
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
MARKERS = dict(sbm5="o", ring="s", smooth_decay="^", powerlaw="D")
SOFT, CUT = "#2a78d6", "#eb6834"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
NS = [(100, "_n100"), (300, ""), (1000, "_n1000")]
KS = [(1, "_ktrain1"), (5, "_ktrain5"), (10, ""), (20, "_ktrain20")]


def ci(x):
    return stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def series(xs, load):
    e = [np.array(load(suffix)) for _, suffix in xs]
    return np.array([x for x, _ in xs]), np.array([v.mean() for v in e]), np.array([ci(v) for v in e])


plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 2.9))
for fam, _ in FAMILIES:
    m = MARKERS[fam]
    for arm, color, ls in (("soft EM", SOFT, "-"), ("cut-norm E step", CUT, "--")):
        x, y, h = series(NS, lambda s: [p[arm]["e"] for p in json.load(open(R / f"confirm_gph_{fam}_n300{s}.json"))["per_seed"]])
        ax.errorbar(x, y, h, color=color, ls=ls, lw=1.2, marker=m, ms=4.5, mec="white", mew=0.6, elinewidth=0.8, capsize=0, zorder=3)
    for arm, color, ls in (("likelihood", SOFT, "-"), ("cut-norm", CUT, "--")):
        x, y, h = series(KS, lambda s: [p[arm]["e"] for p in json.load(open(R / f"confirm_learned_gph_{fam}_n300{s}.json"))["per_seed"]])
        bx.errorbar(x, y, h, color=color, ls=ls, lw=1.2, marker=m, ms=4.5, mec="white", mew=0.6, elinewidth=0.8, capsize=0, zorder=3)
ax.set_xscale("log"); ax.set_xticks([100, 300, 1000], ["100", "300", "1000"]); ax.minorticks_off()
ax.set_xlabel("nodes per graph n (true W, density fixed)")
ax.set_ylabel(r"$e = \|\hat P - P\|_F \,/\, \|P\|_F$")
ax.set_title("True W: more nodes", loc="left", fontsize=8.5, color=INK)
bx.set_xscale("log"); bx.set_xticks([1, 5, 10, 20], ["1", "5", "10", "20"]); bx.minorticks_off()
bx.set_xlabel("training graphs K (W learned, n = 300)")
bx.set_ylabel("$e$")
bx.set_title("Learned W: more training graphs", loc="left", fontsize=8.5, color=INK)
for a in (ax, bx):
    a.set_ylim(0, None)
    a.grid(True, color=GRID, lw=0.6, zorder=0); a.set_axisbelow(True)
handles = [Line2D([], [], color=SOFT, lw=1.2, label="soft EM / likelihood loop"),
           Line2D([], [], color=CUT, lw=1.2, ls="--", label="cut-norm E step / cut-norm loop")]
handles += [Line2D([], [], ls="", marker=MARKERS[f], color=MUTED, label=name) for f, name in FAMILIES]
fig.legend(handles=handles, ncol=6, frameon=False, fontsize=6.8, loc="upper center", bbox_to_anchor=(0.5, 0.02), handlelength=1.8, columnspacing=1)
fig.tight_layout()
OUT.mkdir(parents=True, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"scaling.{ext}", dpi=200, bbox_inches="tight")
print(f"wrote {OUT}/scaling.pdf, .png")
