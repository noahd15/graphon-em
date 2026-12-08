"""Slide figures of the college football seasons (football_data.py), DD-figure style (figure_dd.py), no fitting:
  fig_football_degree.png     each team-season's degree (distinct FBS opponents in the regular season) by conference,
                              pooled over SEASONS: jittered dots and the conference mean; independents last
  fig_football_adjacency.png  one season (SEASON, default 2019): rows and columns in conference order (block edges marked),
                              and the same graph under one random relabelling, as every method sees it
  ./run.sh figure_football.py      -> writeup/figures/fig_football_*.png, the per-conference degree means on stdout
"""
import os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import networkx as nx
import numpy as np
from football_data import INDEP, SEASONS, layout, season_graph, set_truth, shuffle

SRC = Path(__file__).resolve().parent            # src/: the scripts
ROOT = SRC.parent                                  # the repo: results/, writeup/, data/
OUT = ROOT / "writeup/figures"
EDGE, DOT, LINE, INK, MUTED = "#1E97CB", "#9AA5B1", "#E35E39", "#0b0b0b", "#52514e"
SEASON, SEED = int(os.environ.get("SEASON", 2019)), 0
SHORT = {"American Athletic": "AAC", "Conference USA": "C-USA", "Mid-American": "MAC", "Mountain West": "MWC", "Sun Belt": "Sun Belt",
         INDEP: "Indep.", "Big Ten": "Big Ten", "Big 12": "Big 12", "Pac-12": "Pac-12", "SEC": "SEC", "ACC": "ACC"}

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 11,
                     "axes.labelsize": 11, "axes.titlesize": 11, "xtick.labelsize": 9, "ytick.labelsize": 9,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white", "axes.facecolor": "white"})
graphs = {y: season_graph(y) for y in SEASONS}
rng = np.random.default_rng(SEED)

# degree by conference, pooled over seasons
confs = sorted({c for g in graphs.values() for c in g.graph["conf"]} - {INDEP}) + [INDEP]
deg = {c: [] for c in confs}
for g in graphs.values():
    for i, c in enumerate(g.graph["conf"]):
        deg[c].append(g.degree(i))
allD = np.concatenate([deg[c] for c in confs]).astype(float)
print(f"{len(graphs)} seasons, {len(allD)} team-seasons; degree mean {allD.mean():.2f}, CV {allD.std(ddof=1) / allD.mean():.3f}")
print("mean degree by conference: " + ", ".join(f"{SHORT[c]} {np.mean(deg[c]):.2f}" for c in confs))
fig, ax = plt.subplots(figsize=(6.4, 3.0))
for k, c in enumerate(confs):
    d = np.asarray(deg[c], dtype=float)
    ax.scatter(k + rng.uniform(-0.28, 0.28, len(d)), d + rng.uniform(-0.18, 0.18, len(d)), s=7, color=DOT, alpha=0.6, linewidths=0, zorder=1)
    ax.plot([k - 0.32, k + 0.32], [d.mean()] * 2, color=LINE, lw=2, zorder=3, solid_capstyle="round")
ax.axhline(allD.mean(), color=MUTED, lw=0.6, ls=(0, (3, 3)), zorder=0)
ax.set_xticks(range(len(confs)), [SHORT[c] for c in confs], rotation=35, ha="right")
ax.set_xlim(-0.6, len(confs) - 0.4); ax.set_ylim(allD.min() - 1, allD.max() + 1)
ax.set_ylabel("degree (FBS opponents)")
ax.set_title(f"FBS regular seasons {SEASONS[0]}–{SEASONS[-1]}: degree by conference (bar = mean; dashed = overall)", color=INK, fontsize=10)
fig.tight_layout()
OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "fig_football_degree.png", dpi=300, bbox_inches="tight", facecolor="white")
print(f"wrote {OUT}/fig_football_degree.png")

# adjacency, conference order vs shuffled
g = set_truth(graphs[SEASON], layout([graphs[SEASON]]))
n = g.number_of_nodes()
order = np.argsort(g.graph["t"], kind="stable")
h = shuffle(g, np.random.default_rng((SEED, SEASON)))
A_conf = nx.to_numpy_array(g, nodelist=order.tolist())
A_shuf = nx.to_numpy_array(h, nodelist=range(n))
blocks = np.asarray(g.graph["block"])[order]
cuts = np.flatnonzero(np.diff(blocks)) + 0.5
names = list(layout([graphs[SEASON]]))
mids = [np.flatnonzero(blocks == k).mean() for k in range(len(names))]
fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.4))
for ax, A, title in ((axes[0], A_conf, "Conference order"), (axes[1], A_shuf, "Randomly relabelled (as the methods see it)")):
    ax.imshow(A, cmap=ListedColormap(["white", EDGE]), vmin=0, vmax=1, interpolation="none")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_color(DOT); sp.set_linewidth(0.6)
    ax.set_title(title, color=INK)
for c in cuts:
    axes[0].axhline(c, color=DOT, lw=0.4); axes[0].axvline(c, color=DOT, lw=0.4)
axes[0].set_yticks(mids, [SHORT[c] for c in names], fontsize=7)
axes[0].tick_params(axis="y", length=0)
inside = np.mean([g.graph["conf"][u] == g.graph["conf"][v] and g.graph["conf"][u] != INDEP for u, v in g.edges()])
fig.suptitle(f"{SEASON} FBS regular season: {n} teams, {g.number_of_edges()} edges, {inside:.0%} of them inside a conference", color=INK, fontsize=11)
fig.tight_layout()
fig.savefig(OUT / "fig_football_adjacency.png", dpi=300, bbox_inches="tight", facecolor="white")
print(f"wrote {OUT}/fig_football_adjacency.png")
