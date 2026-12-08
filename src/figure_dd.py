"""Slide figures of the DD protein graphs (dd_data.py), synthetic-slide style (figure_synthetic.py), no fitting:
  fig_dd_degree.png     each node's degree against its chain position t_i = (i + 0.5) / n, pooled over all 1,178 graphs:
                        a subsample of the nodes (jittered vertically, since degrees are integers), the binned mean and the
                        binned interquartile range
  fig_dd_adjacency.png  three graphs (the one closest to the median node count in the smallest, middle and largest size
                        buckets, ties to the median band fraction): row 1 rows and columns in ID (= chain) order, row 2 the
                        same graph under one random relabelling, as every method sees it
  ./run.sh figure_dd.py      -> writeup/figures/fig_dd_*.png, the binned means and the chosen graphs on stdout
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import networkx as nx
import numpy as np
from scipy.stats import spearmanr
from dd_data import BUCKETS, band_fraction, bucket_of, load_dd, shuffle

SRC = Path(__file__).resolve().parent            # src/: the scripts
ROOT = SRC.parent                                  # the repo: results/, writeup/, data/
OUT = ROOT / "writeup/figures"
EDGE, DOT, LINE, INK, MUTED = "#1E97CB", "#9AA5B1", "#E35E39", "#0b0b0b", "#52514e"
BINS, SUB, SEED, EXAMPLE_BUCKETS = 20, 20000, 0, (0, 2, 3)

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 11,
                     "axes.labelsize": 11, "axes.titlesize": 11, "xtick.labelsize": 9, "ytick.labelsize": 9,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white", "axes.facecolor": "white"})
graphs = load_dd()
rng = np.random.default_rng(SEED)

# degree vs position, pooled
t = np.concatenate([(np.arange(g.number_of_nodes()) + 0.5) / g.number_of_nodes() for g in graphs])
d = np.concatenate([np.array([g.degree(i) for i in range(g.number_of_nodes())], dtype=np.float64) for g in graphs])
edges = np.linspace(0, 1, BINS + 1); mid = (edges[:-1] + edges[1:]) / 2
which = np.minimum((t * BINS).astype(int), BINS - 1)
mean = np.array([d[which == k].mean() for k in range(BINS)])
q25, q75 = (np.array([np.percentile(d[which == k], q) for k in range(BINS)]) for q in (25, 75))
print(f"{len(graphs)} graphs, {len(t)} nodes; pooled Spearman(degree, position) {spearmanr(d, t)[0]:+.3f}")
print("binned mean degree (20 bins of t): " + " ".join(f"{m:.2f}" for m in mean))
fig, ax = plt.subplots(figsize=(4.6, 3.0))
s = rng.choice(len(t), SUB, replace=False)
ax.scatter(t[s], d[s] + rng.uniform(-0.3, 0.3, SUB), s=2, color=DOT, alpha=0.35, linewidths=0, zorder=1, rasterized=True)
ax.fill_between(mid, q25, q75, color=LINE, alpha=0.15, linewidth=0, zorder=2, label="interquartile range")
ax.plot(mid, mean, color=LINE, lw=2, zorder=3, label="binned mean")
ax.set_xlim(0, 1); ax.set_ylim(0, np.percentile(d, 99.5) + 1)
ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
ax.set_xlabel("chain position t = (i + 0.5) / n"); ax.set_ylabel("degree")
ax.legend(frameon=False, fontsize=9, loc="upper right", labelcolor=INK)
ax.set_title(f"DD, all {len(graphs):,} graphs (nodes subsampled)", color=INK)
fig.tight_layout()
OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "fig_dd_degree.png", dpi=300, bbox_inches="tight", facecolor="white")
print(f"wrote {OUT}/fig_dd_degree.png")

# adjacency in ID order vs shuffled
band_all = np.median([band_fraction(g) for g in graphs])
picks = []
for b in EXAMPLE_BUCKETS:
    sel = [g for g in graphs if bucket_of(g.number_of_nodes()) == b]
    med = np.median([g.number_of_nodes() for g in sel])
    picks.append(min(sel, key=lambda g: (abs(g.number_of_nodes() - med), abs(band_fraction(g) - band_all))))
fig, axes = plt.subplots(2, 3, figsize=(8.4, 5.6))
for j, g in enumerate(picks):
    n = g.number_of_nodes(); h = shuffle(g, np.random.default_rng((SEED, j)))
    lo, hi = BUCKETS[bucket_of(n)]
    print(f"example {j}: DD graph {g.graph['dd_index']}, n {n} (bucket {lo}-{hi - 1}), {g.number_of_edges()} edges, "
          f"band fraction ID order {band_fraction(g):.3f}, shuffled {band_fraction(h):.3f}")
    for i, (gg, row) in enumerate(((g, "ID order"), (h, "shuffled"))):
        ax = axes[i, j]
        ax.imshow(nx.to_numpy_array(gg, nodelist=range(n)), cmap=ListedColormap(["white", EDGE]), vmin=0, vmax=1, interpolation="none")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color(DOT); sp.set_linewidth(0.6)
        if i == 0:
            ax.set_title(f"n = {n}", color=INK)
        ax.text(0.98, 0.02, f"|i−j| ≤ 4: {band_fraction(gg):.0%}", transform=ax.transAxes, ha="right", va="bottom",
                fontsize=9, color=MUTED, bbox=dict(facecolor="white", edgecolor="none", pad=1.5, alpha=0.85))
fig.tight_layout(h_pad=0.8, w_pad=1.0)
x = axes[0, 0].get_position().x0 - 0.015
for ax, label in ((axes[0, 0], "Node ID order\n(chain order)"), (axes[1, 0], "Randomly\nrelabelled")):
    p = ax.get_position()
    fig.text(x, (p.y0 + p.y1) / 2, label, rotation=90, ha="right", va="center", color=INK, fontsize=11)
fig.savefig(OUT / "fig_dd_adjacency.png", dpi=300, bbox_inches="tight", facecolor="white")
print(f"wrote {OUT}/fig_dd_adjacency.png")
