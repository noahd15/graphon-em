"""Slide figure of the SNAP Facebook ego nets as confirm_facebook.py loads them (the nodes in <ego>.edges, ego dropped):
  (a) nodes per ego net, largest first, each bar annotated with its edge count (thousands); nets named by size rank, not by ego ID
      (the ego IDs are node IDs)
  (b) degree distribution pooled over the 10 nets (degree within the node's own net), log-log
  ./run.sh figure_facebook.py          -> writeup/figures/fig_facebook.png, nodes, edges, density per net and the degree
                                          range on stdout
"""
import os
from collections import Counter
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

SRC = Path(__file__).resolve().parent            # src/: the scripts
ROOT = SRC.parent                                  # the repo: results/, writeup/, data/
OUT = ROOT / "writeup/figures"
RAW = Path(os.environ.get("EGO_FACEBOOK", ROOT.parent / "graphdiff/third_party/SaGess/data/ego-facebook/raw/facebook"))
BAR, INK, MUTED = "#1E97CB", "#0b0b0b", "#52514e"


def ego_net(ego):
    """confirm_facebook.py's loader, verbatim."""
    g = nx.Graph(); g.add_edges_from(tuple(map(int, line.split())) for line in open(RAW / f"{ego}.edges"))
    g.remove_edges_from(nx.selfloop_edges(g))
    return nx.convert_node_labels_to_integers(g, ordering="sorted")


nets = sorted((ego_net(int(p.stem)) for p in RAW.glob("*.edges")), key=lambda g: -g.number_of_nodes())
nodes = np.array([g.number_of_nodes() for g in nets]); edges = np.array([g.number_of_edges() for g in nets])
degrees = np.concatenate([[d for _, d in g.degree()] for g in nets])
for k, (v, e) in enumerate(zip(nodes, edges), 1):
    print(f"net {k:2d}  nodes {v:5d}  edges {e:6d}  density {2 * e / (v * (v - 1)):.4f}")
print(f"all {len(nets)} nets: nodes {nodes.sum()}, edges {edges.sum()}; degree min {degrees.min()}, median {np.median(degrees):g}, max {degrees.max()}")

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 11,
                     "axes.labelsize": 11, "xtick.labelsize": 9, "ytick.labelsize": 9,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white", "axes.facecolor": "white"})
fig, (ax, bx) = plt.subplots(1, 2, figsize=(5.6, 2.6))
x = np.arange(1, len(nets) + 1)
ax.bar(x, nodes, width=0.7, color=BAR, zorder=2)
for xi, v, e in zip(x, nodes, edges):
    ax.text(xi, v + nodes.max() * 0.015, f"{e / 1000:.1f}k" if e >= 1000 else str(e), ha="center", va="bottom", fontsize=6.5, color=MUTED)
ax.set_xticks(x, [str(k) for k in x])
ax.set_xlabel("ego network"); ax.set_ylabel("nodes")
ax.set_ylim(0, nodes.max() * 1.12)

count = Counter(degrees.tolist())
d = np.array(sorted(count)); c = np.array([count[k] for k in d])
bx.scatter(d, c, s=8, color=BAR, linewidths=0, zorder=2)
bx.set_xscale("log"); bx.set_yscale("log")
bx.set_xticks([1, 10, 100], ["1", "10", "100"]); bx.set_yticks([1, 10, 100], ["1", "10", "100"])
bx.set_xlabel("degree"); bx.set_ylabel("number of nodes")

for a, tag in ((ax, "(a)"), (bx, "(b)")):
    a.text(-0.02, 1.02, tag, transform=a.transAxes, ha="right", va="bottom", fontsize=11, color=INK)
fig.tight_layout(w_pad=1.5)
OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "fig_facebook.png", dpi=300, bbox_inches="tight", facecolor="white")
print(f"wrote {OUT}/fig_facebook.png")
