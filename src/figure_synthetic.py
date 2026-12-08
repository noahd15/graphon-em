"""Slide figure of the four synthetic families, one graph each (n = 300, seed 0, average degree 10), no new runs.
  row 1  the sampled adjacency, rows and columns in true-position order
  row 2  each node's degree against its true position t_i, with the expected degree (n - 1) d(t), d(t) = int W(t, s) ds
         for the calibrated W the sampler draws from (same interpolation, scale and clip)
The sampler is confirm.py's (graphdiff's split sampler, verbatim): node i sits at t_i = (i + 0.5) / n, so the true order
is the node label. Seeds as in confirm.py's seed 0, so this is the first graph of that seed's draw.
  ./run.sh figure_synthetic.py          -> writeup/figures/fig_synthetic.png, degree mean and std per family on stdout
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import networkx as nx
import numpy as np
import torch
import torch.nn.functional as F
from graphdiff import synthetic as sg

SRC = Path(__file__).resolve().parent            # src/: the scripts
ROOT = SRC.parent                                  # the repo: results/, writeup/, data/
OUT = ROOT / "writeup/figures"
FAMILIES = [("sbm5", "Five-block"), ("ring", "Ring"), ("smooth_decay", "Smooth"), ("powerlaw", "Power law")]
N, AVG_DEG, SEED, FINE = 300, 10.0, 0, 1000
EDGE, DOT, LINE, INK, MUTED = "#1E97CB", "#9AA5B1", "#E35E39", "#0b0b0b", "#52514e"


def sample_graph(w, n, avg_degree, rng):
    """graphdiff scripts/build_synthetic_graphon_splits.py's sampler, verbatim (as in confirm.py)."""
    p = F.interpolate(w[None, None], size=(n, n), mode="bilinear", align_corners=False)[0, 0].numpy().astype(np.float64)
    p = (p + p.T) / 2
    np.fill_diagonal(p, 0.0)
    p = np.clip(p * (avg_degree / (n - 1)) / (p.sum() / (n * (n - 1))), 0.0, 1.0)
    iu = np.triu_indices(n, k=1)
    hit = rng.random(iu[0].shape[0]) < p[iu]
    g = nx.Graph(); g.add_nodes_from(range(n)); g.add_edges_from(zip(iu[0][hit].tolist(), iu[1][hit].tolist()))
    return g


def expected_degree(w, n, avg_degree):
    """(n - 1) d(t) on a fine grid of t, d(t) = int min(1, c W(t, s)) ds with the sampler's scale c (set at n nodes);
    and the exact expected degree sum_j p_ij of the n nodes, to check the line against."""
    def interp(m):
        q = F.interpolate(w[None, None], size=(m, m), mode="bilinear", align_corners=False)[0, 0].numpy().astype(np.float64)
        return (q + q.T) / 2
    p = interp(n); np.fill_diagonal(p, 0.0)
    c = (avg_degree / (n - 1)) / (p.sum() / (n * (n - 1)))
    t = (np.arange(FINE) + 0.5) / FINE
    return t, (n - 1) * np.clip(c * interp(FINE), 0.0, 1.0).mean(1), np.clip(c * p, 0.0, 1.0).sum(1)


plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 11,
                     "axes.labelsize": 11, "axes.titlesize": 11, "xtick.labelsize": 9, "ytick.labelsize": 9,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white", "axes.facecolor": "white"})
fig, axes = plt.subplots(2, 4, figsize=(11.5, 3.3))
t_true = (np.arange(N) + 0.5) / N
for j, (fam, title) in enumerate(FAMILIES):
    w = sg.graphon(fam)
    g = sample_graph(w, N, AVG_DEG, np.random.default_rng((SEED, sg.names().index(fam))))
    order = np.argsort(t_true)                                        # the node labels, since t_i rises with i
    A = nx.to_numpy_array(g, nodelist=order.tolist())
    deg = A.sum(1)                                                    # in true-t order, like t_true[order]
    t, ed, ed_nodes = expected_degree(w, N, AVG_DEG)
    print(f"{title:<11} degree mean {deg.mean():6.2f}  std {deg.std(ddof=1):6.2f}  (min {deg.min():.0f}, max {deg.max():.0f}; "
          f"edges {g.number_of_edges()}; expected-degree line vs. exact sum_j p_ij: max gap {np.abs(np.interp(t_true[order], t, ed) - ed_nodes[order]).max():.2f})")

    ax = axes[0, j]
    ax.imshow(A, cmap=ListedColormap(["white", EDGE]), vmin=0, vmax=1, interpolation="none")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, color=INK)

    bx = axes[1, j]
    bx.scatter(t_true[order], deg, s=4, color=DOT, linewidths=0, zorder=2)
    bx.plot(t, ed, color=LINE, lw=2, zorder=3)
    bx.set_xlim(0, 1); bx.set_ylim(0, None)
    bx.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
    if j == 0:
        bx.set_xlabel("true position t"); bx.set_ylabel("degree")

fig.tight_layout(h_pad=0.6, w_pad=1.0)
x = axes[1, 0].get_position().x0 - 0.06                              # one column for both row labels, left of "degree"
for ax, label in ((axes[0, 0], "Sample, sorted\nby true t"), (axes[1, 0], "Degree vs.\ntrue position")):
    p = ax.get_position()
    fig.text(x, (p.y0 + p.y1) / 2, label, rotation=90, ha="right", va="center", color=INK, fontsize=11)
OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "fig_synthetic.png", dpi=300, bbox_inches="tight", facecolor="white")
print(f"wrote {OUT}/fig_synthetic.png")
