"""Cheap test (Noah 10-01): does EM on the node ordering beat the Fiedler rank? CPU only, no training.

The prior is P_ij = s W(u_i, u_j) with u from a rank (positions.py). Hard EM: with W fixed, move each node to the
position that maximises its Bernoulli row likelihood given the others' positions (E step, random quarter of the nodes at
a time), then either re-spread the nodes evenly by the new order (`rank`, what the pipeline assumes) or keep the raw
argmax positions (`free`). Part 2 alternates that with a histogram refit of W (sort-and-smooth at the EM ranks): full EM.
Per graph, with s set so mean P is the graph's own density for every arm: bits per edge (-loglik / E / ln 2, lower is
better), lift (mean P on edges / density) and the share of true edges among the top kappa E pairs by P (kappa 4).
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 PYTHONPATH=. python3 em_order_probe.py [dataset] [record tag]
"""
import json, os, sys, time
from pathlib import Path
import numpy as np
import torch

from graphdiff.data import load_split
from graphdiff.estimators.sortsmooth import fit_sortsmooth
from graphdiff.graphon import P_MAX, density_scale_binned, eval_graphon_pairs, positions_matching_interpolate
from graphdiff.positions import degree_rank, fiedler_rank

ROOT = Path(__file__).resolve().parent
GD = Path(os.environ.get("GRAPHDIFF", ROOT.parent / "graphdiff")) / "results/misc/local_smoke"   # records of the paper code
dataset = sys.argv[1] if len(sys.argv) > 1 else "facebook"
record = sys.argv[2] if len(sys.argv) > 2 else "facebook_graphon_L2_recal_mnaug_k16_fiedler_T100_hm"
SWEEPS, M, KAPPA, N_CAP, OUTER = 5, 256, 4, 6000, 3
dev = torch.device("cpu")
torch.manual_seed(0)


def edges(g):
    e = torch.as_tensor(np.array(g.edges(), dtype=np.int64).reshape(-1, 2))
    return e[:, 0], e[:, 1]


def spread(rank, n, R):
    return positions_matching_interpolate(n, R, dev)[torch.as_tensor(rank)]


def P_rows(u_rows, u, W, s):
    return (eval_graphon_pairs(u_rows[:, None], u[None, :], W) * s).clamp(1e-12, P_MAX)


def score(g, u, W):
    """(bits per edge, lift, top kappa E recall) of the graph under s W(u, u), s at the graph's own density."""
    n, m = g.number_of_nodes(), g.number_of_edges()
    lo, hi = edges(g)
    s = density_scale_binned(u, W, 2 * m / (n * (n - 1)), max_upscale=1e6)
    p_edge = (eval_graphon_pairs(u[lo], u[hi], W) * s).clamp(1e-12, P_MAX)
    off, upper = 0.0, []
    for a in range(0, n, 1000):
        rows = P_rows(u[a:a + 1000], u, W, s)
        idx = torch.arange(a, min(a + 1000, n))
        rows[idx - a, idx] = 0   # no self pairs
        off += float(torch.log1p(-rows.double()).sum())
        upper.append(rows[torch.arange(n)[None, :] > idx[:, None]])
    loglik = float((torch.log(p_edge.double()) - torch.log1p(-p_edge.double())).sum()) + off / 2
    upper = torch.cat(upper)
    k = min(KAPPA * m, upper.numel())
    threshold = torch.topk(upper, k).values[-1]
    return -loglik / m / np.log(2), float(p_edge.mean()) / (2 * m / (n * (n - 1))), float((p_edge >= threshold).float().mean())


def e_step(g, u, W, free):
    """SWEEPS sweeps of row-likelihood argmax over M candidate positions, a random quarter of the nodes at a time."""
    n, m = g.number_of_nodes(), g.number_of_edges()
    lo, hi = edges(g)
    A = torch.sparse_coo_tensor(torch.stack([torch.cat([lo, hi]), torch.cat([hi, lo])]), torch.ones(2 * m), (n, n)).coalesce()
    cand = torch.linspace(0, 1, M)
    u = u.clone()
    for _ in range(SWEEPS):
        new = u.clone()
        for block in torch.randperm(n).chunk(4):
            s = density_scale_binned(new, W, 2 * m / (n * (n - 1)), max_upscale=1e6)
            C = P_rows(cand, new, W, s)                                        # (M, n): candidate position a against node j
            log_off = torch.log1p(-C)
            S = torch.sparse.mm(A, (torch.log(C) - log_off).T) + log_off.sum(1)[None, :]   # (n, M)
            new[block] = cand[S[block].argmax(1)]
        if free:
            u = new
        else:   # re-spread evenly in the new order, ties by the old order
            order = np.lexsort((u.numpy(), new.numpy()))
            rank = np.empty(n, dtype=np.int64); rank[order] = np.arange(n)
            u = spread(rank, n, W.size(0))
    return u


def table(name, rows):
    a = np.array(rows)
    print(f"  {name:34s} bits/edge {a[:, 0].mean():6.3f}   lift {a[:, 1].mean():6.2f}   top-{KAPPA}E recall {a[:, 2].mean():.3f}", flush=True)
    return a.mean(0).tolist()


train, test = load_split(dataset)
keep = lambda gs: [g for g in gs if 3 <= g.number_of_nodes() <= N_CAP and g.number_of_edges() > 0]   # noqa: E731
import networkx as nx
train, test = keep(train), keep([nx.convert_node_labels_to_integers(g) for g in test])
W0 = torch.tensor(json.load(open(GD / f"{record}.json"))["W_hat"])
R = W0.size(0)
print(f"{dataset}: {len(train)} train, {len(test)} test graphs (n <= {N_CAP}); W of {record} (R {R})", flush=True)
out, t0 = {}, time.time()

print("Part 1: the record's graphon W fixed, positions only")
for split_name, graphs in (("train", train), ("test", test)):
    print(f" {split_name}")
    fied = {id(g): fiedler_rank(g) for g in graphs}
    arms = {"degree rank": lambda g: spread(degree_rank(g), g.number_of_nodes(), R),
            "Fiedler rank (default)": lambda g: spread(fied[id(g)], g.number_of_nodes(), R),
            "Fiedler + EM, re-spread": lambda g: e_step(g, spread(fied[id(g)], g.number_of_nodes(), R), W0, False),
            "Fiedler + EM, free positions": lambda g: e_step(g, spread(fied[id(g)], g.number_of_nodes(), R), W0, True)}
    for name, fn in arms.items():
        out[f"fixedW/{split_name}/{name}"] = table(name, [score(g, fn(g), W0) for g in graphs])
    print(f"  [{time.time() - t0:.0f} s]", flush=True)

print("Part 2: full EM with a histogram graphon (sort-and-smooth refit at the EM ranks), scored on test")
ranks = {id(g): fiedler_rank(g) for g in train}
test_fied = {id(g): fiedler_rank(g) for g in test}
for outer in range(OUTER + 1):
    W = fit_sortsmooth(train, R, dev, "sample", rank_fn=lambda g: ranks[id(g)]).float()
    name = "sortsmooth W at Fiedler ranks" if outer == 0 else f"EM round {outer}"
    out[f"em/test/{name}/fiedler"] = table(name + ", test at Fiedler", [score(g, spread(test_fied[id(g)], g.number_of_nodes(), R), W) for g in test])
    out[f"em/test/{name}/em"] = table(name + ", test EM-placed", [score(g, e_step(g, spread(test_fied[id(g)], g.number_of_nodes(), R), W, False), W) for g in test])
    if outer < OUTER:
        for g in train:
            u = e_step(g, spread(ranks[id(g)], g.number_of_nodes(), R), W, False)
            order = np.lexsort((ranks[id(g)], u.numpy()))
            rank = np.empty(len(order), dtype=np.int64); rank[order] = np.arange(len(order))
            ranks[id(g)] = rank
    print(f"  [{time.time() - t0:.0f} s]", flush=True)
json.dump(out, open(ROOT / f"results/em_order_probe_{dataset}.json", "w"), indent=1)
