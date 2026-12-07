"""TU "DD" protein graphs (Dobson and Doig 2003; 1,178 graphs, nodes = amino acids, edge = within 6 A) as the real-data test
of H1. Loader, the size buckets and the shuffle, shared by confirm_dd.py, figure_dd.py and test_dd_shuffle.py.
  truth    node IDs follow the amino-acid chain, so node i of a graph (its rank within the graph) sits at t_i = (i + 0.5) / n:
           a band graphon (contacts near the diagonal), like ring without the wraparound
  shuffle  every graph is relabelled by its own random permutation (em_positions.py's relabel) before any method sees it;
           the truth is then read from g.graph["t"], never from the labels
  buckets  the contact band is a fixed number of residues wide, so in normalised position it narrows like 1/n and one W for
           all sizes is wrong: one W per size bucket, edges geometric (ratio 1.5) so the band width varies by at most 1.5x
           inside a bucket
Run as a script: the data checks on all graphs (band fraction in ID order vs shuffled, chain edges, degree CV,
Spearman(degree, position), the bucket counts) -> results/dd_checks.json and stdout.
  ./run.sh dd_data.py
"""
import json, os
from pathlib import Path
import networkx as nx
import numpy as np
from scipy.stats import spearmanr

SRC = Path(__file__).resolve().parent            # src/: the scripts
ROOT = SRC.parent                                  # the repo: results/, writeup/, data/
RAW = Path(os.environ.get("DD_RAW", ROOT.parent / "graphdiff/data/DD"))
BUCKETS = [(100, 150), (150, 225), (225, 338), (338, 507)]     # node count, [lo, hi)
BAND = 4                                                         # |i - j| <= BAND: a short-range (chain) contact


def load_dd():
    """All 1,178 graphs in file order, nodes 0..n-1 in ID order (= chain order), no self-loops, undirected."""
    gi = np.loadtxt(RAW / "DD_graph_indicator.txt", dtype=np.int64)
    A = np.loadtxt(RAW / "DD_A.txt", delimiter=",", dtype=np.int64) - 1
    assert np.all(np.diff(gi) >= 0) and np.all(gi[A[:, 0]] == gi[A[:, 1]])
    sizes = np.bincount(gi)[1:]
    start = np.concatenate([[0], np.cumsum(sizes)])
    u, v = np.minimum(A[:, 0], A[:, 1]), np.maximum(A[:, 0], A[:, 1])
    keep = u != v
    u, v, g_of = u[keep], v[keep], gi[u[keep]] - 1
    order = np.argsort(g_of, kind="stable")
    u, v, g_of = u[order], v[order], g_of[order]
    cuts = np.searchsorted(g_of, np.arange(len(sizes) + 1))
    graphs = []
    for k, n in enumerate(sizes):
        g = nx.Graph(); g.add_nodes_from(range(int(n)))
        g.add_edges_from(zip((u[cuts[k]:cuts[k + 1]] - start[k]).tolist(), (v[cuts[k]:cuts[k + 1]] - start[k]).tolist()))
        g.graph["dd_index"] = k
        graphs.append(g)
    return graphs


def shuffle(g, rng):
    """em_positions.py's relabel (which cannot be imported without running that script), for a DD graph: node v becomes
    pi[v], pi = rng.permutation(n); nodes inserted and edges listed in the new label order, so nothing downstream (degree
    and Fiedler ranks break ties by label, networkx iterates in insertion order) sees the ID order. The truth by new label
    in h.graph["t"], pi in h.graph["perm"], the DD index carried."""
    n = g.number_of_nodes(); pi = rng.permutation(n)
    h = nx.Graph(); h.add_nodes_from(range(n))
    h.add_edges_from(sorted((min(pi[u], pi[v]), max(pi[u], pi[v])) for u, v in g.edges()))
    t = np.empty(n); t[pi] = (np.arange(n) + 0.5) / n
    h.graph.update(t=t, perm=pi, dd_index=g.graph.get("dd_index"))
    return h


def bucket_of(n):
    for b, (lo, hi) in enumerate(BUCKETS):
        if lo <= n < hi:
            return b
    return None


def band_fraction(g, labels=None, band=BAND):
    """Fraction of edges with |label_i - label_j| <= band (labels default to the node IDs)."""
    e = np.array(g.edges(), dtype=np.int64)
    lab = np.arange(g.number_of_nodes()) if labels is None else np.asarray(labels)
    return float(np.mean(np.abs(lab[e[:, 0]] - lab[e[:, 1]]) <= band))


def band_chance(n, band=BAND):
    """Expected band fraction under a uniformly random labelling: the share of all pairs within band of each other."""
    return sum(n - d for d in range(1, band + 1)) / (n * (n - 1) / 2)


def node_stats(g):
    """Per graph: degree CV (sd / mean, ddof 1), Spearman(degree, ID position), fraction of consecutive IDs joined."""
    n = g.number_of_nodes()
    d = np.array([g.degree(i) for i in range(n)], dtype=np.float64)
    chain = np.mean([g.has_edge(i, i + 1) for i in range(n - 1)])
    return float(d.std(ddof=1) / d.mean()), float(spearmanr(d, np.arange(n))[0]), float(chain)


def quantiles(x):
    x = np.asarray(x, dtype=np.float64)
    q = np.percentile(x, [0, 5, 25, 50, 75, 95, 100])
    return dict(mean=float(x.mean()), sd=float(x.std(ddof=1)), min=q[0], p5=q[1], p25=q[2], median=q[3], p75=q[4], p95=q[5], max=q[6])


if __name__ == "__main__":
    graphs = load_dd()
    rng = np.random.default_rng(0)
    rows = []
    for g in graphs:
        n = g.number_of_nodes()
        cv, rho, chain = node_stats(g)
        rows.append(dict(n=n, band_id=band_fraction(g), band_shuffled=band_fraction(g, rng.permutation(n)), band_chance=band_chance(n),
                         degree_cv=cv, spearman_degree_position=rho, chain_edges=chain,
                         components=nx.number_connected_components(g), bucket=bucket_of(n)))
    keys = ["n", "band_id", "band_shuffled", "band_chance", "degree_cv", "spearman_degree_position", "chain_edges", "components"]
    summary = {"all": {k: quantiles([r[k] for r in rows]) for k in keys}}
    for b, (lo, hi) in enumerate(BUCKETS):
        sel = [r for r in rows if r["bucket"] == b]
        summary[f"{lo}-{hi - 1}"] = dict(graphs=len(sel), **{k: quantiles([r[k] for r in sel]) for k in keys})
    summary["outside buckets"] = dict(below=sum(r["n"] < BUCKETS[0][0] for r in rows), above=sum(r["n"] >= BUCKETS[-1][1] for r in rows))
    print(f"DD: {len(graphs)} graphs, {sum(r['n'] for r in rows)} nodes, {sum(g.number_of_edges() for g in graphs)} edges")
    fmt = lambda s: f"mean {s['mean']:.3f}  [min {s['min']:.3f}, p5 {s['p5']:.3f}, p25 {s['p25']:.3f}, median {s['median']:.3f}, p75 {s['p75']:.3f}, p95 {s['p95']:.3f}, max {s['max']:.3f}]"
    for name, s in summary.items():
        if name == "outside buckets":
            print(f"outside the buckets: {s['below']} graphs below {BUCKETS[0][0]} nodes, {s['above']} at or above {BUCKETS[-1][1]}")
            continue
        print(f"{name}" + (f": {s['graphs']} graphs" if "graphs" in s else ""))
        for k in keys:
            print(f"  {k:26s} {fmt(s[k])}")
    print(f"  graphs with band fraction (ID order) below 0.2: {sum(r['band_id'] < 0.2 for r in rows)};  shuffled above 0.1: "
          f"{sum(r['band_shuffled'] > 0.1 for r in rows)};  chain edges below 0.9: {sum(r['chain_edges'] < 0.9 for r in rows)};  "
          f"Spearman(degree, position) > 0: {sum(r['spearman_degree_position'] > 0 for r in rows)}")
    json.dump(dict(summary=summary, per_graph=rows, config=dict(band=BAND, buckets=BUCKETS, raw=str(RAW))),
              open(ROOT / "results/dd_checks.json", "w"), indent=1)
