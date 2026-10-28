"""Class project (Noah 10-02): learn the node spacing. CPU only, no denoiser, off the paper's path.

em_order_probe.py found that EM helps only when nodes may leave the even spacing (test top-4E recall 0.244 -> 0.395), but
it scored positions on the edges they were fitted on. Here the latent-position model is explicit and scored held out:
  u_i ~ pi (a histogram over M candidate positions, pooled over the training graphs),  A_ij ~ Bernoulli(s W(u_i, u_j)).
A graphon is defined up to measure-preserving maps of [0,1], so (W, pi) is the same model as (W', uniform) with
W'(x, y) = W(F^-1(x), F^-1(y)), F the CDF of pi: learning pi is learning a warped graphon ("implied W" below).
Hard EM: E step = per node MAP position (Bernoulli row likelihood + log pi), M step = pi from the occupied positions and,
in the "W and pi" chain, W as edges over density-weighted pairs per grid cell; the "pi only" chain keeps the starting W.
Scores per arm, on the test graphs:
  masked    HOLD of each graph's pairs are hidden, positions are fitted on the rest; bits per held-out edge and the
            share of held-out edges among the top kappa E_held held-out pairs
  generate  n positions (even, or iid from pi), a graph from s W at the test graph's density, no test edge used;
            degree W1 / mean degree and |transitivity difference| against the test graph
  recovery  gph_<family>_n<size> datasets only (graphdiff/synthetic.py: positions were drawn uniformly, so the true pi is
            uniform): degree-sorted and spectral error of the implied W against the true graphon, and TV(pi, uniform)
Pass rule, fixed before the run: a chain's last round beats the even Fiedler arm on masked bits AND generated degree W1.
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 PYTHONPATH=. python3 em_spacing.py [dataset] [START]
START: record:<graphdiff results/misc/local_smoke tag> (its W_hat; the facebook default is the k16 T100 record), sortsmooth (fit here at
degree rank), mnaug (the existing prior_L0_mnaug fit of a gph family, 09-21 code). ROUNDS=k (4), CHAINS="pi only,W and pi".
Facebook 10-02 (record W): even Fiedler 9.27 bits / recall 0.241 / degree W1 0.610; pi only 6.32 / 0.363 / 0.250, stable
over 8 rounds but collapsed to 14 occupied positions; W and pi 5.95 / 0.488 / 0.710 at round 3 and worse after.
"""
import json, os, re, sys, time
from pathlib import Path
import networkx as nx
import numpy as np
import torch
from scipy.stats import wasserstein_distance

from graphdiff import synthetic as sg
from graphdiff.data import load_split
from graphdiff.estimators.sortsmooth import fit_sortsmooth
from graphdiff.graphon import P_MAX, density_scale_binned, eval_graphon_pairs, positions_matching_interpolate
from graphdiff.positions import degree_rank, fiedler_rank

ROOT = Path(__file__).resolve().parent
GD = Path(os.environ.get("GRAPHDIFF", ROOT.parent / "graphdiff")) / "results/misc/local_smoke"   # records of the paper code
L = ROOT / "results"
dataset = sys.argv[1] if len(sys.argv) > 1 else "facebook"
START = sys.argv[2] if len(sys.argv) > 2 else ("record:facebook_graphon_L2_recal_mnaug_k16_fiedler_T100_hm" if dataset == "facebook" else "sortsmooth")
SWEEPS, M, KAPPA, N_CAP, ROUNDS, HOLD, PSEUDO, R = 5, 256, 4, int(os.environ.get("N_CAP", 6000)), int(os.environ.get("ROUNDS", 4)), 0.1, 5.0, 64
CHAINS = os.environ.get("CHAINS", "pi only,W and pi").split(",")
QUICK = int(os.environ.get("QUICK", 0))     # smoke: that many train and test graphs
dev = torch.device("cpu")
torch.manual_seed(0)
cand = torch.linspace(0, 1, M)
family = re.match(r"gph_(.+)_n\d+$", dataset)
family = family.group(1) if family else None


def edge_index(g):
    e = np.sort(np.array(g.edges(), dtype=np.int64).reshape(-1, 2), axis=1)
    return torch.as_tensor(e[:, 0]), torch.as_tensor(e[:, 1])


def spread(rank, n, R):
    return positions_matching_interpolate(n, R, dev)[torch.as_tensor(rank)]


def P_rows(u_rows, u, W, s):
    return (eval_graphon_pairs(u_rows[:, None], u[None, :], W) * s).clamp(1e-12, P_MAX)


def e_step(lo, hi, n, density, u, W, log_pi, hidden=None):
    """SWEEPS sweeps of per-node MAP over the M candidates, a random quarter of the nodes at a time; positions stay free.
    hidden (n, n) float 0/1 symmetric: pairs left out of the likelihood."""
    A = torch.sparse_coo_tensor(torch.stack([torch.cat([lo, hi]), torch.cat([hi, lo])]), torch.ones(2 * len(lo)), (n, n)).coalesce()
    u = u.clone()
    for _ in range(SWEEPS):
        for block in torch.randperm(n).chunk(4):
            s = density_scale_binned(u, W, density, max_upscale=1e6)
            C = P_rows(cand, u, W, s)                                         # (M, n): candidate a against node j
            log_off = torch.log1p(-C)
            off = log_off.sum(1)[None, :] if hidden is None else log_off.sum(1)[None, :] - hidden[block] @ log_off.T
            S = torch.sparse.mm(A, (torch.log(C) - log_off).T)[block] + off + log_pi[None, :]
            u[block] = cand[S.argmax(1)]
    return u


def m_step_pi(us):
    """Each graph's occupancy of the M candidates, graphs weighted equally, a half count per candidate of smoothing."""
    share = torch.stack([(torch.bincount((u * (M - 1)).round().long(), minlength=M).float() + 0.5 / M) / (len(u) + 0.5) for u in us]).mean(0)
    return share / share.sum()


def m_step_W(graphs, us, W_prev):
    """W_ab = edges between cells a, b / density-weighted pairs, pooled; PSEUDO expected edges of the previous W per cell."""
    num, den = torch.zeros(R, R, dtype=torch.float64), torch.zeros(R, R, dtype=torch.float64)
    for (lo, hi, n, density), u in zip(graphs, us):
        cell = (u * (R - 1)).round().long()
        num.view(-1).index_add_(0, torch.cat([cell[lo] * R + cell[hi], cell[hi] * R + cell[lo]]), torch.ones(2 * len(lo), dtype=torch.float64))
        c = torch.bincount(cell, minlength=R).double()
        den += density * (c[:, None] * c[None, :] - torch.diag(c))
    return ((num + PSEUDO * W_prev.double()) / (den + PSEUDO)).float()


def implied_W(W, pi):
    """W'(x, y) = W(F^-1(x), F^-1(y)) on the R grid: the graphon that pi-spaced nodes see, at uniform positions."""
    if pi is None:
        return W
    x = (torch.arange(R) + 0.5) / R
    q = cand[torch.searchsorted(pi.cumsum(0), x).clamp(max=M - 1)]
    return eval_graphon_pairs(q[:, None], q[None, :], W)


def masked_graph(g, gen):
    """Hide HOLD of the pairs. Returns the observed edges, the hidden pairs with their labels, and the float mask."""
    n = g.number_of_nodes()
    lo, hi = edge_index(g)
    upper = torch.triu(torch.rand(n, n, generator=gen) < HOLD, 1)
    keep = ~upper[lo, hi]
    A = torch.zeros(n, n, dtype=torch.bool); A[lo, hi] = True
    h_lo, h_hi = upper.nonzero(as_tuple=True)
    observed_pairs = n * (n - 1) / 2 - len(h_lo)
    g_obs = nx.Graph(); g_obs.add_nodes_from(range(n)); g_obs.add_edges_from(zip(lo[keep].tolist(), hi[keep].tolist()))
    return dict(n=n, lo=lo[keep], hi=hi[keep], density=float(keep.sum()) / observed_pairs, h_lo=h_lo, h_hi=h_hi, y=A[h_lo, h_hi],
                hidden=(upper | upper.T).float(), g_obs=g_obs, full_density=2 * len(lo) / (n * (n - 1)),
                degrees=np.array([d for _, d in sorted(g.degree())], dtype=float), transitivity=nx.transitivity(g))


def masked_score(t, u, W):
    s = density_scale_binned(u, W, t["density"], max_upscale=1e6)
    p = (eval_graphon_pairs(u[t["h_lo"]], u[t["h_hi"]], W) * s).clamp(1e-12, P_MAX).double()
    y, held = t["y"], int(t["y"].sum())
    bits = -float(torch.log(p[y]).sum() + torch.log1p(-p[~y]).sum()) / max(held, 1) / np.log(2)
    top = torch.topk(p, min(KAPPA * held, len(p))).indices
    return bits, float(y[top].sum()) / max(held, 1)


def generate_score(t, u, W, gen):
    """A graph from s W(u, u) at the test graph's density against the test graph: degree W1 / mean degree, |transitivity diff|."""
    n = t["n"]
    s = density_scale_binned(u, W, t["full_density"], max_upscale=1e6)
    A = torch.triu(torch.rand(n, n, generator=gen) < P_rows(u, u, W, s), 1).float()
    A = A + A.T
    d = A.sum(1)
    transitivity = float(((A @ A) * A).sum() / (d * (d - 1)).sum().clamp(min=1))
    return wasserstein_distance(t["degrees"], d.numpy()) / t["degrees"].mean(), abs(transitivity - t["transitivity"]), float((d == 0).float().mean())


def evaluate(name, W, log_pi, pi, start):
    """start(t) -> starting positions on the observed graph; log_pi None = keep them (no E step); pi None = even spacing at generation."""
    gen = torch.Generator().manual_seed(1)
    rows = []
    for t in tests:
        u = start(t)
        if log_pi is not None:
            u = e_step(t["lo"], t["hi"], t["n"], t["density"], u, W, log_pi, t["hidden"])
        u_gen = spread(np.arange(t["n"]), t["n"], R) if pi is None else cand[torch.multinomial(pi, t["n"], replacement=True, generator=gen)]
        rows.append(masked_score(t, u, W) + generate_score(t, u_gen, W, gen))
    a = np.array(rows).mean(0)
    row = dict(masked_bits=a[0], masked_recall=a[1], gen_degree_w1=a[2], gen_transitivity_diff=a[3], gen_isolated=a[4])
    line = (f"  {name:34s} masked bits/edge {a[0]:6.3f}  top-{KAPPA}E recall {a[1]:.3f} | generated degree W1/mean {a[2]:.3f}  "
            f"transitivity diff {a[3]:.3f}  isolated {a[4]:.3f}")
    if family:
        Wi = implied_W(W, pi)
        row.update(recovery_degree=sg.recovery_error(Wi, family), recovery_spectral=sg.spectral_recovery_error(Wi, family),
                   pi_tv_uniform=0.0 if pi is None else float((pi - 1 / M).abs().sum() / 2))
        rd = "  n/a " if row["recovery_degree"] is None else f"{row['recovery_degree']:.3f}"
        line += f" | recovery degree-sorted {rd} spectral {row['recovery_spectral']:.4f}  TV(pi, uniform) {row['pi_tv_uniform']:.3f}"
    print(line + f"   [{time.time() - t0:.0f} s]", flush=True)
    out[name] = row


train, test = load_split(dataset)
keep = lambda gs: [nx.convert_node_labels_to_integers(g) for g in gs if 3 <= g.number_of_nodes() <= N_CAP and g.number_of_edges() > 0]   # noqa: E731
train, test = keep(train), keep(test)
if QUICK:
    train, test = train[:QUICK], test[:QUICK]
if START.startswith("record:"):
    W0 = torch.tensor(json.load(open(GD / f"{START[7:]}.json"))["W_hat"])
elif START == "mnaug":
    W0 = torch.tensor(json.load(open(GD / f"{dataset}_prior_L0_mnaug.json"))["W_hat"])
else:
    W0 = fit_sortsmooth(train, R, dev, "sample", rank_fn=degree_rank)
assert W0.size(0) == R, W0.shape
W0 = W0 / W0.mean()
print(f"{dataset}: {len(train)} train, {len(test)} test graphs (n <= {N_CAP}); W from {START} (R {R}); {HOLD:.0%} of test pairs hidden"
      + (f"; true graphon {family}" if family else ""), flush=True)
out, t0 = {}, time.time()
gen0 = torch.Generator().manual_seed(0)
tests = [masked_graph(g, gen0) for g in test]
fiedler_start = lambda t: spread(fiedler_rank(t["g_obs"]), t["n"], R)   # noqa: E731
uniform = torch.full((M,), -np.log(M))

evaluate("degree rank, even", W0, None, None, lambda t: spread(degree_rank(t["g_obs"]), t["n"], R))
evaluate("Fiedler rank, even (default)", W0, None, None, fiedler_start)
graphs = [edge_index(g) + (g.number_of_nodes(), 2 * g.number_of_edges() / (g.number_of_nodes() * (g.number_of_nodes() - 1))) for g in train]
u_init = [spread(fiedler_rank(g), g.number_of_nodes(), R) for g in train]
history, passed = {}, {}
for chain in CHAINS:
    W, log_pi, us = W0, uniform, u_init
    for r in range(1, ROUNDS + 1):
        us = [e_step(*graph, u, W, log_pi) for graph, u in zip(graphs, us)]
        pi = m_step_pi(us)
        occupied = float(np.mean([len(torch.unique(u)) for u in us]))
        entropy = -float((pi * pi.log()).sum()) / np.log(2)
        print(f" {chain}, round {r}: candidates occupied per graph {occupied:.0f} of {M}, pi entropy {entropy:.2f} of {np.log2(M):.2f} bits", flush=True)
        if r == 1 and chain == CHAINS[0]:   # the probe's free arm, held out: the starting W, free positions, pi only to draw positions at generation
            evaluate("free positions, start W", W0, uniform, pi, fiedler_start)
        W, log_pi = (W if chain == "pi only" else m_step_W(graphs, us, W)), pi.log()
        history[f"{chain}/{r}"] = dict(pi=pi.tolist(), W=W.tolist(), occupied=occupied, pi_entropy_bits=entropy)
        evaluate(f"{chain}, round {r}", W, log_pi, pi, fiedler_start)
    a, b = out["Fiedler rank, even (default)"], out[f"{chain}, round {ROUNDS}"]
    passed[chain] = bool(b["masked_bits"] < a["masked_bits"] and b["gen_degree_w1"] < a["gen_degree_w1"])
print(f"pass rule (last round beats even Fiedler on masked bits and generated degree W1): {passed}")
stem = f"em_spacing_{dataset}_{START.split(':')[0]}"
json.dump(dict(scores=out, passed=passed, history=history,
               config=dict(dataset=dataset, start=START, M=M, R=R, sweeps=SWEEPS, hold=HOLD, n_cap=N_CAP, quick=QUICK, rounds=ROUNDS, chains=CHAINS)),
          open(L / f"{stem}{'_quick' if QUICK else ''}.json", "w"), indent=1)
