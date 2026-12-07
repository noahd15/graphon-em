"""Class project (Noah 10-02, "find optimal node latent positions using EM"): infer each node's latent position under a
graphon by EM, scored against the truth. CPU only, off the paper's path.

The synthetic splits (scripts/build_synthetic_graphon_splits.py) sample node i at position t_i = (i + 0.5) / n of the true
graphon, so the true positions are the node labels. Positions are only defined relative to a graphon (a graphon is
identified up to rearrangement of [0,1]), so the main arms hold W fixed to the truth and ask whether EM recovers t.
  E step   mean field over M candidate positions: log r_ia = sum_j r_j . [A_ij log W_a. + (1 - A_ij) log(1 - W_a.)] + log pi_a,
           damped, ITERS passes.  "hard" keeps the argmax instead (em_spacing.py's E step).
  M step   (learned-W arms) W_ab = sum_g r^T A r / sum_g (c c^T - sum_i r_i r_i^T), PSEUDO expected edges of the previous W
           per cell; pi = mean responsibility (or fixed uniform).
W is in absolute edge-probability units throughout: the true W is scaled once so its mean at the true positions is the
training density (as the sampler did). A per-graph density scale would leave a gauge freedom (rank-1 families: positions
drifting toward the hub end while the scale shrinks), so there is none.
Scores on the test graphs (HOLD of each graph's pairs hidden from the E step, position = posterior MAP):
  pair error     mean_ij |W_true(u_i, u_j) - W_true(t_i, t_j)| / density: how wrong the implied edge probabilities are;
                 invariant to the symmetries of W (same-block nodes, ring rotation), so it is the main recovery score
  rank corr      |Spearman(u, t)| (reflection allowed; ring: best over cyclic shifts)
  masked bits    bits per hidden edge under the arm's W at the inferred positions
  cut distance   (learned-W arms) ||W_true - W o phi||_cut / density with phi the EM alignment: per training graph, the
                 permutation of grid cells carrying the most responsibility mass from true cells to learned cells (linear
                 assignment on that graph's coupling; measure preserving for uniform pi, approximate for learned pi), best
                 graph reported with the median. Pooling the coupling over graphs fails under W's symmetries. An upper
                 bound on delta_cut; reported as coarse exact lower / upper bound and the fine-grid ascent (experiments/
                 cutnorm.py), next to the identity and degree-sorted alignments and the distance from the truth to the
                 constant graphon as the scale.
Pass rule, fixed before the run: soft EM at the true W beats the Fiedler rank on pair error on every family, sbm5 and ring
included (the two where the degree profile is flat and degree sorting is noise).
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 PYTHONPATH=. python3 em_positions.py gph_powerlaw_n300
"""
import json, os, re, sys, time
from pathlib import Path
import networkx as nx
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr

from graphdiff import synthetic as sg
from graphdiff.data import load_split
from graphdiff.graphon import P_MAX, eval_graphon_pairs
from graphdiff.positions import degree_rank, fiedler_rank
from cutnorm import cut_distance, worst_cut

SRC = Path(__file__).resolve().parent            # src/: the scripts
ROOT = SRC.parent                                  # the repo: results/, writeup/, data/
GD = Path(os.environ.get("GRAPHDIFF", ROOT.parent / "graphdiff")) / "results/misc/local_smoke"   # records of the paper code
L = ROOT / "results"
dataset = sys.argv[1] if len(sys.argv) > 1 else "gph_powerlaw_n300"
family = re.match(r"gph_(.+)_n\d+$", dataset).group(1)
M, ITERS, HARD_SWEEPS, HOLD, PSEUDO, DAMP, SIGMA0 = 256, 40, 5, 0.1, 5.0, 0.5, 0.05   # PSEUDO: pairs
CUT_STEPS, CUT_LR, CUT_STARTS = int(os.environ.get("CUT_STEPS", 60)), 0.2, 16   # cut-norm E step: outer steps, Adam lr, inner ascent starts
CUT_K = int(os.environ.get("CUT_K", 256))      # cells of the cut matrix the E step sees (coarsened by summing); 256 is the full grid
ROUNDS = int(os.environ.get("ROUNDS", 4))
QUICK = int(os.environ.get("QUICK", 0))
torch.manual_seed(0)
cand = torch.linspace(0, 1, M)


def edge_index(g):
    e = np.sort(np.array(g.edges(), dtype=np.int64).reshape(-1, 2), axis=1)
    return torch.as_tensor(e[:, 0]), torch.as_tensor(e[:, 1])


def relabel(g, rng):
    """Node v of a synthetic graph becomes node pi[v], pi a random permutation from rng. The splits and confirm.py's sampler
    put node i at (i + 0.5) / n, so without this a method can read positions off the labels (degree_rank breaks ties by
    label). The truth by new label goes in h.graph["t"], pi in h.graph["perm"]; scoring reads the truth from there."""
    n = g.number_of_nodes(); pi = rng.permutation(n)
    h = nx.Graph(); h.add_nodes_from(range(n))
    h.add_edges_from(sorted((min(pi[u], pi[v]), max(pi[u], pi[v])) for u, v in g.edges()))
    t = np.empty(n); t[pi] = (np.arange(n) + 0.5) / n
    h.graph.update(t=t, perm=pi)
    return h


def even(rank, n):
    return (torch.as_tensor(rank).float() + 0.5) / n


def soft_init(u):
    r = torch.exp(-((cand[None, :] - u[:, None]) ** 2) / (2 * SIGMA0 ** 2))
    return r / r.sum(1, keepdim=True)


def logs(W):
    Wp = W.clamp(1e-12, P_MAX)
    return torch.log(Wp), torch.log1p(-Wp)


def soft_e_step(A, obs, r, W, log_pi, iters=ITERS):
    """Mean-field passes over all nodes. A: observed edges; obs (n, n) float: 1 for pairs in the likelihood (no diagonal, no
    hidden pairs)."""
    log_on, log_off = logs(W)
    for _ in range(iters):
        S = (A @ r) @ (log_on - log_off).T + (obs @ r) @ log_off.T + log_pi[None, :]     # (n, M)
        r = DAMP * r + (1 - DAMP) * torch.softmax(S, 1)
    return r


def hard_e_step(A, obs, u, W, log_pi):
    """em_spacing.py's hard EM on the same objective: argmax position, a random quarter of the nodes at a time."""
    n = A.size(0)
    log_on, log_off = logs(W)
    for _ in range(HARD_SWEEPS):
        for block in torch.randperm(n).chunk(4):
            r = torch.zeros(n, M); r[torch.arange(n), (u * (M - 1)).round().long()] = 1
            S = (A[block] @ r) @ (log_on - log_off).T + (obs[block] @ r) @ log_off.T + log_pi[None, :]
            u[block] = cand[S.argmax(1)]
    return u


def cut_matrix(A, obs, R, W, k=M):
    """Per cell pair, expected observed edges minus the edges W predicts, under soft positions R: its cut norm is the
    cut distance between the observed graph and W at those positions (count units; divide by observed pairs x density).
    k < M sums the matrix into k x k blocks of cells (the cut norm then ranges over coarse cuts only)."""
    U = R.T @ A @ R - W * (R.T @ obs @ R)
    return U if k == M else U.reshape(k, M // k, k, M // k).sum((1, 3))


def cut_e_step(A, obs, r, W, steps=CUT_STEPS):
    """Positions minimising ||cut_matrix||_cut: the inner max over (S, T) is alternating ascent on the detached matrix,
    the outer step a gradient step on the softmax parameters of R with (S, T) fixed (a subgradient of the max). Warm
    start r (soft EM). Returns R and the trace of the worst-cut value, relative to observed pairs x density."""
    Z = torch.log(r.clamp_min(1e-6)).clone().requires_grad_(True)
    opt = torch.optim.Adam([Z], lr=CUT_LR)
    scale, trace = float(obs.sum()) * density, []
    for _ in range(steps):
        R = torch.softmax(Z, 1)
        U = cut_matrix(A, obs, R, W, CUT_K)
        s, t, val = worst_cut(U.detach().double().numpy(), starts=CUT_STARTS, iters=30)
        trace.append(val / scale)
        loss = U[torch.as_tensor(s)][:, torch.as_tensor(t)].sum().abs() / scale
        opt.zero_grad(); loss.backward(); opt.step()
    return torch.softmax(Z, 1).detach(), trace


def m_step(graphs, rs, W_prev, learn_pi):
    num, den = torch.zeros(M, M, dtype=torch.float64), torch.zeros(M, M, dtype=torch.float64)
    for (A, _, _), r in zip(graphs, rs):
        rd = r.double(); c = rd.sum(0)
        num += rd.T @ A.double() @ rd
        den += c[:, None] * c[None, :] - rd.T @ rd
    W = ((num + PSEUDO * W_prev.double()) / (den + PSEUDO)).float()
    pi = torch.stack([r.mean(0) for r in rs]).mean(0) if learn_pi else torch.full((M,), 1 / M)
    return (W + W.T) / 2, pi.log()


def prepare(g, gen, hold):
    """Dense adjacency, the observed-pair mask (HOLD of the pairs hidden when hold), density over observed pairs; the truth
    as "tru" for a relabelled graph. The mask is drawn on the draw's labels and carried through pi, so it hides the same
    pairs as before relabelling (it is independent of the graph, so this tells a method nothing)."""
    n = g.number_of_nodes()
    lo, hi = edge_index(g)
    A = torch.zeros(n, n); A[lo, hi] = 1; A = A + A.T
    hidden = torch.triu(torch.rand(n, n, generator=gen) < HOLD, 1) if hold else torch.zeros(n, n, dtype=torch.bool)
    hidden = hidden | hidden.T
    if "perm" in g.graph:
        inv = torch.as_tensor(np.argsort(g.graph["perm"]))
        hidden = hidden[inv][:, inv]
    obs = 1 - hidden.float() - torch.eye(n)
    g_obs = nx.Graph(); g_obs.add_nodes_from(range(n)); g_obs.add_edges_from(zip(*[t.tolist() for t in torch.triu(A * obs, 1).nonzero(as_tuple=True)]))
    extra = dict(g_obs=g_obs, hidden=torch.triu(hidden, 1), n=n, A_full=A)
    if "t" in g.graph:
        extra["tru"] = torch.as_tensor(g.graph["t"], dtype=torch.float32)
    return A * obs, obs, extra


def score(t, u, W):
    """(pair error, rank correlation, masked bits) of positions u under W; the truth is t["tru"] (relabel)."""
    tru = t["tru"]
    P_hat, P_true = eval_graphon_pairs(u[:, None], u[None, :], W_true), eval_graphon_pairs(tru[:, None], tru[None, :], W_true)
    row_error = float((P_hat - P_true).abs().mean()) / density
    if family == "ring":
        rho = max(abs(spearmanr(((u + k / M) % 1).numpy(), tru.numpy())[0]) for k in range(M))
    else:
        rho = abs(spearmanr(u.numpy(), tru.numpy())[0])
    h_lo, h_hi = t["hidden"].nonzero(as_tuple=True)
    y = t["A_full"][h_lo, h_hi] > 0
    p = eval_graphon_pairs(u[h_lo], u[h_hi], W).clamp(1e-12, P_MAX).double()
    bits = -float(torch.log(p[y]).sum() + torch.log1p(-p[~y]).sum()) / max(int(y.sum()), 1) / np.log(2)
    return row_error, rho, bits


def cut_report(W, rs, label, trus):
    """Cut distance from the truth to the learned W under three alignments; values relative to the density. trus: each
    graph's true positions, aligned with graphs."""
    Wt, Wl = W_true.double().numpy(), W.double().numpy()
    # One map per training graph: the coupling pooled over graphs is useless when W has symmetries (sbm5's equal blocks
    # can be placed on the learned blocks in any order with the same likelihood, so the pooled coupling is flat), while each
    # graph's own coupling is consistent. Every per-graph map gives an upper bound on delta_cut; the minimum still does.
    per_graph = []
    for r, tru in zip(rs, trus):
        b = (tru * M).long().clamp(max=M - 1)
        C = torch.zeros(M, M, dtype=torch.float64).index_add_(0, b, r.double())
        perm = linear_sum_assignment(C.numpy(), maximize=True)[1]
        per_graph.append(cut_distance(Wt, Wl, perm))
    per_graph = np.array(per_graph)
    best = per_graph[per_graph[:, 2].argmin()]
    pt, pl = np.argsort(Wt.sum(1)), np.argsort(Wl.sum(1))
    res = dict(em=dict(coarse_lower=best[0] / density, upper=best[1] / density, ascent=best[2] / density,
                       ascent_median_over_graphs=float(np.median(per_graph[:, 2])) / density))
    for key, (a, b, p) in dict(identity=(Wt, Wl, None), degree=(Wt[pt][:, pt], Wl, pl)).items():
        lo, hi, asc = cut_distance(a, b, p)
        res[key] = dict(coarse_lower=lo / density, upper=hi / density, ascent=asc / density)
    print(f"  cut distance to truth, {label}: " + "  ".join(f"{k} {v['ascent']:.3f} [{v['coarse_lower']:.3f}, {v['upper']:.3f}]" for k, v in res.items())
          + f"   (constant graphon {const_cut:.3f})", flush=True)
    return res


def cut_value(A, obs, R, W):
    return worst_cut(cut_matrix(A, obs, R, W).double().numpy(), starts=CUT_STARTS, iters=30)[2] / (float(obs.sum()) * density)


def evaluate(name, W, log_pi, method):
    rows, cuts = [], []
    for t in tests:
        A, obs, n = t["A"], t["obs"], t["n"]
        u0 = even(fiedler_rank(t["g_obs"]), n)
        if method == "degree":
            u = even(degree_rank(t["g_obs"]), n)
        elif method == "fiedler":
            u = u0
        elif method == "hard":
            u = hard_e_step(A, obs, u0.clone(), W, log_pi)
        elif method == "cut":          # cut-norm E step warm-started from soft EM; worst cut before, after, and at the truth
            r = soft_e_step(A, obs, soft_init(u0), W, log_pi)
            R, trace = cut_e_step(A, obs, r, W)
            u = cand[R.argmax(1)]
            onehot = lambda cells: torch.zeros(n, M).index_put_((torch.arange(n), cells), torch.ones(n))
            Rt = onehot((t["tru"] * M).long().clamp(max=M - 1))
            cuts.append((trace[0], trace[-1], cut_value(A, obs, onehot(r.argmax(1)), W), cut_value(A, obs, onehot(R.argmax(1)), W),
                         cut_value(A, obs, Rt, W)))
        else:
            u = cand[soft_e_step(A, obs, soft_init(u0), W, log_pi).argmax(1)]
        rows.append(score(t, u, W))
    a = np.array(rows).mean(0)
    print(f"  {name:36s} pair error {a[0]:.3f}   rank corr {a[1]:.3f}   masked bits/edge {a[2]:6.3f}   [{time.time() - t0:.0f} s]", flush=True)
    out[name] = dict(pair_error=a[0], rank_corr=a[1], masked_bits=a[2])
    if cuts:
        c = np.array(cuts).mean(0)
        print(f"  {'':36s} worst cut, graph vs W (relative): soft R {c[0]:.3f} -> {c[1]:.3f};  one-hot argmax {c[2]:.3f} -> {c[3]:.3f};"
              f"  true positions {c[4]:.3f}", flush=True)
        out[name].update(cut_soft_before=c[0], cut_soft_after=c[1], cut_hard_before=c[2], cut_hard_after=c[3], cut_truth=c[4])


train, test = load_split(dataset)
if QUICK:
    train, test = train[:QUICK], test[:QUICK]
relabel_rng = np.random.default_rng(0)
train, test = [relabel(g, relabel_rng) for g in train], [relabel(g, relabel_rng) for g in test]
gen = torch.Generator().manual_seed(0)
tests = []
for g in test:
    A, obs, extra = prepare(g, gen, True)
    tests.append(dict(A=A, obs=obs, **extra))
# the true W in edge-probability units: the sampler scaled it so the mean at the even positions is the target density
W_true = sg.graphon(family, r=M)
density = float(np.mean([2 * g.number_of_edges() / (g.number_of_nodes() * (g.number_of_nodes() - 1)) for g in train]))
W_true = W_true * density / float((W_true.sum() - W_true.diag().sum()) / (M * (M - 1)))
print(f"{dataset}: {len(train)} train, {len(test)} test graphs of n {tests[0]['n']}; true W {family} at M {M}, density {density:.4f}, "
      f"max {float(W_true.max()):.3f}; {HOLD:.0%} of test pairs hidden", flush=True)
out, t0 = {}, time.time()
uniform = torch.full((M,), -np.log(M))
const_cut = cut_distance(W_true.double().numpy(), np.full((M, M), density))[2] / density

print("true W fixed")
evaluate("degree rank, even", W_true, uniform, "degree")
evaluate("Fiedler rank, even", W_true, uniform, "fiedler")
evaluate("hard EM", W_true, uniform, "hard")
evaluate("soft EM", W_true, uniform, "soft")
if os.environ.get("CUT", "1") != "0":
    evaluate("cut-norm EM (from soft EM)", W_true, uniform, "cut")

print("W learned from the training graphs (EM rounds from the Fiedler-rank positions; the truth is never used)")
graphs = [prepare(g, gen, False)[:2] + (even(fiedler_rank(g), g.number_of_nodes()),) for g in train]
for learn_pi in (False, True):
    rs = [soft_init(u0) for *_, u0 in graphs]
    W, log_pi = m_step(graphs, rs, torch.full((M, M), density), learn_pi)   # round 0: the histogram at the Fiedler positions
    for r_ in range(1, ROUNDS + 1):
        rs = [soft_e_step(A, obs, r, W, log_pi) for (A, obs, _), r in zip(graphs, rs)]
        W, log_pi = m_step(graphs, rs, W, learn_pi)
        rec = sg.recovery_error(W, family); rec = "n/a" if rec is None else f"{rec:.3f}"
        print(f" {'W and pi' if learn_pi else 'W'} round {r_}: W recovery degree-sorted {rec} spectral {sg.spectral_recovery_error(W, family):.4f}"
              f"  pi entropy {-float((log_pi.exp() * log_pi).sum()) / np.log(2):.2f} bits", flush=True)
    evaluate(f"soft EM, learned {'W and pi' if learn_pi else 'W'} (round {ROUNDS})", W, log_pi, "soft")
    rs = [soft_e_step(A, obs, r, W, log_pi) for (A, obs, _), r in zip(graphs, rs)]      # positions under the final W
    out[f"W_recovery_{'W_pi' if learn_pi else 'W'}"] = dict(degree_sorted=sg.recovery_error(W, family), spectral=sg.spectral_recovery_error(W, family),
                                                            cut=cut_report(W, rs, "W and pi" if learn_pi else "W",
                                                                           [torch.as_tensor(g.graph["t"], dtype=torch.float32) for g in train]),
                                                            constant_cut=const_cut)
passed = out["soft EM"]["pair_error"] < out["Fiedler rank, even"]["pair_error"]
print(f"pass rule (soft EM at the true W beats Fiedler on pair error): {passed}")
json.dump(dict(scores=out, passed=bool(passed), config=dict(dataset=dataset, M=M, iters=ITERS, hold=HOLD, rounds=ROUNDS, damp=DAMP, sigma0=SIGMA0, quick=QUICK,
                      cut_steps=CUT_STEPS, cut_lr=CUT_LR, cut_starts=CUT_STARTS, cut_k=CUT_K)),
          open(L / f"em_positions_{dataset}{'_quick' if QUICK else ''}.json", "w"), indent=1)
