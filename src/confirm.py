"""Confirmatory runs for H1 and H2 of the proposal (writeup/proposal.tex), protocol fixed in the README before the run
(2026-10-28). W is the truth throughout. Fresh test graphs per seed, not the graphdiff split (em_explore.py reused its 16
test graphs under 3 hold-out masks, which made the seeds near-identical):
  seed s   K graphs of the split's n drawn from the true W by graphdiff's split sampler (same calibration, average degree 10)
           and the HOLD mask, both from seed s; every arm sees the same graphs and masks (matched)
  e(R)     the proposal's score: ||P_hat - P||_F / ||P||_F over i != j pooled over the seed's graphs, P_hat_ij = r_i^T W r_j
           (soft R as is; point positions as bilinear weights, see onehot); em_positions.py's pair error (MAP cell) alongside
  soft EM  the likelihood solution: damped mean field (ITERS passes) from the Fiedler, degree and angular starts, kept per
           graph by objective (1) on the observed pairs (no truth used); hard EM the same with one-hot R
  H1       sbm5, ring: soft EM minus its best competitor (degree, Fiedler, angular rank, hard EM; best = lowest mean e over
           the seeds), paired over seeds, t interval with SEEDS - 1 dof; holds on a family if the interval is below zero
  H2       every family: cut-norm E step (em_positions.py) warm-started from the soft EM solution minus soft EM; refuted
           if the interval is below zero on any family. Sanity check: the worst cut falls.
em_explore.py is executed up to its runs (which executes em_positions.py up to its arms), so nothing there changes.
  ./run.sh confirm.py gph_ring_n300          (SEED0=100 K=1 SEEDS=1 for a smoke test off the confirmatory seeds)
  N=1000 ./run.sh confirm.py gph_ring_n300   graphs of N nodes at the split's density (average degree 10 (N - 1) / (n - 1))
"""
import json, os, sys, time
from pathlib import Path
import networkx as nx
import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats

SRC = Path(__file__).resolve().parent            # src/: the scripts
ROOT = SRC.parent                                  # the repo: results/, writeup/, data/
dataset = sys.argv[1] if len(sys.argv) > 1 else "gph_ring_n300"
SEEDS, K, SEED0 = int(os.environ.get("SEEDS", 3)), int(os.environ.get("K", 10)), int(os.environ.get("SEED0", 0))
lib = (SRC / "em_explore.py").read_text().split("\nt0, out = time.time(), {}")[0]
sys.argv = [str(SRC / "em_explore.py"), dataset]
ns = {"__name__": "em_explore_lib", "__file__": str(SRC / "em_explore.py")}
exec(compile(lib, str(SRC / "em_explore.py"), "exec"), ns)
sys.argv = [str(SRC / "confirm.py"), dataset]
M, cand, soft_init, logs, soft_e_step, hard_e_step, prepare, score, even = (ns[k] for k in
    "M cand soft_init logs soft_e_step hard_e_step prepare score even".split())
W_true, density, family, uniform, test, sg, STARTS = (ns[k] for k in "W_true density family uniform test sg STARTS".split())
cut_e_step, cut_value, eval_graphon_pairs, relabel = (ns["ns"][k] for k in "cut_e_step cut_value eval_graphon_pairs relabel".split())
n_split = test[0].number_of_nodes()
n = int(os.environ.get("N", n_split))
AVG_DEG = 10.0 * (n - 1) / (n_split - 1)      # the split's density at any n: W fixed, n grows
L = ROOT / "results"
START_NAMES = ("fiedler", "degree", "angular")


def sample_graph(w, n, avg_degree, rng):
    """graphdiff scripts/build_synthetic_graphon_splits.py's sampler, verbatim (that script writes the splits on import),
    then relabelled (em_positions.py's relabel) so no method sees node i at (i + 0.5) / n. pi comes from a child of rng's
    seed sequence, which leaves rng's stream and so every draw as before the relabelling (amendment 2026-11-01)."""
    p = F.interpolate(w[None, None], size=(n, n), mode="bilinear", align_corners=False)[0, 0].numpy().astype(np.float64)
    p = (p + p.T) / 2
    np.fill_diagonal(p, 0.0)
    p = np.clip(p * (avg_degree / (n - 1)) / (p.sum() / (n * (n - 1))), 0.0, 1.0)
    iu = np.triu_indices(n, k=1)
    hit = rng.random(iu[0].shape[0]) < p[iu]
    g = nx.Graph(); g.add_nodes_from(range(n)); g.add_edges_from(zip(iu[0][hit].tolist(), iu[1][hit].tolist()))
    return relabel(g, np.random.default_rng(rng.bit_generator.seed_seq.spawn(1)[0]))


def onehot(u):
    """R of point positions u: bilinear weights on the two bracketing cells, so r_i^T W r_j = W(u_i, u_j) exactly as the
    sampler and eval_graphon_pairs interpolate (the nearest cell alone puts e at 0.06 to 0.09 for the true positions on
    sbm5 and ring, whose block edges are sharp). One-hot for positions on the grid (hard EM, argmax)."""
    x = (u * (M - 1)).clamp(0, M - 1 - 1e-4); lo = x.floor().long(); fr = x - lo
    R = torch.zeros(len(u), M); R[torch.arange(len(u)), lo] = 1 - fr; R[torch.arange(len(u)), (lo + 1).clamp(max=M - 1)] += fr
    return R


def objective(A, obs, r, W):
    """Objective (1) for one graph under the uniform prior, per observed pair."""
    log_on, log_off = logs(W)
    ll = ((r.T @ A @ r) * (log_on - log_off)).sum() + ((r.T @ obs @ r) * log_off).sum()
    kl = (r * torch.log(r.clamp_min(1e-30))).sum() + r.size(0) * np.log(M)
    return float(ll / 2 - kl) / float(obs.sum() / 2)


def sq_errors(R, P_true, W=None):
    """(sum of squared errors, sum of squared truth) over i != j: the pieces of e(R), pooled over graphs by the caller.
    W is the arm's graphon (the truth unless learned)."""
    off = ~torch.eye(R.size(0), dtype=torch.bool)
    D = (R @ (W_true if W is None else W) @ R.T - P_true)[off]
    return float((D.double() ** 2).sum()), float((P_true[off].double() ** 2).sum())


def run_graph(t):
    """Every arm on one graph: {arm: (R, MAP positions)}, plus the start picks and the worst cuts."""
    A, obs = t["A"], t["obs"]
    arms, picks = {}, {}
    for s in START_NAMES:
        u0 = STARTS[s](t)
        arms[f"{s} rank"] = (onehot(u0), u0)
        r = soft_e_step(A, obs, soft_init(u0), W_true, uniform)
        arms[f"soft EM from {s}"] = (r, cand[r.argmax(1)])
        u = hard_e_step(A, obs, u0.clone(), W_true, uniform)
        arms[f"hard EM from {s}"] = (onehot(u), u)
    for kind in ("soft", "hard"):
        obj = {s: objective(A, obs, arms[f"{kind} EM from {s}"][0], W_true) for s in START_NAMES}
        picks[kind] = max(obj, key=obj.get)
        arms[f"{kind} EM"] = arms[f"{kind} EM from {picks[kind]}"]
    R, trace = cut_e_step(A, obs, arms["soft EM"][0], W_true)
    arms["cut-norm E step"] = (R, cand[R.argmax(1)])
    arms["cut-norm E step, argmax"] = (onehot(cand[R.argmax(1)]), cand[R.argmax(1)])
    tru = t["tru"]
    arms["true positions (floor)"] = (onehot(tru), tru)
    cuts = dict(soft_before=trace[0], soft_after=trace[-1], truth=cut_value(A, obs, onehot(tru), W_true))
    return arms, picks, cuts


def p_true(t):
    """P at the graph's true positions (by its labels after relabelling)."""
    return eval_graphon_pairs(t["tru"][:, None], t["tru"][None, :], W_true)


t0 = time.time()
w_sample = sg.graphon(family)
per_seed, pick_counts, cut_rows = [], {}, []
for seed in range(SEED0, SEED0 + SEEDS):
    rng, gen = np.random.default_rng((seed, sg.names().index(family))), torch.Generator().manual_seed(seed)
    acc = {}
    for k in range(K):
        A, obs, extra = prepare(sample_graph(w_sample, n, AVG_DEG, rng), gen, True)
        t = dict(A=A, obs=obs, **extra)
        torch.manual_seed(seed * 1000 + k)
        arms, picks, cuts = run_graph(t)
        P_true = p_true(t)
        for kind, s in picks.items():
            pick_counts.setdefault(kind, {}).setdefault(s, 0); pick_counts[kind][s] += 1
        cut_rows.append(dict(cuts, seed=seed))
        for name, (R, u) in arms.items():
            err, ref = sq_errors(R, P_true)
            a = acc.setdefault(name, [0.0, 0.0, []]); a[0] += err; a[1] += ref; a[2].append(score(t, u, W_true)[0])
    per_seed.append({name: dict(e=float(np.sqrt(a[0] / a[1])), pair_error=float(np.mean(a[2]))) for name, a in acc.items()})
    print(f"seed {seed}: {K} graphs  [{time.time() - t0:.0f} s]", flush=True)

names = list(per_seed[0])
e = {name: np.array([s[name]["e"] for s in per_seed]) for name in names}
pe = {name: np.array([s[name]["pair_error"] for s in per_seed]) for name in names}
print(f"{dataset}: true W {family}, {SEEDS} seeds x {K} fresh graphs of n {n}; e = ||P_hat - P||_F / ||P||_F, pair error alongside")
for name in names:
    print(f"  {name:28s} e {e[name].mean():.3f}  (seeds {' '.join(f'{x:.3f}' for x in e[name])})   pair error {pe[name].mean():.3f}", flush=True)
print(f"  start kept by objective (1), graphs: " + "; ".join(f"{k} EM {v}" for k, v in pick_counts.items()))
c = {k: float(np.mean([r[k] for r in cut_rows])) for k in cut_rows[0] if k != "seed"}
c_seed = [{k: float(np.mean([r[k] for r in cut_rows if r["seed"] == seed])) for k in c} for seed in range(SEED0, SEED0 + SEEDS)]
print(f"  worst cut (relative): soft EM {c['soft_before']:.3f} -> cut-norm E step {c['soft_after']:.3f};  true positions {c['truth']:.3f}")


def paired(a, b):
    d = e[a] - e[b]
    half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
    return dict(a=a, b=b, mean=float(d.mean()), lo=float(d.mean() - half), hi=float(d.mean() + half), per_seed=d.tolist())


competitors = ["degree rank", "fiedler rank", "angular rank", "hard EM"]
best = min(competitors, key=lambda k: e[k].mean())
tests = dict(H1=paired("soft EM", best), H1_fiedler_start=paired("soft EM from fiedler", min(
                 competitors[:3] + ["hard EM from fiedler"], key=lambda k: e[k].mean())),
             H2=paired("cut-norm E step", "soft EM"), H2_argmax=paired("cut-norm E step, argmax", "soft EM"))
tests["H1"]["holds"] = tests["H1"]["hi"] < 0 if family in ("sbm5", "ring") else None
tests["H2"]["refuted"] = tests["H2"]["hi"] < 0
for k, v in tests.items():
    verdict = {kk: vv for kk, vv in v.items() if kk in ("holds", "refuted")}
    print(f"  {k:17s} e[{v['a']}] - e[{v['b']}] = {v['mean']:+.4f}  95% [{v['lo']:+.4f}, {v['hi']:+.4f}]  {verdict or ''}", flush=True)
json.dump(dict(per_seed=per_seed, tests=tests, start_picks=pick_counts, worst_cut=c, worst_cut_per_seed=c_seed,
               config=dict(dataset=dataset, seeds=list(range(SEED0, SEED0 + SEEDS)), K=K, n=n, M=M, iters=ns["ITERS"], hold=ns["ns"]["HOLD"],
                           cut_steps=ns["ns"]["CUT_STEPS"], cut_k=ns["ns"]["CUT_K"])),
          open(L / f"confirm_{dataset}{'' if n == n_split else f'_n{n}'}{'' if SEED0 == 0 and K == 10 and SEEDS == 3 else '_smoke'}.json", "w"), indent=1)
