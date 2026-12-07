"""Sischka & Kauermann's E step (MCMC-EM, Social Networks 2022) as a baseline, W the truth, on confirm.py's graphs (the
same seeds and draws, so its arms are reproduced exactly and every comparison is paired). Protocol fixed in the README
before the run (2026-10-28). Their M step (B-spline W) is out of scope: H1 is at the true W, where there is no M step.
  Gibbs    single-site, random scan over the M grid cells (their sampler moves continuous positions; the grid is the same
           model at our resolution), SWEEPS sweeps, the first BURN discarded, every THIN-th kept; one chain per start
  readouts posterior predictive  P_hat_ij = mean over samples of W(z_i, z_j) (survives a chain drifting along a symmetry)
           marginals             P_hat = R W R^T, R the visit frequencies (the proposal's e as for soft EM)
           S-K                   rank of the posterior mean position, spread evenly (their readout), bilinear R
  starts   Fiedler, and the start kept per graph by the chain's mean log-likelihood per observed pair (no truth used)
  matched  soft EM from Fiedler with MATCHED passes, about one Gibbs chain's wall-clock
Comparisons (paired over seeds, t interval) are descriptive; H1 keeps its competitor list.
  ./run.sh confirm_gibbs.py gph_ring_n300          (SEED0=100 K=1 SEEDS=1 TIMING=1 to time a chain and a pass only)
  SWEEPS=5000 BURN=2500 THIN=25 SEEDS=1 TAG=_long  the convergence check: 5x longer chains on seed 0
"""
import json, os, sys, time
from pathlib import Path
import numpy as np
import torch
from scipy import stats

SRC = Path(__file__).resolve().parent            # src/: the scripts
ROOT = SRC.parent                                  # the repo: results/, writeup/, data/
dataset = sys.argv[1] if len(sys.argv) > 1 else "gph_ring_n300"
SWEEPS, BURN, THIN = (int(os.environ.get(k, v)) for k, v in (("SWEEPS", 1000), ("BURN", 500), ("THIN", 5)))
MATCHED, TAG = int(os.environ.get("MATCHED", 25000)), os.environ.get("TAG", "")
lib = (SRC / "confirm.py").read_text().split("\nt0 = time.time()")[0]
sys.argv = [str(SRC / "confirm.py"), dataset]
cs = {"__name__": "confirm_lib", "__file__": str(SRC / "confirm.py")}
exec(compile(lib, str(SRC / "confirm.py"), "exec"), cs)
sys.argv = [str(SRC / "confirm_gibbs.py"), dataset]
SEEDS, K, SEED0, n, M, family, sg, uniform, W_true = (cs[k] for k in "SEEDS K SEED0 n M family sg uniform W_true".split())
sample_graph, prepare, sq_errors, run_graph, onehot, logs, STARTS, START_NAMES, cand, soft_init, soft_e_step, even = (cs[k] for k in
    "sample_graph prepare sq_errors run_graph onehot logs STARTS START_NAMES cand soft_init soft_e_step even".split())
eval_graphon_pairs = cs["eval_graphon_pairs"]
L = ROOT / "results"
cand_np = cand.double().numpy()


def gibbs(t, u0, W, rng):
    """One chain from positions u0: visit frequencies (n, M), posterior predictive W(z_i, z_j) (n, n), posterior mean
    position (n,), mean log-likelihood per observed pair. The non-edge term is kept as a running sum over all nodes,
    corrected by each node's hidden partners (and itself), so a site update costs O(M x (degree + hidden))."""
    log_on, log_off = (x.double().numpy() for x in logs(W))
    D, Lo, Wn = log_on - log_off, log_off, W.double().numpy()
    A, obs = t["A"].double().numpy(), t["obs"].double().numpy()
    nbr = [np.flatnonzero(A[i]) for i in range(n)]
    off = [np.flatnonzero(obs[i] == 0) for i in range(n)]
    z = (u0.double().numpy() * (M - 1)).round().astype(np.int64)
    G = Lo[:, z].sum(1)
    R, P, pos, ll, kept = np.zeros((n, M)), np.zeros((n, n)), np.zeros(n), 0.0, 0
    for sweep in range(SWEEPS):
        for i in rng.permutation(n):
            s = G - Lo[:, z[off[i]]].sum(1) + D[:, z[nbr[i]]].sum(1)
            p = np.cumsum(np.exp(s - s.max()))
            c = min(int(np.searchsorted(p, rng.random() * p[-1])), M - 1)
            if c != z[i]:
                G += Lo[:, c] - Lo[:, z[i]]; z[i] = c
        if sweep >= BURN and (sweep - BURN) % THIN == 0:
            R[np.arange(n), z] += 1; P += Wn[z][:, z]; pos += cand_np[z]
            ll += float((A * D[z][:, z]).sum() + (obs * Lo[z][:, z]).sum()) / float(obs.sum()); kept += 1
    return dict(R=torch.as_tensor(R / kept).float(), P=torch.as_tensor(P / kept).float(), pos=torch.as_tensor(pos / kept), ll=ll / kept)


def sk_positions(pos):
    rank = torch.empty(n, dtype=torch.long); rank[pos.argsort()] = torch.arange(n)
    return even(rank, n)


def sq_errors_P(P_hat, P_true):
    off = ~torch.eye(n, dtype=torch.bool)
    return float(((P_hat - P_true)[off].double() ** 2).sum()), float((P_true[off].double() ** 2).sum())


t0 = time.time()
w_sample = sg.graphon(family)
if os.environ.get("TIMING") == "1":
    A, obs, extra = prepare(sample_graph(w_sample, n, 10.0, np.random.default_rng((SEED0, 0))), torch.Generator().manual_seed(SEED0), True)
    t = dict(A=A, obs=obs, **extra)
    s0 = time.time(); gibbs(t, STARTS["fiedler"](t), W_true, np.random.default_rng(0)); chain = time.time() - s0
    s0 = time.time(); soft_e_step(A, obs, soft_init(STARTS["fiedler"](t)), W_true, uniform, iters=400); per_pass = (time.time() - s0) / 400
    print(f"one chain ({SWEEPS} sweeps) {chain:.1f} s; one mean-field pass {per_pass * 1e3:.2f} ms; matched passes {chain / per_pass:.0f}")
    sys.exit()
assert MATCHED > 0, "set MATCHED from the TIMING run (fixed in the README protocol)"

per_seed, picks = [], {}
for seed in range(SEED0, SEED0 + SEEDS):
    rng, gen = np.random.default_rng((seed, sg.names().index(family))), torch.Generator().manual_seed(seed)
    acc = {}
    for k in range(K):                   # confirm.py's draws, in its order
        A, obs, extra = prepare(sample_graph(w_sample, n, 10.0, rng), gen, True)
        t = dict(A=A, obs=obs, **extra)
        P_true = cs["p_true"](t)
        torch.manual_seed(seed * 1000 + k)
        arms = {name: sq_errors(R, P_true) for name, (R, _) in run_graph(t)[0].items()}
        chains = {s: gibbs(t, STARTS[s](t), W_true, np.random.default_rng((seed, k, i))) for i, s in enumerate(START_NAMES)}
        best = max(chains, key=lambda s: chains[s]["ll"]); picks[best] = picks.get(best, 0) + 1
        for s in ("degree", "angular"):     # every chain on its own: agreement across starts is the convergence check
            arms[f"Gibbs from {s}, predictive"] = sq_errors_P(chains[s]["P"], P_true)
        for label, c in (("Gibbs from fiedler", chains["fiedler"]), ("Gibbs", chains[best])):
            arms[f"{label}, predictive"] = sq_errors_P(c["P"], P_true)
            arms[f"{label}, marginals"] = sq_errors(c["R"], P_true)
            arms[f"{label}, S-K readout"] = sq_errors(onehot(sk_positions(c["pos"])), P_true)
        arms[f"soft EM from fiedler, {MATCHED} passes"] = sq_errors(
            soft_e_step(A, obs, soft_init(STARTS["fiedler"](t)), W_true, uniform, iters=MATCHED), P_true)
        for name, (a, b) in arms.items():
            x = acc.setdefault(name, [0.0, 0.0]); x[0] += a; x[1] += b
    per_seed.append({name: float(np.sqrt(a / b)) for name, (a, b) in acc.items()})
    print(f"seed {seed}: {K} graphs  [{time.time() - t0:.0f} s]", flush=True)

e = {name: np.array([s[name] for s in per_seed]) for name in per_seed[0]}
print(f"{dataset}: true W {family}, {SEEDS} seeds x {K} graphs (confirm.py's); Gibbs {SWEEPS} sweeps, burn {BURN}, thin {THIN}")
for name in e:
    print(f"  {name:36s} e {e[name].mean():.3f}  (seeds {' '.join(f'{x:.3f}' for x in e[name])})", flush=True)
print(f"  Gibbs start kept by log-likelihood, graphs: {picks}")


def paired(a, b):
    d = e[a] - e[b]
    half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
    return dict(a=a, b=b, mean=float(d.mean()), lo=float(d.mean() - half), hi=float(d.mean() + half), per_seed=d.tolist())


comparisons = dict(
    sampler_vs_meanfield=paired("Gibbs from fiedler, predictive", "soft EM from fiedler"),
    sampler_vs_meanfield_matched=paired("Gibbs from fiedler, predictive", f"soft EM from fiedler, {MATCHED} passes"),
    selected_gibbs_vs_soft_EM=paired("Gibbs, predictive", "soft EM"),
    sk_readout_vs_predictive=paired("Gibbs, S-K readout", "Gibbs, predictive"),
    soft_EM_vs_sk_baseline=paired("soft EM", "Gibbs, S-K readout"))
for k, v in comparisons.items():
    print(f"  {k:30s} e[{v['a']}] - e[{v['b']}] = {v['mean']:+.4f}  95% [{v['lo']:+.4f}, {v['hi']:+.4f}]", flush=True)
json.dump(dict(per_seed=per_seed, comparisons=comparisons, gibbs_start_picks=picks,
               config=dict(dataset=dataset, seeds=list(range(SEED0, SEED0 + SEEDS)), K=K, n=n, M=M, sweeps=SWEEPS, burn=BURN, thin=THIN, matched=MATCHED)),
          open(L / f"confirm_gibbs_{dataset}{TAG}{'' if SEED0 == 0 and K == 10 and (SEEDS == 3 or TAG) else '_smoke'}.json", "w"), indent=1)
