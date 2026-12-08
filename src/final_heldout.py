"""Final report, item 1: held-out refinement, the mechanism behind H2 (protocol in PROTOCOL_final.md, fixed before the run).
Replaces the planned cross-fit. True W, confirm.py's sampler and arms, with HOLD_FINAL (20%) of each graph's pairs held out:
  before   soft EM from the Fiedler, degree and angular starts, the start kept per graph by objective (1) on the training
           pairs (confirm.py's rule; the held-out pairs are never seen)
  after    the cut-norm E step (em_positions.py: 60 steps, full grid) warm-started from that solution, on the training pairs
Measures, before and after, per seed pooled over its K graphs:
  train worst cut   fresh ascent (256 starts, seed 1) on the training pairs, relative to training pairs x density
                    (confirm_cutcheck.py's "fresh" measure); the E step's own ascent (16 starts, seed 0) alongside
  held-out error    ||P_hat - P||_F / ||P||_F over the held-out pairs, P_hat = R W R^T (e restricted to held-out pairs)
  held-out loglik   mean log-likelihood per held-out pair of A under P_hat (nats)
  train error       the same error over the training pairs (descriptive)
Decision rule per setting (family x n x density factor), paired t 95% intervals over the seeds:
  noise fitting supported   train worst cut falls (interval of after - before below zero) and the held-out error
                            difference (after - before) has its interval above zero
  reversal (reported)       held-out error interval below zero
  ./run.sh final_heldout.py gph_ring_n300                    (N=100|300|1000, DF=0.25|0.5|1)
  SEED0=100 SEEDS=1 K=1 ./run.sh final_heldout.py gph_ring_n300    smoke test (tag _smoke)
"""
import json, os, sys, time
from pathlib import Path
import numpy as np
import torch
from scipy import stats

SRC = Path(__file__).resolve().parent            # src/: the scripts
ROOT = SRC.parent                                  # the repo: results/, writeup/, data/
dataset = sys.argv[1] if len(sys.argv) > 1 else "gph_ring_n300"
DF = float(os.environ.get("DF", 1.0))                  # density factor: W (and the sampler's average degree) times DF
HOLD_FINAL, FRESH_STARTS = 0.2, 256
os.environ.setdefault("SEEDS", "5"); os.environ.setdefault("SEED0", "5")
lib = (SRC / "confirm.py").read_text().split("\nt0 = time.time()")[0]
sys.argv = [str(SRC / "confirm.py"), dataset]
cs = {"__name__": "confirm_lib", "__file__": str(SRC / "confirm.py")}
exec(compile(lib, str(SRC / "confirm.py"), "exec"), cs)
sys.argv = [str(SRC / "final_heldout.py"), dataset]
SEEDS, K, SEED0, n, M, family, sg = (cs[k] for k in "SEEDS K SEED0 n M family sg".split())
E = cs["ns"]["ns"]                                      # em_positions.py's namespace: its functions read their globals here
E["HOLD"] = HOLD_FINAL
W = cs["W_true"] * DF
cs["W_true"] = E["W_true"] = W
density = E["density"] = E["density"] * DF               # cut_e_step and cut_value scale by it
sample_graph, prepare, STARTS, objective = cs["sample_graph"], cs["prepare"], cs["STARTS"], cs["objective"]
soft_init, soft_e_step, cut_e_step, cut_matrix = cs["soft_init"], cs["soft_e_step"], E["cut_e_step"], E["cut_matrix"]
eval_graphon_pairs, P_MAX, uniform = E["eval_graphon_pairs"], E["P_MAX"], cs["uniform"]
from cutnorm import worst_cut
AVG_DEG = cs["AVG_DEG"] * DF
L = ROOT / "results"
SMOKE = not (SEED0 == 5 and SEEDS == 5 and K == 10)
TAG = f"final_heldout_{family}_n{n}_df{DF:g}" + ("_smoke" if SMOKE else "")
STAGES = ("before", "after")


def fresh_cut(A, obs, R):
    return worst_cut(cut_matrix(A, obs, R, W).double().numpy(), starts=FRESH_STARTS, iters=50, seed=1)[2] / (float(obs.sum()) * density)


def pieces(R, P_true, mask):
    """(squared error, squared truth) of P_hat = R W R^T over the pairs in mask (upper triangle)."""
    D = (R @ W @ R.T - P_true)[mask]
    return float((D.double() ** 2).sum()), float((P_true[mask].double() ** 2).sum())


def heldout_ll(R, t):
    h_lo, h_hi = t["hidden"].nonzero(as_tuple=True)
    p = (R[h_lo] * (R[h_hi] @ W)).sum(1).clamp(1e-12, P_MAX).double()
    y = t["A_full"][h_lo, h_hi] > 0
    return float(torch.log(p[y]).sum() + torch.log1p(-p[~y]).sum()), int(len(y))


t0 = time.time()
w_sample = sg.graphon(family)
per_seed, picks = [], {}
for seed in range(SEED0, SEED0 + SEEDS):
    rng, gen = np.random.default_rng((seed, sg.names().index(family))), torch.Generator().manual_seed(seed)
    acc = {s: dict(h_err=0.0, h_ref=0.0, t_err=0.0, t_ref=0.0, ll=0.0, pairs=0, fresh=[], opt=[]) for s in STAGES}
    edges, hidden_edges = [], []
    for k in range(K):
        A, obs, extra = prepare(sample_graph(w_sample, n, AVG_DEG, rng), gen, True)
        t = dict(A=A, obs=obs, **extra)
        torch.manual_seed(seed * 1000 + k)
        runs = {s: soft_e_step(A, obs, soft_init(STARTS[s](t)), W, uniform) for s in ("fiedler", "degree", "angular")}
        obj = {s: objective(A, obs, r, W) for s, r in runs.items()}
        pick = max(obj, key=obj.get); picks[pick] = picks.get(pick, 0) + 1
        R_cut, trace = cut_e_step(A, obs, runs[pick], W)
        P_true = eval_graphon_pairs(t["tru"][:, None], t["tru"][None, :], W)
        held = t["hidden"]
        train = torch.triu(obs > 0, 1)
        edges.append(float(torch.triu(A, 1).sum())); hidden_edges.append(float(t["A_full"][held].sum()))
        for s, R in (("before", runs[pick]), ("after", R_cut)):
            a = acc[s]
            x, y = pieces(R, P_true, held); a["h_err"] += x; a["h_ref"] += y
            x, y = pieces(R, P_true, train); a["t_err"] += x; a["t_ref"] += y
            ll, m = heldout_ll(R, t); a["ll"] += ll; a["pairs"] += m
            a["fresh"].append(fresh_cut(A, obs, R)); a["opt"].append(trace[0] if s == "before" else trace[-1])
    per_seed.append({s: dict(heldout_error=float(np.sqrt(a["h_err"] / a["h_ref"])), train_error=float(np.sqrt(a["t_err"] / a["t_ref"])),
                             heldout_loglik=a["ll"] / a["pairs"], train_cut_fresh=float(np.mean(a["fresh"])),
                             train_cut_optimizer=float(np.mean(a["opt"]))) for s, a in acc.items()})
    per_seed[-1]["graphs"] = dict(mean_train_edges=float(np.mean(edges)), mean_heldout_edges=float(np.mean(hidden_edges)))
    print(f"seed {seed}: {K} graphs, mean {np.mean(edges):.0f} training / {np.mean(hidden_edges):.0f} held-out edges  [{time.time() - t0:.0f} s]", flush=True)

MEASURES = ("train_cut_fresh", "train_cut_optimizer", "heldout_error", "heldout_loglik", "train_error")


def paired(m):
    d = np.array([s["after"][m] - s["before"][m] for s in per_seed])
    half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
    return dict(measure=m, mean=float(d.mean()), lo=float(d.mean() - half), hi=float(d.mean() + half), per_seed=d.tolist(),
                before=float(np.mean([s["before"][m] for s in per_seed])), after=float(np.mean([s["after"][m] for s in per_seed])))


tests = {m: paired(m) for m in MEASURES}
cut_falls = bool(tests["train_cut_fresh"]["hi"] < 0)
verdict = dict(train_cut_falls=cut_falls, heldout_error_above_zero=bool(tests["heldout_error"]["lo"] > 0),
               noise_fitting_supported=bool(cut_falls and tests["heldout_error"]["lo"] > 0),
               heldout_error_below_zero=bool(tests["heldout_error"]["hi"] < 0))
print(f"{TAG}: true W {family} x {DF:g}, n {n}, average degree {AVG_DEG:.2f}, {SEEDS} seeds x {K} graphs, "
      f"{HOLD_FINAL:.0%} of pairs held out; soft EM start kept: {picks}")
for m, v in tests.items():
    print(f"  {m:20s} before {v['before']:.4f}  after {v['after']:.4f}  after - before {v['mean']:+.4f}  95% [{v['lo']:+.4f}, {v['hi']:+.4f}]", flush=True)
print(f"  verdict: {verdict}")
json.dump(dict(per_seed=per_seed, tests=tests, verdict=verdict, start_picks=picks,
               config=dict(dataset=dataset, family=family, n=n, density_factor=DF, avg_degree=AVG_DEG, density=density, seeds=list(range(SEED0, SEED0 + SEEDS)),
                           K=K, M=M, hold=HOLD_FINAL, fresh_starts=FRESH_STARTS, cut_steps=E["CUT_STEPS"], cut_k=E["CUT_K"], iters=E["ITERS"])),
          open(L / f"{TAG}.json", "w"), indent=1)
