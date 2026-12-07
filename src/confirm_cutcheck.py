"""Is the cut-norm E step's drop in the worst cut real, or the outer step drifting to where its own ascent is loose
(proposal, expected failure cases)? Protocol fixed in the README before the run (2026-10-28). On confirm.py's graphs (same
seeds and draws; run_graph reproduces its arms), for soft EM, the cut-norm E step from it and the true positions, the
worst cut of the graph against W at those positions (em_positions.py's cut_matrix, relative to observed pairs x density)
by three measures:
  optimizer   the ascent the E step itself maximises against (CUT_STARTS starts, seed 0)
  fresh       ascent with FRESH_STARTS starts from seed 1, never seen by the E step
  coarse      exact, by enumeration, over the cuts that are unions of k = 16 blocks of 16 cells (a lower bound on the cut
              norm, free of any search)
  ./run.sh confirm_cutcheck.py gph_ring_n300          (SEED0=100 K=1 SEEDS=1 for a smoke test)
"""
import json, os, sys, time
from pathlib import Path
import numpy as np
import torch
from scipy import stats

SRC = Path(__file__).resolve().parent            # src/: the scripts
ROOT = SRC.parent                                  # the repo: results/, writeup/, data/
dataset = sys.argv[1] if len(sys.argv) > 1 else "gph_ring_n300"
FRESH_STARTS, K_COARSE = int(os.environ.get("FRESH_STARTS", 256)), 16
lib = (SRC / "confirm.py").read_text().split("\nt0 = time.time()")[0]
sys.argv = [str(SRC / "confirm.py"), dataset]
cs = {"__name__": "confirm_lib", "__file__": str(SRC / "confirm.py")}
exec(compile(lib, str(SRC / "confirm.py"), "exec"), cs)
sys.argv = [str(SRC / "confirm_cutcheck.py"), dataset]
SEEDS, K, SEED0, n, M, family, sg, W_true = (cs[k] for k in "SEEDS K SEED0 n M family sg W_true".split())
sample_graph, prepare, sq_errors, run_graph, onehot = (cs[k] for k in "sample_graph prepare sq_errors run_graph onehot".split())
E = cs["ns"]["ns"]
cut_matrix, density, CUT_STARTS = E["cut_matrix"], E["density"], E["CUT_STARTS"]
from cutnorm import coarsen, exact, worst_cut
L = ROOT / "results"
ARMS = {"soft EM": "soft EM", "cut-norm E step": "cut-norm E step", "true positions": "true positions (floor)"}
MEASURES = ("optimizer", "fresh", "coarse")


def cuts(A, obs, R):
    U = cut_matrix(A, obs, R, W_true).double().numpy()
    scale = float(obs.sum()) * density
    return dict(optimizer=worst_cut(U, starts=CUT_STARTS, iters=30)[2] / scale,
                fresh=worst_cut(U, starts=FRESH_STARTS, iters=50, seed=1)[2] / scale,
                coarse=exact(coarsen(U, K_COARSE)) * M ** 2 / scale)


t0 = time.time()
w_sample = sg.graphon(family)
per_seed = []
for seed in range(SEED0, SEED0 + SEEDS):
    rng, gen = np.random.default_rng((seed, sg.names().index(family))), torch.Generator().manual_seed(seed)
    rows, err = [], {a: [0.0, 0.0] for a in ARMS}
    for k in range(K):                   # confirm.py's draws, in its order
        A, obs, extra = prepare(sample_graph(w_sample, n, 10.0, rng), gen, True)
        t = dict(A=A, obs=obs, **extra)
        P_true = cs["p_true"](t)
        torch.manual_seed(seed * 1000 + k)
        arms = run_graph(t)[0]
        rows.append({a: cuts(A, obs, arms[name][0]) for a, name in ARMS.items()})
        for a, name in ARMS.items():
            x, y = sq_errors(arms[name][0], P_true); err[a][0] += x; err[a][1] += y
    per_seed.append({a: dict({m: float(np.mean([r[a][m] for r in rows])) for m in MEASURES}, e=float(np.sqrt(err[a][0] / err[a][1])))
                     for a in ARMS})
    print(f"seed {seed}: {K} graphs  [{time.time() - t0:.0f} s]", flush=True)

print(f"{dataset}: true W {family}, {SEEDS} seeds x {K} graphs (confirm.py's); worst cut / (observed pairs x density)")
for a in ARMS:
    print(f"  {a:16s} e {np.mean([s[a]['e'] for s in per_seed]):.3f}   " + "   ".join(
        f"{m} {np.mean([s[a][m] for s in per_seed]):.4f}" for m in MEASURES), flush=True)


def paired(m, a, b):
    d = np.array([s[a][m] - s[b][m] for s in per_seed])
    half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
    return dict(a=a, b=b, measure=m, mean=float(d.mean()), lo=float(d.mean() - half), hi=float(d.mean() + half), per_seed=d.tolist())


tests = {f"cut_step_{m}": paired(m, "cut-norm E step", "soft EM") for m in MEASURES}
tests.update({f"truth_vs_soft_{m}": paired(m, "true positions", "soft EM") for m in MEASURES})
for m in MEASURES:
    tests[f"cut_step_{m}"]["real"] = tests[f"cut_step_{m}"]["hi"] < 0
for k, v in tests.items():
    print(f"  {k:22s} {v['measure']:9s} [{v['a']}] - [{v['b']}] = {v['mean']:+.4f}  95% [{v['lo']:+.4f}, {v['hi']:+.4f}]"
          + (f"  real {v['real']}" if "real" in v else ""), flush=True)
json.dump(dict(per_seed=per_seed, tests=tests, config=dict(dataset=dataset, seeds=list(range(SEED0, SEED0 + SEEDS)), K=K, n=n, M=M,
               optimizer_starts=CUT_STARTS, fresh_starts=FRESH_STARTS, k_coarse=K_COARSE)),
          open(L / f"confirm_cutcheck_{dataset}{'' if SEED0 == 0 and K == 10 and SEEDS == 3 else '_smoke'}.json", "w"), indent=1)
