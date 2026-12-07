"""Final report, item 3: grid sensitivity (PROTOCOL_final.md, fixed before the run; descriptive only). confirm.py's H1 and
H2 at n 300 and the true W, with the grid of candidate positions at M cells (GRID_M in 16, 32, 64, 128, 256) instead of
256. Fresh seeds 5-9 x 10 graphs. Every arm runs on the M grid:
  W_M        sg.graphon(family, r=M), scaled to the training density as em_positions.py scales the 256 grid
  arms       confirm.py's run_graph unchanged (ranks as bilinear weights on the M grid, soft and hard EM from three starts
             kept by objective (1), the cut-norm E step from soft EM with CUT_K = M: the full M grid, 60 steps)
  e          against P from the 256-cell truth at every M (confirm.py's reference), so e includes W_M's discretisation;
             the true positions under W_M are reported as that floor
  e_M        (secondary) against P_M = W_M at the true positions: the error of placement alone (the truth scores 0)
Reported per M: soft EM e, the best competitor (H1's rule) and soft - best on sbm5 and ring, cut - soft (H2) on all four,
the worst cut before and after (relative to observed pairs x density). Prediction (Noah): the cut-norm excess shrinks as M
decreases.
  GRID_M=64 ./run.sh final_grid.py gph_ring_n300          (SEED0=100 SEEDS=1 K=1 for a smoke test, tag _smoke)
"""
import json, os, sys, time
from pathlib import Path
import numpy as np
import torch
from scipy import stats

SRC = Path(__file__).resolve().parent            # src/: the scripts
ROOT = SRC.parent                                  # the repo: results/, writeup/, data/
dataset = sys.argv[1] if len(sys.argv) > 1 else "gph_ring_n300"
GRID_M = int(os.environ.get("GRID_M", 256)); assert 256 % GRID_M == 0, GRID_M
os.environ.setdefault("SEEDS", "5"); os.environ.setdefault("SEED0", "5")
os.environ["CUT_K"] = str(GRID_M)                       # read by em_positions.py at exec: the cut-norm E step sees the full M grid
lib = (SRC / "confirm.py").read_text().split("\nt0 = time.time()")[0]
sys.argv = [str(SRC / "confirm.py"), dataset]
cs = {"__name__": "confirm_lib", "__file__": str(SRC / "confirm.py")}
exec(compile(lib, str(SRC / "confirm.py"), "exec"), cs)
sys.argv = [str(SRC / "final_grid.py"), dataset]
SEEDS, K, SEED0, n, family, sg = (cs[k] for k in "SEEDS K SEED0 n family sg".split())
EX, E = cs["ns"], cs["ns"]["ns"]                         # em_explore.py's and em_positions.py's namespaces
W_ref = cs["W_true"]                                     # the 256-cell truth: P for e at every M
density = E["density"]
W_M = sg.graphon(family, r=GRID_M)
W_M = W_M * density / float((W_M.sum() - W_M.diag().sum()) / (GRID_M * (GRID_M - 1)))
cand_M, uniform_M = torch.linspace(0, 1, GRID_M), torch.full((GRID_M,), -np.log(GRID_M))
for space in (cs, EX, E):                                # every namespace whose functions read M, the grid or W
    space.update(M=GRID_M, cand=cand_M, W_true=W_M, uniform=uniform_M)
E["cut_matrix"].__defaults__ = (GRID_M,)                 # its default k was bound to 256 at definition
assert E["CUT_K"] == GRID_M
sample_graph, prepare, run_graph, sq_errors, eval_graphon_pairs = (cs[k] for k in "sample_graph prepare run_graph sq_errors eval_graphon_pairs".split())
L = ROOT / "results"
SMOKE = not (SEED0 == 5 and SEEDS == 5 and K == 10)
TAG = f"final_grid_{dataset}_M{GRID_M}" + ("_smoke" if SMOKE else "")

t0 = time.time()
w_sample = sg.graphon(family)
per_seed, per_seed_M, pick_counts, cut_rows = [], [], {}, []
for seed in range(SEED0, SEED0 + SEEDS):
    rng, gen = np.random.default_rng((seed, sg.names().index(family))), torch.Generator().manual_seed(seed)
    acc, acc_M = {}, {}
    for k in range(K):
        A, obs, extra = prepare(sample_graph(w_sample, n, cs["AVG_DEG"], rng), gen, True)
        t = dict(A=A, obs=obs, **extra)
        torch.manual_seed(seed * 1000 + k)
        arms, picks, cuts = run_graph(t)
        P_true = eval_graphon_pairs(t["tru"][:, None], t["tru"][None, :], W_ref)
        P_M = eval_graphon_pairs(t["tru"][:, None], t["tru"][None, :], W_M)
        for kind, s in picks.items():
            pick_counts.setdefault(kind, {}).setdefault(s, 0); pick_counts[kind][s] += 1
        cut_rows.append(dict(cuts, seed=seed))
        for name, (R, u) in arms.items():
            err, ref = sq_errors(R, P_true)                # R W_M R^T against the 256-cell P
            a = acc.setdefault(name, [0.0, 0.0]); a[0] += err; a[1] += ref
            err, ref = sq_errors(R, P_M)
            a = acc_M.setdefault(name, [0.0, 0.0]); a[0] += err; a[1] += ref
    per_seed.append({name: float(np.sqrt(a[0] / a[1])) for name, a in acc.items()})
    per_seed_M.append({name: float(np.sqrt(a[0] / a[1])) for name, a in acc_M.items()})
    print(f"seed {seed}: {K} graphs  [{time.time() - t0:.0f} s]", flush=True)

names = list(per_seed[0])
e = {name: np.array([s[name] for s in per_seed]) for name in names}
e_M = {name: np.array([s[name] for s in per_seed_M]) for name in names}


def paired(a, b, e=e):
    d = e[a] - e[b]
    half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
    return dict(a=a, b=b, mean=float(d.mean()), lo=float(d.mean() - half), hi=float(d.mean() + half), per_seed=d.tolist())


competitors = ["degree rank", "fiedler rank", "angular rank", "hard EM"]
best = min(competitors, key=lambda k: e[k].mean())
tests = dict(H1=paired("soft EM", best), H2=paired("cut-norm E step", "soft EM"), H2_argmax=paired("cut-norm E step, argmax", "soft EM"))
best_M = min(competitors, key=lambda k: e_M[k].mean())
tests.update(H1_eM=paired("soft EM", best_M, e_M), H2_eM=paired("cut-norm E step", "soft EM", e_M))
c = {k: float(np.mean([r[k] for r in cut_rows])) for k in cut_rows[0] if k != "seed"}
print(f"{TAG}: true W {family} on a {GRID_M}-cell grid, {SEEDS} seeds x {K} graphs of n {n}; e against the 256-cell P")
for name in names:
    print(f"  {name:28s} e {e[name].mean():.3f}  (seeds {' '.join(f'{x:.3f}' for x in e[name])})   e_M {e_M[name].mean():.3f}", flush=True)
print(f"  start kept, graphs: {pick_counts};  worst cut (relative): soft EM {c['soft_before']:.4f} -> cut-norm E step {c['soft_after']:.4f}; truth {c['truth']:.4f}")
for k, v in tests.items():
    print(f"  {k:10s} e[{v['a']}] - e[{v['b']}] = {v['mean']:+.4f}  95% [{v['lo']:+.4f}, {v['hi']:+.4f}]", flush=True)
json.dump(dict(per_seed=per_seed, per_seed_eM=per_seed_M, tests=tests, best_competitor=best, best_competitor_eM=best_M, start_picks=pick_counts, worst_cut=c,
               config=dict(dataset=dataset, M=GRID_M, seeds=list(range(SEED0, SEED0 + SEEDS)), K=K, n=n, cut_k=E["CUT_K"],
                           cut_steps=E["CUT_STEPS"], iters=E["ITERS"], hold=E["HOLD"])),
          open(L / f"{TAG}.json", "w"), indent=1)
