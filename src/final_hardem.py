"""Final report, item 2: the hard EM protocol (PROTOCOL_final.md, fixed before the run). H1 on sbm5 and ring at the true W,
with hard EM given the same three starts as soft EM (Fiedler, degree, angular) and the start kept per graph by its own
objective, the complete-data log-likelihood of its cells on the observed pairs:
  ll_c(a) = sum_{i<j observed} A_ij log W(a_i, a_j) + (1 - A_ij) log(1 - W(a_i, a_j))
confirm.py's sampler, mask (10%), arms and e; fresh seeds 5-9 x 10 graphs, n 300.
  H1        soft EM (start kept by objective (1)) minus the best competitor among the degree, Fiedler and angular ranks and
            hard EM (start kept by ll_c); best = lowest mean e over the seeds; holds on a family if the paired t 95% interval
            is below zero; H1 holds if it holds on both families (rule unchanged from confirm.py)
  split     soft (selected) - hard (Fiedler only) = [soft (selected) - hard (selected)] + [hard (selected) - hard (Fiedler)],
            each with its interval, plus the Fiedler-only pair soft (Fiedler) - hard (Fiedler) (descriptive)
  ./run.sh final_hardem.py gph_ring_n300          (SEED0=100 SEEDS=1 K=1 for a smoke test, tag _smoke)
"""
import json, os, sys, time
from pathlib import Path
import numpy as np
import torch
from scipy import stats

SRC = Path(__file__).resolve().parent            # src/: the scripts
ROOT = SRC.parent                                  # the repo: results/, writeup/, data/
dataset = sys.argv[1] if len(sys.argv) > 1 else "gph_ring_n300"
os.environ.setdefault("SEEDS", "5"); os.environ.setdefault("SEED0", "5")
lib = (SRC / "confirm.py").read_text().split("\nt0 = time.time()")[0]
sys.argv = [str(SRC / "confirm.py"), dataset]
cs = {"__name__": "confirm_lib", "__file__": str(SRC / "confirm.py")}
exec(compile(lib, str(SRC / "confirm.py"), "exec"), cs)
sys.argv = [str(SRC / "final_hardem.py"), dataset]
SEEDS, K, SEED0, n, M, family, sg, W = (cs[k] for k in "SEEDS K SEED0 n M family sg W_true".split())
sample_graph, prepare, STARTS, objective, onehot, sq_errors, p_true = (cs[k] for k in
    "sample_graph prepare STARTS objective onehot sq_errors p_true".split())
soft_init, soft_e_step, hard_e_step, logs, cand, uniform = (cs[k] for k in "soft_init soft_e_step hard_e_step logs cand uniform".split())
L = ROOT / "results"
SMOKE = not (SEED0 == 5 and SEEDS == 5 and K == 10)
TAG = f"final_hardem_{dataset}" + ("_smoke" if SMOKE else "")
START_NAMES = ("fiedler", "degree", "angular")
log_on, log_off = logs(W)


def complete_ll(A, obs, u):
    """Complete-data log-likelihood of grid positions u on the observed pairs, per observed pair."""
    a = (u * (M - 1)).round().long()
    lon, loff = log_on[a][:, a], log_off[a][:, a]
    return float((A * lon + (obs - A) * loff).sum() / 2) / float(obs.sum() / 2)


def run_graph(t):
    A, obs = t["A"], t["obs"]
    arms, ll_c, obj1 = {}, {}, {}
    for s in START_NAMES:
        u0 = STARTS[s](t)
        arms[f"{s} rank"] = onehot(u0)
        arms[f"soft EM from {s}"] = soft_e_step(A, obs, soft_init(u0), W, uniform)
        u = hard_e_step(A, obs, u0.clone(), W, uniform)
        arms[f"hard EM from {s}"] = onehot(u)
        ll_c[s] = complete_ll(A, obs, u)
        obj1[s] = objective(A, obs, arms[f"hard EM from {s}"], W)          # confirm.py's rule on hard EM, for the agreement count
    soft_obj = {s: objective(A, obs, arms[f"soft EM from {s}"], W) for s in START_NAMES}
    picks = dict(soft=max(soft_obj, key=soft_obj.get), hard=max(ll_c, key=ll_c.get), hard_obj1=max(obj1, key=obj1.get))
    arms["soft EM"] = arms[f"soft EM from {picks['soft']}"]
    arms["hard EM"] = arms[f"hard EM from {picks['hard']}"]
    arms["true positions (floor)"] = onehot(t["tru"])
    return arms, picks


t0 = time.time()
w_sample = sg.graphon(family)
per_seed, pick_counts, agree = [], {}, 0
for seed in range(SEED0, SEED0 + SEEDS):
    rng, gen = np.random.default_rng((seed, sg.names().index(family))), torch.Generator().manual_seed(seed)
    acc = {}
    for k in range(K):
        A, obs, extra = prepare(sample_graph(w_sample, n, cs["AVG_DEG"], rng), gen, True)
        t = dict(A=A, obs=obs, **extra)
        torch.manual_seed(seed * 1000 + k)
        arms, picks = run_graph(t)
        P_true = p_true(t)
        agree += picks["hard"] == picks["hard_obj1"]
        for kind, s in picks.items():
            pick_counts.setdefault(kind, {}).setdefault(s, 0); pick_counts[kind][s] += 1
        for name, R in arms.items():
            err, ref = sq_errors(R, P_true)
            a = acc.setdefault(name, [0.0, 0.0]); a[0] += err; a[1] += ref
    per_seed.append({name: float(np.sqrt(a[0] / a[1])) for name, a in acc.items()})
    print(f"seed {seed}: {K} graphs  [{time.time() - t0:.0f} s]", flush=True)

names = list(per_seed[0])
e = {name: np.array([s[name] for s in per_seed]) for name in names}


def paired(a, b):
    d = e[a] - e[b]
    half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
    return dict(a=a, b=b, mean=float(d.mean()), lo=float(d.mean() - half), hi=float(d.mean() + half), per_seed=d.tolist())


competitors = ["degree rank", "fiedler rank", "angular rank", "hard EM"]
best = min(competitors, key=lambda k: e[k].mean())
tests = dict(H1=paired("soft EM", best),
             H1_fiedler_start=paired("soft EM from fiedler", min(competitors[:3] + ["hard EM from fiedler"], key=lambda k: e[k].mean())),
             soft_sel_minus_hard_fiedler=paired("soft EM", "hard EM from fiedler"),
             soft_sel_minus_hard_sel=paired("soft EM", "hard EM"),
             hard_sel_minus_hard_fiedler=paired("hard EM", "hard EM from fiedler"),
             soft_fiedler_minus_hard_fiedler=paired("soft EM from fiedler", "hard EM from fiedler"),
             soft_sel_minus_soft_fiedler=paired("soft EM", "soft EM from fiedler"))
tests["H1"]["holds"] = bool(tests["H1"]["hi"] < 0)
print(f"{TAG}: true W {family}, {SEEDS} seeds x {K} graphs of n {n}; e = ||P_hat - P||_F / ||P||_F")
for name in names:
    print(f"  {name:24s} e {e[name].mean():.3f}  (seeds {' '.join(f'{x:.3f}' for x in e[name])})", flush=True)
print(f"  start kept, graphs: {pick_counts}; hard EM pick by ll_c agrees with objective (1) on {agree}/{SEEDS * K}")
for k, v in tests.items():
    print(f"  {k:32s} e[{v['a']}] - e[{v['b']}] = {v['mean']:+.4f}  95% [{v['lo']:+.4f}, {v['hi']:+.4f}]"
          + (f"  holds {v['holds']}" if "holds" in v else ""), flush=True)
PROTOCOL_NOTE = ("confirm.py (2026-10-28 protocol) already gave hard EM the three starts (Fiedler, degree, angular) and kept one per graph by "
                 "objective (1) at its one-hot R, which equals the complete-data log-likelihood up to a constant (n log M). Checked before "
                 "this run on confirm.py's seed 0 (sbm5 and ring, 10 graphs each): the two rules pick the same start on 20/20 graphs. "
                 "This run keeps the start by the complete-data log-likelihood itself; it is the H1 rerun on fresh seeds 5-9 with the same rule.")
json.dump(dict(protocol_note=PROTOCOL_NOTE, per_seed=per_seed, tests=tests, best_competitor=best, start_picks=pick_counts, hard_pick_agreement=agree,
               config=dict(dataset=dataset, seeds=list(range(SEED0, SEED0 + SEEDS)), K=K, n=n, M=M, hold=cs["ns"]["ns"]["HOLD"],
                           iters=cs["ns"]["ITERS"], hard_sweeps=cs["ns"]["ns"]["HARD_SWEEPS"])),
          open(L / f"{TAG}.json", "w"), indent=1)
