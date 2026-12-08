"""Does the cut norm rank point positions correctly, and can it choose the start where it cannot fit positions? Protocols
fixed in the README before the run (2026-10-28). On confirm.py's graphs (same seeds and draws; run_graph reproduces its
arms), the worst cut of the graph against W (em_positions.py's cut_matrix, relative to observed pairs x density) by the
drift check's three measures (optimizer, fresh, coarse; confirm_cutcheck.py), for
  point arms   true positions, hard EM, soft EM argmax, cut-norm E step argmax, degree / Fiedler / angular rank (each
               node on its two bracketing cells, onehot), with soft EM as the soft reference
  start arms   soft EM and hard EM from each start; per graph the start with the smallest fresh worst cut is kept and
               compared with confirm.py's pick by objective (1)
  ./run.sh confirm_pointcut.py gph_ring_n300          (SEED0=100 K=1 SEEDS=1 for a smoke test)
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
sys.argv = [str(SRC / "confirm_pointcut.py"), dataset]
SEEDS, K, SEED0, n, M, family, sg, W_true = (cs[k] for k in "SEEDS K SEED0 n M family sg W_true".split())
sample_graph, prepare, sq_errors, run_graph, onehot, START_NAMES = (cs[k] for k in "sample_graph prepare sq_errors run_graph onehot START_NAMES".split())
E = cs["ns"]["ns"]
cut_matrix, density, CUT_STARTS = E["cut_matrix"], E["density"], E["CUT_STARTS"]
from cutnorm import coarsen, exact, worst_cut
L = ROOT / "results"
TRUTH = "true positions"
POINT = {TRUTH: "true positions (floor)", "hard EM": "hard EM", "soft EM, argmax": None,
         "cut-norm E step, argmax": "cut-norm E step, argmax", "degree rank": "degree rank", "fiedler rank": "fiedler rank",
         "angular rank": "angular rank"}
SOFT_REF = "soft EM"
MEASURES = ("optimizer", "fresh", "coarse")


def cuts(A, obs, R):
    U = cut_matrix(A, obs, R, W_true).double().numpy()
    scale = float(obs.sum()) * density
    return dict(optimizer=worst_cut(U, starts=CUT_STARTS, iters=30)[2] / scale,
                fresh=worst_cut(U, starts=FRESH_STARTS, iters=50, seed=1)[2] / scale,
                coarse=exact(coarsen(U, K_COARSE)) * M ** 2 / scale)


t0 = time.time()
w_sample = sg.graphon(family)
ARMS = list(POINT) + [SOFT_REF]
SELECTED = [f"{kind} EM, {rule}" for kind in ("soft", "hard") for rule in ("likelihood pick", "cut pick")] + \
           [f"{kind} EM from {s}" for kind in ("soft", "hard") for s in START_NAMES]
per_seed, agree = [], {"soft": 0, "hard": 0}
for seed in range(SEED0, SEED0 + SEEDS):
    rng, gen = np.random.default_rng((seed, sg.names().index(family))), torch.Generator().manual_seed(seed)
    rows, err = [], {a: [0.0, 0.0] for a in ARMS + SELECTED}
    for k in range(K):                   # confirm.py's draws, in its order
        A, obs, extra = prepare(sample_graph(w_sample, n, 10.0, rng), gen, True)
        t = dict(A=A, obs=obs, **extra)
        P_true = cs["p_true"](t)
        torch.manual_seed(seed * 1000 + k)
        arms, picks, _ = run_graph(t)
        R = {a: arms[name][0] for a, name in POINT.items() if name}
        R["soft EM, argmax"] = onehot(arms["soft EM"][1])
        R[SOFT_REF] = arms[SOFT_REF][0]
        row = {a: cuts(A, obs, R[a]) for a in ARMS}
        for kind in ("soft", "hard"):
            c = {s: cuts(A, obs, arms[f"{kind} EM from {s}"][0]) for s in START_NAMES}
            pick = min(c, key=lambda s: c[s]["fresh"])
            agree[kind] += pick == picks[kind]
            R[f"{kind} EM, likelihood pick"] = arms[f"{kind} EM"][0]
            R[f"{kind} EM, cut pick"] = arms[f"{kind} EM from {pick}"][0]
            for s in START_NAMES:
                R[f"{kind} EM from {s}"] = arms[f"{kind} EM from {s}"][0]
                row[f"{kind} EM from {s}"] = c[s]
            row[f"{kind} pick"] = dict(likelihood=picks[kind], cut=pick)
        rows.append(row)
        for a in ARMS + SELECTED:
            x, y = sq_errors(R[a], P_true); err[a][0] += x; err[a][1] += y
    s = {a: dict({m: float(np.mean([r[a][m] for r in rows])) for m in MEASURES}, e=float(np.sqrt(err[a][0] / err[a][1])))
         for a in ARMS}
    s.update({a: dict(e=float(np.sqrt(err[a][0] / err[a][1]))) for a in SELECTED})
    for a in SELECTED:
        if " from " in a:
            s[a].update({m: float(np.mean([r[a][m] for r in rows])) for m in MEASURES})
    s["picks"] = [{kind: r[f"{kind} pick"] for kind in ("soft", "hard")} for r in rows]
    per_seed.append(s)
    print(f"seed {seed}: {K} graphs  [{time.time() - t0:.0f} s]", flush=True)

print(f"{dataset}: true W {family}, {SEEDS} seeds x {K} graphs (confirm.py's); worst cut / (observed pairs x density)")
for a in ARMS + [a for a in SELECTED if " from " in a]:
    print(f"  {a:24s} e {np.mean([s[a]['e'] for s in per_seed]):.3f}   " + "   ".join(
        f"{m} {np.mean([s[a][m] for s in per_seed]):.4f}" for m in MEASURES), flush=True)
rho = [stats.spearmanr([s[a]["fresh"] for a in POINT], [s[a]["e"] for a in POINT])[0] for s in per_seed]
print(f"  Spearman(fresh worst cut, e) over the point arms, per seed: {' '.join(f'{x:+.2f}' for x in rho)}")


def interval(d):
    d = np.asarray(d)
    half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
    return dict(mean=float(d.mean()), lo=float(d.mean() - half), hi=float(d.mean() + half), per_seed=d.tolist())


tests = {}
for a in POINT:
    if a == TRUTH:
        continue
    for m in MEASURES:
        tests[f"truth_vs_{a}_{m}"] = dict(a=TRUTH, b=a, measure=m, **interval([s[TRUTH][m] - s[a][m] for s in per_seed]))
others = [a for a in POINT if a != TRUTH]
ranks_correctly = all(tests[f"truth_vs_{a}_{m}"]["hi"] < 0 for a in others for m in ("fresh", "coarse"))
fails = any(tests[f"truth_vs_{a}_{m}"]["lo"] > 0 for a in ("hard EM", "soft EM, argmax") for m in ("fresh", "coarse"))
verdict = "ranks points correctly" if ranks_correctly else "objective fails" if fails else "mixed"
for kind in ("soft", "hard"):
    d = interval([s[f"{kind} EM, cut pick"]["e"] - s[f"{kind} EM, likelihood pick"]["e"] for s in per_seed])
    d["verdict"] = "better" if d["hi"] < 0 else "worse" if d["lo"] > 0 else "tie"
    d["agree"] = f"{agree[kind]} of {SEEDS * K} graphs"
    d["best_start_ceiling_e"] = float(np.mean([min(s[f"{kind} EM from {st}"]["e"] for st in START_NAMES) for s in per_seed]))
    tests[f"select_{kind}"] = dict(a=f"{kind} EM, cut pick", b=f"{kind} EM, likelihood pick", measure="e", **d)
for k, v in tests.items():
    extra = {kk: v[kk] for kk in ("verdict", "agree", "best_start_ceiling_e") if kk in v}
    print(f"  {k:40s} {v['measure']:9s} [{v['a']}] - [{v['b']}] = {v['mean']:+.4f}  95% [{v['lo']:+.4f}, {v['hi']:+.4f}]  {extra or ''}", flush=True)
print(f"  point ranking: {verdict}")
json.dump(dict(per_seed=per_seed, tests=tests, verdict=verdict, spearman_per_seed=rho,
               config=dict(dataset=dataset, seeds=list(range(SEED0, SEED0 + SEEDS)), K=K, n=n, M=M,
                           optimizer_starts=CUT_STARTS, fresh_starts=FRESH_STARTS, k_coarse=K_COARSE)),
          open(L / f"confirm_pointcut_{dataset}{'' if SEED0 == 0 and K == 10 and SEEDS == 3 else '_smoke'}.json", "w"), indent=1)
