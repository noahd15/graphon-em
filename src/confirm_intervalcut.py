"""Can a cut norm that leaves the fit less noise to absorb rank positions correctly? Protocol fixed in the README before
the run (2026-10-28). On confirm.py's graphs (same seeds and draws; run_graph reproduces its arms), the worst cut of the
graph against W (em_positions.py's cut_matrix) restricted to interval x interval cell sets, which is exact (for each
pair of row bounds the best column interval is the spread of the column prefix sums), measured
  interval     on the observed pairs, the pairs the E steps fit (relative to observed pairs x density)
  held-out     on the 10% of pairs every E step hides (relative to hidden pairs x density)
and, descriptive only, the any-subset worst cut on the hidden pairs (fresh ascent, as the drift check). Arms and tests
as confirm_pointcut.py: the true positions against each point arm; per graph, among each kind of EM's three starts, the
smallest cut against confirm.py's pick by objective (1).
  ./run.sh confirm_intervalcut.py gph_ring_n300          (SEED0=100 K=1 SEEDS=1 for a smoke test)
"""
import json, os, sys, time
from pathlib import Path
import numpy as np
import torch
from scipy import stats

SRC = Path(__file__).resolve().parent            # src/: the scripts
ROOT = SRC.parent                                  # the repo: results/, writeup/, data/
dataset = sys.argv[1] if len(sys.argv) > 1 else "gph_ring_n300"
FRESH_STARTS = int(os.environ.get("FRESH_STARTS", 256))
lib = (SRC / "confirm.py").read_text().split("\nt0 = time.time()")[0]
sys.argv = [str(SRC / "confirm.py"), dataset]
cs = {"__name__": "confirm_lib", "__file__": str(SRC / "confirm.py")}
exec(compile(lib, str(SRC / "confirm.py"), "exec"), cs)
sys.argv = [str(SRC / "confirm_intervalcut.py"), dataset]
SEEDS, K, SEED0, n, M, family, sg, W_true = (cs[k] for k in "SEEDS K SEED0 n M family sg W_true".split())
sample_graph, prepare, sq_errors, run_graph, onehot, START_NAMES = (cs[k] for k in "sample_graph prepare sq_errors run_graph onehot START_NAMES".split())
E = cs["ns"]["ns"]
cut_matrix, density = E["cut_matrix"], E["density"]
from cutnorm import worst_cut
L = ROOT / "results"
TRUTH = "true positions"
POINT = {TRUTH: "true positions (floor)", "hard EM": "hard EM", "soft EM, argmax": None,
         "cut-norm E step, argmax": "cut-norm E step, argmax", "degree rank": "degree rank", "fiedler rank": "fiedler rank",
         "angular rank": "angular rank"}
SOFT = ("soft EM", "cut-norm E step")      # soft R, against which the truth is reported but not tested for the verdict
MEASURES = ("interval", "held-out", "held-out any subset")
TESTED = ("interval", "held-out")


def interval_cut(U):
    """max |sum of U over rows a..b-1, columns c..d-1| over all intervals, exactly: with Q the 2-D prefix sums, for rows
    a < b the column sums are Q[b] - Q[a], and the best column interval is their max minus their min."""
    Q = np.zeros((U.shape[0] + 1, U.shape[1] + 1))
    Q[1:, 1:] = U.cumsum(0).cumsum(1)
    return max(float(((D := Q[a + 1:] - Q[a]).max(1) - D.min(1)).max()) for a in range(U.shape[0]))


def cuts(A, obs, A_h, hid, R):
    U = cut_matrix(A, obs, R, W_true).double().numpy()
    U_h = cut_matrix(A_h, hid, R, W_true).double().numpy()
    scale, scale_h = float(obs.sum()) * density, float(hid.sum()) * density
    return {"interval": interval_cut(U) / scale, "held-out": interval_cut(U_h) / scale_h,
            "held-out any subset": worst_cut(U_h, starts=FRESH_STARTS, iters=50, seed=1)[2] / scale_h}


t0 = time.time()
w_sample = sg.graphon(family)
ARMS = list(POINT) + list(SOFT)
SELECTED = [f"{kind} EM, {rule}" for kind in ("soft", "hard") for rule in ("likelihood pick",) + TESTED] + \
           [f"{kind} EM from {s}" for kind in ("soft", "hard") for s in START_NAMES]
per_seed, agree = [], {(kind, m): 0 for kind in ("soft", "hard") for m in TESTED}
for seed in range(SEED0, SEED0 + SEEDS):
    rng, gen = np.random.default_rng((seed, sg.names().index(family))), torch.Generator().manual_seed(seed)
    rows, err = [], {a: [0.0, 0.0] for a in ARMS + SELECTED}
    for k in range(K):                   # confirm.py's draws, in its order
        A, obs, extra = prepare(sample_graph(w_sample, n, 10.0, rng), gen, True)
        t = dict(A=A, obs=obs, **extra)
        P_true = cs["p_true"](t)
        hid = (extra["hidden"] | extra["hidden"].T).float()
        A_h = extra["A_full"] * hid
        torch.manual_seed(seed * 1000 + k)
        arms, picks, _ = run_graph(t)
        R = {a: arms[name][0] for a, name in POINT.items() if name}
        R["soft EM, argmax"] = onehot(arms["soft EM"][1])
        R.update({a: arms[a][0] for a in SOFT})
        row = {a: cuts(A, obs, A_h, hid, R[a]) for a in ARMS}
        for kind in ("soft", "hard"):
            c = {s: cuts(A, obs, A_h, hid, arms[f"{kind} EM from {s}"][0]) for s in START_NAMES}
            R[f"{kind} EM, likelihood pick"] = arms[f"{kind} EM"][0]
            row[f"{kind} pick"] = dict(likelihood=picks[kind])
            for m in TESTED:
                pick = min(c, key=lambda s: c[s][m])
                agree[kind, m] += pick == picks[kind]
                R[f"{kind} EM, {m}"] = arms[f"{kind} EM from {pick}"][0]
                row[f"{kind} pick"][m] = pick
            for s in START_NAMES:
                R[f"{kind} EM from {s}"] = arms[f"{kind} EM from {s}"][0]
                row[f"{kind} EM from {s}"] = c[s]
        rows.append(row)
        for a in ARMS + SELECTED:
            x, y = sq_errors(R[a], P_true); err[a][0] += x; err[a][1] += y
    s = {a: dict(e=float(np.sqrt(err[a][0] / err[a][1]))) for a in ARMS + SELECTED}
    for a in ARMS + [a for a in SELECTED if " from " in a]:
        s[a].update({m: float(np.mean([r[a][m] for r in rows])) for m in MEASURES})
    s["picks"] = [{kind: r[f"{kind} pick"] for kind in ("soft", "hard")} for r in rows]
    per_seed.append(s)
    print(f"seed {seed}: {K} graphs  [{time.time() - t0:.0f} s]", flush=True)

print(f"{dataset}: true W {family}, {SEEDS} seeds x {K} graphs (confirm.py's); interval cut / (pairs x density)")
for a in ARMS + [a for a in SELECTED if " from " in a]:
    print(f"  {a:24s} e {np.mean([s[a]['e'] for s in per_seed]):.3f}   " + "   ".join(
        f"{m} {np.mean([s[a][m] for s in per_seed]):.4f}" for m in MEASURES), flush=True)
rho = {m: [stats.spearmanr([s[a][m] for a in POINT], [s[a]["e"] for a in POINT])[0] for s in per_seed] for m in MEASURES}
for m in MEASURES:
    print(f"  Spearman({m} cut, e) over the point arms, per seed: {' '.join(f'{x:+.2f}' for x in rho[m])}")


def interval(d):
    d = np.asarray(d)
    half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
    return dict(mean=float(d.mean()), lo=float(d.mean() - half), hi=float(d.mean() + half), per_seed=d.tolist())


tests, verdict = {}, {}
others = [a for a in POINT if a != TRUTH]
for m in MEASURES:
    for a in others + list(SOFT):
        tests[f"truth_vs_{a}_{m}"] = dict(a=TRUTH, b=a, measure=m, **interval([s[TRUTH][m] - s[a][m] for s in per_seed]))
for m in TESTED:
    correct = all(tests[f"truth_vs_{a}_{m}"]["hi"] < 0 for a in others)
    fails = any(tests[f"truth_vs_{a}_{m}"]["lo"] > 0 for a in ("hard EM", "soft EM, argmax"))
    verdict[m] = "ranks points correctly" if correct else "objective fails" if fails else "mixed"
    for kind in ("soft", "hard"):
        d = interval([s[f"{kind} EM, {m}"]["e"] - s[f"{kind} EM, likelihood pick"]["e"] for s in per_seed])
        d["verdict"] = "better" if d["hi"] < 0 else "worse" if d["lo"] > 0 else "tie"
        d["agree"] = f"{agree[kind, m]} of {SEEDS * K} graphs"
        tests[f"select_{kind}_{m}"] = dict(a=f"{kind} EM, {m} pick", b=f"{kind} EM, likelihood pick", measure="e", **d)
for k, v in tests.items():
    extra = {kk: v[kk] for kk in ("verdict", "agree") if kk in v}
    print(f"  {k:44s} [{v['a']}] - [{v['b']}] = {v['mean']:+.4f}  95% [{v['lo']:+.4f}, {v['hi']:+.4f}]  {extra or ''}", flush=True)
print(f"  point ranking: {verdict}")
json.dump(dict(per_seed=per_seed, tests=tests, verdict=verdict, spearman_per_seed=rho,
               config=dict(dataset=dataset, seeds=list(range(SEED0, SEED0 + SEEDS)), K=K, n=n, M=M, fresh_starts=FRESH_STARTS)),
          open(L / f"confirm_intervalcut_{dataset}{'' if SEED0 == 0 and K == 10 and SEEDS == 3 else '_smoke'}.json", "w"), indent=1)
