"""H2 with W learned (proposal week 2: the cut-norm E step inside the full EM loop), protocol fixed in the README before
the run (2026-10-28). Per seed, K fresh training graphs and K fresh test graphs (confirm.py's sampler, separate streams):
  start    each of the Fiedler, degree, angular starts gives a round-0 W (M step at the start positions); the start with the
           highest objective (1) summed over the training graphs is kept (no truth used); both arms train from it
  likelihood arm   ROUNDS x (soft E step, M step)
  cut arm          ROUNDS x (soft E step, then the per-graph cut-norm E step warm-started from it, M step); the pooled
                   form of (2) is zero after an unshrunk M step, so only the per-graph form can move
  test     under each arm's own W: soft EM from the three starts kept per graph by objective (1); the cut arm then takes
           the cut-norm E step. e(R) with P_hat = R W R^T under that W (invariant to rearranging W), so the arms compare
           by edge probabilities, not by coordinates
  H2 (learned W)   e(cut arm) - e(likelihood arm), paired over seeds, t interval; refuted if below zero on a family
Cut distance of each learned W to the truth (em_positions.py's cut_report on the training responsibilities) alongside.
  ./run.sh confirm_learned.py gph_sbm5_n300          (SEED0=100 K=2 SEEDS=1 ROUNDS=1 for a smoke test)
  K_TRAIN=20 ./run.sh confirm_learned.py gph_sbm5_n300   K_TRAIN training graphs per seed, K test graphs
"""
import json, os, sys, time
from pathlib import Path
import numpy as np
import torch
from scipy import stats

SRC = Path(__file__).resolve().parent            # src/: the scripts
ROOT = SRC.parent                                  # the repo: results/, writeup/, data/
dataset = sys.argv[1] if len(sys.argv) > 1 else "gph_sbm5_n300"
ROUNDS = int(os.environ.get("ROUNDS", 8))
lib = (SRC / "confirm.py").read_text().split("\nt0 = time.time()")[0]
sys.argv = [str(SRC / "confirm.py"), dataset]
cs = {"__name__": "confirm_lib", "__file__": str(SRC / "confirm.py")}
exec(compile(lib, str(SRC / "confirm.py"), "exec"), cs)
sys.argv = [str(SRC / "confirm_learned.py"), dataset]
SEEDS, K, SEED0, n, M, family, density, sg, uniform = (cs[k] for k in "SEEDS K SEED0 n M family density sg uniform".split())
sample_graph, prepare, objective, sq_errors, STARTS, START_NAMES = (cs[k] for k in
    "sample_graph prepare objective sq_errors STARTS START_NAMES".split())
soft_init, soft_e_step, cand, W_true = (cs[k] for k in "soft_init soft_e_step cand W_true".split())
E = cs["ns"]["ns"]                      # em_positions.py's namespace
m_step, cut_e_step, cut_report, eval_graphon_pairs = (E[k] for k in "m_step cut_e_step cut_report eval_graphon_pairs".split())
L = ROOT / "results"
K_TRAIN = int(os.environ.get("K_TRAIN", K))


def draw(rng, gen, hold, count):
    out = []
    for _ in range(count):
        A, obs, extra = prepare(sample_graph(w_sample, n, 10.0, rng), gen, hold)
        out.append(dict(A=A, obs=obs, **extra))
    return out


def train(graphs, rs, W, cut):
    for _ in range(ROUNDS):
        rs = [soft_e_step(t["A"], t["obs"], r, W, uniform) for t, r in zip(graphs, rs)]
        if cut:
            rs = [cut_e_step(t["A"], t["obs"], r, W)[0] for t, r in zip(graphs, rs)]
        W, _ = m_step([(t["A"], t["obs"], None) for t in graphs], rs, W, False)
    return W, rs


def positions(t, W, cut):
    rs = {s: soft_e_step(t["A"], t["obs"], soft_init(STARTS[s](t)), W, uniform) for s in START_NAMES}
    r = max(rs.values(), key=lambda r: objective(t["A"], t["obs"], r, W))
    return cut_e_step(t["A"], t["obs"], r, W)[0] if cut else r


t0 = time.time()
w_sample = sg.graphon(family)
fi = sg.names().index(family)
per_seed = []
for seed in range(SEED0, SEED0 + SEEDS):
    trains = draw(np.random.default_rng((seed, fi, 1)), torch.Generator().manual_seed(seed), False, K_TRAIN)
    tests = draw(np.random.default_rng((seed, fi, 2)), torch.Generator().manual_seed(seed + 10_000), True, K)
    W0, ll0 = {}, {}
    for s in START_NAMES:
        rs = [soft_init(STARTS[s](t)) for t in trains]
        W0[s] = m_step([(t["A"], t["obs"], None) for t in trains], rs, torch.full((M, M), density), False)[0]
        ll0[s] = sum(objective(t["A"], t["obs"], r, W0[s]) for t, r in zip(trains, rs))
    start = max(ll0, key=ll0.get)
    res = dict(start=start)
    for arm, cut in (("likelihood", False), ("cut-norm", True)):
        W, rs = train(trains, [soft_init(STARTS[start](t)) for t in trains], W0[start], cut)
        E["graphs"] = [(t["A"], t["obs"], None) for t in trains]
        cr = cut_report(W, rs, f"seed {seed}, {arm} arm", [t["tru"] for t in trains])
        err = ref = 0.0
        for t in tests:
            a, b = sq_errors(positions(t, W, cut), cs["p_true"](t), W); err += a; ref += b
        res[arm] = dict(e=float(np.sqrt(err / ref)), cut_em=cr["em"]["ascent"], cut_identity=cr["identity"]["ascent"])
        print(f"seed {seed} (start {start}) {arm:10s} arm: e {res[arm]['e']:.3f}   cut distance of W to truth: em alignment "
              f"{res[arm]['cut_em']:.3f}, identity {res[arm]['cut_identity']:.3f}   [{time.time() - t0:.0f} s]", flush=True)
    per_seed.append(res)

d = np.array([r["cut-norm"]["e"] - r["likelihood"]["e"] for r in per_seed])
half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
h2 = dict(mean=float(d.mean()), lo=float(d.mean() - half), hi=float(d.mean() + half), per_seed=d.tolist(), refuted=bool(d.mean() + half < 0))
print(f"{dataset}: learned W, {SEEDS} seeds x {K_TRAIN} train + {K} test graphs, {ROUNDS} rounds")
for arm in ("likelihood", "cut-norm"):
    print(f"  {arm:10s} arm  e {np.mean([r[arm]['e'] for r in per_seed]):.3f}   cut distance (em alignment) {np.mean([r[arm]['cut_em'] for r in per_seed]):.3f}")
print(f"  H2 (learned W)  e[cut-norm] - e[likelihood] = {h2['mean']:+.4f}  95% [{h2['lo']:+.4f}, {h2['hi']:+.4f}]  refuted {h2['refuted']}", flush=True)
json.dump(dict(per_seed=per_seed, H2_learned=h2, config=dict(dataset=dataset, seeds=list(range(SEED0, SEED0 + SEEDS)), K=K, k_train=K_TRAIN, n=n, M=M,
               rounds=ROUNDS, pseudo=E["PSEUDO"], cut_steps=E["CUT_STEPS"])),
          open(L / f"confirm_learned_{dataset}{'' if K_TRAIN == K else f'_ktrain{K_TRAIN}'}{'' if SEED0 == 0 and K == 10 and SEEDS == 3 and ROUNDS == 8 else '_smoke'}.json", "w"), indent=1)
