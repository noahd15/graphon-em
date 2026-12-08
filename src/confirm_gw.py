"""Gromov-Wasserstein (GW) ordering baseline (gw_order.py) beside the degree, Fiedler, angular and EM orderings, on
synthetic graphs from known graphons. New file: confirm.py, em_explore.py and their results are untouched; confirm.py is
executed up to its runs for its sampler, starts and estimator, and GW is added to its STARTS dict at run time.
  graphs     confirm.py's: per seed, K fresh graphs of the split's n from the true W (graphdiff's split sampler,
             relabelled, HOLD mask), the same seed streams, so the same graphs as confirm.py's seeds
  orderings  every arm ends in an ordering of the nodes (positions as even ranks; soft EM's MAP cells, ties by posterior mean)
    no W       degree rank, Fiedler rank, angular rank (em_explore.py's STARTS)
    true W     soft EM (confirm.py's: three starts kept per graph by objective (1)); GW to the true W from the Fiedler
               start; GW from each of the three starts kept per graph by the lower GW objective at its final ordering's
               interval coupling (gw_order.hard_loss; no truth used, no epsilon); ring only:
               GW from Fiedler with the circular projection
    learned W  no truth, pooled over the seed's K graphs. GW alternating: W by em_positions.m_step from the current
               orderings (shrunk to the previous W by PSEUDO pairs, the first from the flat density), GW realigns every
               graph, until no ordering moves (Spearman with the last round > 0.999) or ROUNDS. Learned soft EM:
               confirm_learned.py's likelihood arm from the Fiedler start (ROUNDS x (soft E step, M step)), MAP cells
    reference  the true ordering
  scores     rank correlation: em_positions.score's (|Spearman| with the true positions, so up to reflection; ring: the
             best over rotations as well, since a rotated ring is the same graphon); W error of the ordering: W_hat by
             m_step from the ordering alone (pooled over the seed's graphs, from the flat density), then
             e_W = ||R W_hat R^T - P||_F / ||P||_F pooled over the graphs (the proposal's e, invariant to rearranging W)
             and L2_W = ||W_hat - W||_F / ||W||_F on a 32 x 32 grid at the best reflection (ring: and rotation);
             sbm5 only, block ARI: the ordering cut into 5 equal runs against the true blocks floor(5 t) (sbm5's blocks
             are equal, so any block order is the same graphon and Spearman penalises a correct grouping in another order);
             seconds per graph to produce the ordering (learned arms: the whole loop over the K graphs / K)
  tests      paired over seeds, t interval with SEEDS - 1 dof, on the rank correlation, e_W (sbm5: and block ARI): GW (true W, Fiedler) -
             Fiedler rank; GW (true W, best start) - soft EM; GW alternating - learned soft EM; GW alternating - Fiedler
  epsilon    fixed before the main run by MODE=tune on separate seeds (SEED0 100, 4 graphs), eps_rel in 0.3 / 1 / 3, by
             the lowest e_W averaged over the four families: 0.3 (true-W GW from Fiedler 0.644 / 0.649 / 0.708 at 0.3 / 1 / 3;
             best start 0.632 / 0.637 / -; alternating 0.726 / 0.726 / 0.769); no plan needed a retry at 0.3
  ./run.sh confirm_gw.py gph_sbm5_n300                  main: results/confirm_gw_<dataset>.json
  MODE=tune ./run.sh confirm_gw.py gph_sbm5_n300        epsilon: results/confirm_gw_tune_<dataset>.json
  MODE=timing ./run.sh confirm_gw.py gph_sbm5_n300      seconds and rank correlation at n 100 / 300 / 1000 / 3000 (fixed
                                                        density); GW on a 1000-node subsample at n 3000
  MODE=population ./run.sh confirm_gw.py gph_sbm5_n300  GW barycenter over graphs of n 150 / 300 / 600 (fixed density),
                                                        each graph aligned to it, against GW alternating and learned EM
"""
import json, os, sys, time
from pathlib import Path
import numpy as np
import torch
from scipy import stats
from sklearn.metrics import adjusted_rand_score

SRC = Path(__file__).resolve().parent            # src/: the scripts
ROOT = SRC.parent                                  # the repo: results/, writeup/, data/
sys.path.insert(0, str(SRC))
dataset = sys.argv[1] if len(sys.argv) > 1 else "gph_sbm5_n300"
MODE = os.environ.get("MODE", "main")
lib = (SRC / "confirm.py").read_text().split("\nt0 = time.time()")[0]
sys.argv = [str(SRC / "confirm.py"), dataset]
cs = {"__name__": "confirm_lib", "__file__": str(SRC / "confirm.py")}
exec(compile(lib, str(SRC / "confirm.py"), "exec"), cs)
sys.argv = [str(SRC / "confirm_gw.py"), dataset]
M, cand, soft_init, soft_e_step, prepare, score, sample_graph, sg, family, n_split = (cs[k] for k in
    "M cand soft_init soft_e_step prepare score sample_graph sg family n_split".split())
W_true, uniform, density, STARTS, START_NAMES, objective, onehot, sq_errors, p_true = (cs[k] for k in
    "W_true uniform density STARTS START_NAMES objective onehot sq_errors p_true".split())
m_step = cs["ns"]["ns"]["m_step"]
from gw_order import K_GRID, alternate, barycenter, coarsen, even_ranks, gw_order, hard_loss, make_gw_start

SEEDS, KG = int(os.environ.get("SEEDS", 5)), int(os.environ.get("K", 10))
SEED0 = int(os.environ.get("SEED0", 100 if MODE == "tune" else 0))
EPS_REL = float(os.environ.get("EPS_REL", 0.3))     # MODE=tune pick (results/confirm_gw_tune_*.json), see the docstring
ROUNDS, ERR_GRID = int(os.environ.get("ROUNDS", 8)), 32
RING, BLOCKS = family == "ring", 5 if family == "sbm5" else None
L = ROOT / "results"
WK_true = coarsen(W_true, K_GRID)
STARTS["gw"] = make_gw_start(W_true, STARTS["fiedler"], eps_rel=EPS_REL)     # GW as an option in the STARTS interface


def deg(n):
    return 10.0 * (n - 1) / (n_split - 1)      # confirm.py's AVG_DEG: the split's density at any n


def draw(seed, count, sizes=None):
    rng, gen = np.random.default_rng((seed, sg.names().index(family))), torch.Generator().manual_seed(seed)
    out = []
    for k in range(count):
        n = sizes[k] if sizes else n_split
        A, obs, extra = prepare(sample_graph(sg.graphon(family), n, deg(n), rng), gen, True)
        out.append(dict(A=A, obs=obs, **extra))
    return out


def em_order(r):
    return even_ranks((cand[r.argmax(1)] + 1e-6 * (r @ cand)).numpy())


def estimate_from(ts, us, W_prev=None):
    W_prev = torch.full((M, M), density) if W_prev is None else W_prev
    return m_step([(t["A"], t["obs"], None) for t in ts], [onehot(u) for u in us], W_prev, False)[0]


def pooled_estimator():
    state = {}
    def est(ts, us):
        state["W"] = estimate_from(ts, us, state.get("W"))
        return state["W"]
    return est


def learned_em(ts, u0s):
    rs = [soft_init(u) for u in u0s]
    W = m_step([(t["A"], t["obs"], None) for t in ts], rs, torch.full((M, M), density), False)[0]
    for _ in range(ROUNDS):
        rs = [soft_e_step(t["A"], t["obs"], r, W, uniform) for t, r in zip(ts, rs)]
        W = m_step([(t["A"], t["obs"], None) for t in ts], rs, W, False)[0]
    return [em_order(r) for r in rs], W


def w_l2(W_hat):
    a, b = coarsen(W_hat, ERR_GRID), coarsen(W_true, ERR_GRID)
    cands = [a, a[::-1, ::-1]]
    if RING:
        cands = [np.roll(np.roll(c, s, 0), s, 1) for c in cands for s in range(ERR_GRID)]
    return float(min(np.linalg.norm(c - b) for c in cands) / np.linalg.norm(b))


def evaluate(ts, us):
    """(mean rank correlation, per-graph rank correlations, e_W, L2_W, block ARI or None) of one arm's orderings."""
    rhos = [float(score(t, u, W_true)[1]) for t, u in zip(ts, us)]
    ari = None if BLOCKS is None else float(np.mean([adjusted_rand_score(
        (t["tru"].numpy() * BLOCKS).astype(int).clip(max=BLOCKS - 1), (np.asarray(u) * BLOCKS).astype(int).clip(max=BLOCKS - 1))
        for t, u in zip(ts, us)]))
    W_hat = estimate_from(ts, us)
    err = ref = 0.0
    for t, u in zip(ts, us):
        a, b = sq_errors(onehot(u), p_true(t), W_hat); err += a; ref += b
    return float(np.mean(rhos)), rhos, float(np.sqrt(err / ref)), w_l2(W_hat), ari


def timed(f):
    t0 = time.time(); out = f(); return out, time.time() - t0


def run_arms(ts, eps_rel, arms=None):
    """{arm: (orderings, seconds per graph, extra)} for the graphs ts."""
    out = {}
    want = lambda a: arms is None or a in arms
    for s, label in (("degree", "degree rank"), ("fiedler", "fiedler rank"), ("angular", "angular rank")):
        if want(label):
            res = [timed(lambda: STARTS[s](t)) for t in ts]
            out[label] = ([r[0] for r in res], float(np.mean([r[1] for r in res])), {})
    starts = {s: [STARTS[s](t) for t in ts] for s in START_NAMES}
    if want("soft EM (true W)"):
        us, sec = [], []
        for t in ts:
            t0 = time.time()
            rs = {s: soft_e_step(t["A"], t["obs"], soft_init(STARTS[s](t)), W_true, uniform) for s in START_NAMES}
            us.append(em_order(max(rs.values(), key=lambda r: objective(t["A"], t["obs"], r, W_true)))); sec.append(time.time() - t0)
        out["soft EM (true W)"] = (us, float(np.mean(sec)), {})
    gw = {s: [gw_order(t["A"], WK_true, u, eps_rel=eps_rel) for t, u in zip(ts, starts[s])] for s in START_NAMES}
    rec = lambda rs: dict(retries=int(sum(r["retries"] for r in rs)), iters=float(np.mean([r["iters"] for r in rs])),
                          eps_rel_used=float(max(r["eps_rel_used"] for r in rs)))
    if want("GW (true W) from fiedler"):
        g = gw["fiedler"]
        out["GW (true W) from fiedler"] = ([x[0] for x in g], float(np.mean([x[1]["seconds"] for x in g])), rec([x[1] for x in g]))
    if want("GW (true W), best start"):
        hl = [{s: hard_loss(t["A"], WK_true, gw[s][i][0]) for s in START_NAMES} for i, t in enumerate(ts)]
        picks = [min(h, key=h.get) for h in hl]
        best = [gw[s][i] for i, s in enumerate(picks)]
        out["GW (true W), best start"] = ([x[0] for x in best], float(np.mean([sum(gw[s][i][1]["seconds"] for s in START_NAMES) for i in range(len(ts))])),
                                          dict(rec([x[1] for x in best]), picks={s: picks.count(s) for s in START_NAMES}))
    if RING and want("GW (true W) from fiedler, circular"):
        g = [gw_order(t["A"], WK_true, u, eps_rel=eps_rel, circular=True) for t, u in zip(ts, starts["fiedler"])]
        out["GW (true W) from fiedler, circular"] = ([x[0] for x in g], float(np.mean([x[1]["seconds"] for x in g])), rec([x[1] for x in g]))
    if want("GW alternating from fiedler"):
        t0 = time.time()
        us, _, hist = alternate(ts, starts["fiedler"], pooled_estimator(), rounds=ROUNDS, eps_rel=eps_rel)
        out["GW alternating from fiedler"] = (us, (time.time() - t0) / len(ts), dict(rounds=len(hist), history=hist))
    if want("learned soft EM from fiedler"):
        t0 = time.time()
        us, _ = learned_em(ts, starts["fiedler"])
        out["learned soft EM from fiedler"] = (us, (time.time() - t0) / len(ts), {})
    if want("true ordering"):
        out["true ordering"] = ([even_ranks(t["tru"].numpy()) for t in ts], 0.0, {})
    return out


def paired(x, a, b):
    d = np.array(x[a]) - np.array(x[b])
    half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
    return dict(a=a, b=b, mean=float(d.mean()), lo=float(d.mean() - half), hi=float(d.mean() + half), per_seed=d.tolist())


def main():
    t0 = time.time(); per_seed = []
    for seed in range(SEED0, SEED0 + SEEDS):
        ts = draw(seed, KG)
        arms = run_arms(ts, EPS_REL)
        row = {}
        for name, (us, sec, extra) in arms.items():
            rho, rhos, e_w, l2, ari = evaluate(ts, us)
            row[name] = dict(rho=rho, rho_each=rhos, e_W=e_w, L2_W=l2, ARI=ari, seconds=sec, **extra)
        per_seed.append(row)
        print(f"seed {seed}: {KG} graphs  [{time.time() - t0:.0f} s]  " + "  ".join(f"{k} {v['rho']:.3f}" for k, v in row.items()), flush=True)
    names = list(per_seed[0])
    metrics = ("rho", "e_W", "L2_W", "seconds") + (("ARI",) if BLOCKS else ())
    stat = {name: {m: [s[name][m] for s in per_seed] for m in metrics} for name in names}
    print(f"\n{dataset}: true W {family}, {SEEDS} seeds x {KG} graphs of n {n_split}; GW grid K {K_GRID}, eps_rel {EPS_REL}, {ROUNDS} rounds max")
    print(f"  rank correlation = |Spearman| with the true positions{' (best rotation and reflection)' if RING else ' (up to reflection)'}; "
          f"e_W, L2_W: W estimated from the ordering alone; seconds per graph")
    print(f"  {'ordering':38s} {'rank corr':>16s} {'e_W':>16s} {'L2_W':>16s} {'seconds':>9s}" + (f" {'block ARI':>16s}" if BLOCKS else ""))
    for name in names:
        s = stat[name]; f = lambda v: f"{np.mean(v):.3f} ({np.std(v, ddof=1) if len(v) > 1 else 0:.3f})"
        print(f"  {name:38s} {f(s['rho']):>16s} {f(s['e_W']):>16s} {f(s['L2_W']):>16s} {np.mean(s['seconds']):9.3f}" + (f" {f(s['ARI']):>16s}" if BLOCKS else ""))
    for name in names:
        ex = {k: v for k, v in per_seed[0][name].items() if k in ("picks", "rounds", "retries")}
        if ex:
            print(f"  {name}: " + "; ".join(f"seed {SEED0 + i}: " + ", ".join(f"{k} {s[name][k]}" for k in ex) for i, s in enumerate(per_seed)))
    pairs = [("GW (true W) from fiedler", "fiedler rank"), ("GW (true W), best start", "soft EM (true W)"),
             ("GW alternating from fiedler", "learned soft EM from fiedler"), ("GW alternating from fiedler", "fiedler rank")]
    tests = {}
    for metric in ("rho", "e_W") + (("ARI",) if BLOCKS else ()):
        for a, b in pairs:
            v = paired({k: stat[k][metric] for k in names}, a, b)
            tests[f"{metric}: {a} - {b}"] = v
            print(f"  {metric:4s} {a} - {b}: {v['mean']:+.4f}  95% [{v['lo']:+.4f}, {v['hi']:+.4f}]  (seeds {' '.join(f'{x:+.3f}' for x in v['per_seed'])})")
    tag = "" if SEED0 == 0 and SEEDS == 5 and KG == 10 else "_smoke"
    json.dump(dict(per_seed=per_seed, tests=tests, config=dict(dataset=dataset, seeds=list(range(SEED0, SEED0 + SEEDS)), K_graphs=KG,
                   n=n_split, M=M, gw_grid=K_GRID, eps_rel=EPS_REL, rounds=ROUNDS, err_grid=ERR_GRID)),
              open(L / f"confirm_gw_{dataset}{tag}.json", "w"), indent=1)


def tune():
    ts = draw(SEED0, int(os.environ.get("K", 4)))
    arms = ["GW (true W) from fiedler", "GW (true W), best start", "GW alternating from fiedler"]
    res = {}
    for er in (0.3, 1.0, 3.0):
        out = run_arms(ts, er, arms)
        ev = {a: evaluate(ts, out[a][0]) for a in arms}
        res[er] = {a: dict(rho=ev[a][0], e_W=ev[a][2], ARI=ev[a][4], seconds=out[a][1], retries=out[a][2].get("retries")) for a in arms}
        print(f"eps_rel {er}: " + "  ".join(f"{a}: rank corr {v['rho']:.3f}, e_W {v['e_W']:.3f}" + (f", ARI {v['ARI']:.3f}" if BLOCKS else "")
                                             + f" ({v['seconds']:.1f} s)" for a, v in res[er].items()), flush=True)
    json.dump(dict(dataset=dataset, seed=SEED0, graphs=len(ts), results={str(k): v for k, v in res.items()}),
              open(L / f"confirm_gw_tune_{dataset}.json", "w"), indent=1)


def timing():
    rows = []
    for n in (100, 300, 1000, 3000):
        ts = draw(SEED0 + 7, 2, sizes=[n, n])
        for t in ts:
            u0, s_f = timed(lambda: STARTS["fiedler"](t))
            r, s_em = timed(lambda: soft_e_step(t["A"], t["obs"], soft_init(u0), W_true, uniform))
            (u_gw, rec), s_gw = timed(lambda: gw_order(t["A"], WK_true, u0, eps_rel=EPS_REL))
            row = dict(n=n, fiedler=dict(seconds=s_f, rho=float(score(t, u0, W_true)[1])),
                       soft_em_one_start=dict(seconds=s_em, rho=float(score(t, em_order(r), W_true)[1])),
                       gw=dict(seconds=s_gw, rho=float(score(t, u_gw, W_true)[1]), iters=rec["iters"]))
            if n > 1000:
                (u_s, rec_s), s_s = timed(lambda: gw_order(t["A"], WK_true, u0, eps_rel=EPS_REL, nmax=1000, rng=np.random.default_rng(0)))
                row["gw_subsample_1000"] = dict(seconds=s_s, rho=float(score(t, u_s, W_true)[1]), iters=rec_s["iters"])
            rows.append(row)
            print(f"n {n:5d}: " + "  ".join(f"{k} {v['seconds']:.2f} s (rank corr {v['rho']:.3f})" for k, v in row.items() if k != "n"), flush=True)
    json.dump(dict(dataset=dataset, eps_rel=EPS_REL, rows=rows), open(L / f"confirm_gw_timing_{dataset}.json", "w"), indent=1)


def population():
    sizes = [150] * 4 + [300] * 4 + [600] * 4
    per_seed = []
    for seed in range(SEED0, SEED0 + SEEDS):
        ts = draw(seed + 500, len(sizes), sizes=sizes)
        u0s = [STARTS["fiedler"](t) for t in ts]
        arms = {"fiedler rank": (u0s, 0.0)}
        t0 = time.time(); us, _, hist = alternate(ts, u0s, pooled_estimator(), rounds=ROUNDS, eps_rel=EPS_REL)
        arms["GW alternating from fiedler"] = (us, time.time() - t0)
        t0 = time.time(); us, _ = learned_em(ts, u0s); arms["learned soft EM from fiedler"] = (us, time.time() - t0)
        t0 = time.time()
        C, s_bc = barycenter([t["A"] for t in ts], coarsen(estimate_from(ts, u0s), K_GRID))
        us = [gw_order(t["A"], C, u, eps_rel=EPS_REL)[0] for t, u in zip(ts, u0s)]
        arms["GW barycenter, aligned from fiedler"] = (us, time.time() - t0)
        row = {}
        for name, (us, sec) in arms.items():
            rho, rhos, e_w, l2, ari = evaluate(ts, us)
            row[name] = dict(rho=rho, ARI=ari, rho_by_n={str(m): float(np.mean([r for r, s in zip(rhos, sizes) if s == m])) for m in (150, 300, 600)},
                             e_W=e_w, L2_W=l2, seconds_total=sec)
        row["barycenter seconds"] = s_bc
        per_seed.append(row)
        print(f"seed {seed}: " + "  ".join(f"{k} rank corr {v['rho']:.3f} (n 150/300/600 {'/'.join(f'{x:.2f}' for x in v['rho_by_n'].values())}) e_W {v['e_W']:.3f}"
                                        f" {v['seconds_total']:.0f} s" for k, v in row.items() if isinstance(v, dict)), flush=True)
    json.dump(dict(dataset=dataset, sizes=sizes, eps_rel=EPS_REL, per_seed=per_seed), open(L / f"confirm_gw_population_{dataset}.json", "w"), indent=1)


dict(main=main, tune=tune, timing=timing, population=population)[MODE]()
