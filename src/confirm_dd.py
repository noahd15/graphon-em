"""H1 on real data: the TU "DD" protein graphs (dd_data.py), whose node IDs follow the amino-acid chain, so the truth is
t_i = (i + 0.5) / n by ID rank. Facebook (confirm_facebook.py) stays as the degree-informative control. New script, no
synthetic result or writeup text changes.
  shuffle  every graph relabelled by its own random permutation (dd_data.shuffle, seeded by (seed, bucket, graph)) before
           any method sees it; the truth is read from g.graph["t"] only for fitting the oracle W and for scoring
           (test_dd_shuffle.py checks that the labels then carry no position)
  buckets  dd_data.BUCKETS (node counts 100-149, 150-224, 225-337, 338-506); one W per bucket; per seed the bucket's
           graphs are split at random, TRAIN_FRAC train / the rest test
  M        per bucket, about half the median node count (two nodes per cell per graph): 64, 96, 144, 192; MS scales all
           four (MS=0.5, MS=2 for the sensitivity runs)
  W        two, both fit on the train graphs only, then frozen up to a scalar per test graph (times the test graph's
           observed density over the train density; the bucket's sizes differ up to 1.5x):
             learned W  confirm_facebook.py's fit: the start kept by objective (1) summed over the train graphs at round 0,
                        then ROUNDS x (soft E step, M step); no truth used. The full-EM arm.
             oracle W   one M step at the true positions (bilinear R, em_positions.py's PSEUDO prior toward the constant):
                        the real-data stand-in for the synthetic runs' true W, and the reference P of the e score
  arms     under each W: degree, Fiedler, angular rank; soft EM and hard EM from each, kept per graph by objective (1) on
           the observed pairs; chance levels uniform r (r_i = 1/M) and a random permutation of the true positions
           (= random even positions); under the oracle W also the true positions (the ceiling)
  scores   test graphs, HOLD of each graph's pairs hidden from the E step (the Facebook protocol):
             e      ||P_hat - P_oracle||_F / ||P_oracle||_F over i != j, pooled over the seed's test graphs; P_hat = R W R^T,
                    P_oracle = R_t W_oracle R_t^T at the true positions (bilinear R_t)
             |rho|  |Spearman| of the recovered position (posterior mean of r_i over the cell centres; the position itself for
                    point arms) against t_i, mean over test graphs (the flip t -> 1 - t is a valid relabelling)
             AUC    hidden edges against hidden non-edges by P_hat on the hidden pairs, mean over test graphs; the degree
                    product of the observed graph alongside (no W)
  tests    paired over matched seeds, t interval with SEEDS - 1 dof. H1 (DD), per bucket and W: soft EM minus its best
           competitor (degree, Fiedler, angular rank, hard EM; best = best mean over seeds), on e (holds if below zero),
           |rho| and AUC (hold if above zero); soft EM minus each chance level alongside
  ./run.sh confirm_dd.py                       -> results/confirm_dd.json          (MS=0.5 / MS=2 -> confirm_dd_M0.5.json, _M2.json)
  SEEDS=1 BUCKETS=0 MAX_GRAPHS=20 ROUNDS=1 ./run.sh confirm_dd.py        smoke test -> confirm_dd_smoke.json
"""
import json, os, sys, time
from pathlib import Path
import numpy as np
import torch
from scipy import stats

SRC = Path(__file__).resolve().parent            # src/: the scripts
ROOT = SRC.parent                                  # the repo: results/, writeup/, data/
sys.path.insert(0, str(SRC))
from dd_data import BUCKETS, bucket_of, load_dd, shuffle

SEEDS, SEED0 = int(os.environ.get("SEEDS", 3)), int(os.environ.get("SEED0", 0))
ROUNDS = int(os.environ.get("ROUNDS", 8))
TRAIN_FRAC = float(os.environ.get("TRAIN_FRAC", 0.5))
MS = float(os.environ.get("MS", 1.0))
BUCKET_IDS = [int(b) for b in os.environ.get("BUCKETS", ",".join(map(str, range(len(BUCKETS))))).split(",")]
MAX_GRAPHS = int(os.environ.get("MAX_GRAPHS", 0))      # smoke tests: at most this many graphs per bucket
M_DEFAULT = [64, 96, 144, 192]

lib = (SRC / "confirm.py").read_text().split("\nt0 = time.time()")[0]
sys.argv = [str(SRC / "confirm.py"), "gph_sbm5_n300"]      # the library only; nothing synthetic is used
cs = {"__name__": "confirm_lib", "__file__": str(SRC / "confirm.py")}
exec(compile(lib, str(SRC / "confirm.py"), "exec"), cs)
sys.argv = [str(SRC / "confirm_dd.py")]
ns, E = cs["ns"], cs["ns"]["ns"]                          # em_explore.py's and em_positions.py's namespaces
prepare, objective, onehot, STARTS, START_NAMES = (cs[k] for k in "prepare objective onehot STARTS START_NAMES".split())
soft_init, soft_e_step, hard_e_step, m_step = (E[k] for k in "soft_init soft_e_step hard_e_step m_step".split())
P_MAX, HOLD, PSEUDO = E["P_MAX"], E["HOLD"], E["PSEUDO"]
L = ROOT / "results"
COMPETITORS = ["degree rank", "fiedler rank", "angular rank", "hard EM"]
CHANCE = ["uniform r", "random permutation"]
METRICS = dict(e=-1, rho=+1, auc=+1)          # sign: +1 if higher is better


def set_grid(m):
    """The library reads M and the cell centres from three namespaces (em_positions.py's for the E and M steps,
    em_explore.py's, confirm.py's for onehot and objective (1)); set all three. Returns the uniform log prior."""
    for d in (E, ns, cs):
        d["M"], d["cand"] = m, torch.linspace(0, 1, m)
    return torch.full((m,), -float(np.log(m)))


def as_test(g, seed_mask, hold):
    A, obs, extra = prepare(g, torch.Generator().manual_seed(seed_mask), hold)
    return dict(A=A, obs=obs, **extra)


def fit_W(ts, M, uniform):
    """confirm_facebook.py's fit_W on prepared train graphs (all pairs observed): learned W, start name, train density."""
    density = sum(float(t["A"].sum()) for t in ts) / sum(float(t["obs"].sum()) for t in ts)
    W0, ll0 = {}, {}
    for s in START_NAMES:
        rs = [soft_init(STARTS[s](t)) for t in ts]
        W0[s] = m_step([(t["A"], t["obs"], None) for t in ts], rs, torch.full((M, M), density), False)[0]
        ll0[s] = sum(objective(t["A"], t["obs"], r, W0[s]) for t, r in zip(ts, rs))
    start = max(ll0, key=ll0.get)
    W, rs = W0[start], [soft_init(STARTS[start](t)) for t in ts]
    for _ in range(ROUNDS):
        rs = [soft_e_step(t["A"], t["obs"], r, W, uniform) for t, r in zip(ts, rs)]
        W, _ = m_step([(t["A"], t["obs"], None) for t in ts], rs, W, False)
    return W, start, density


def fit_oracle(ts, M, density):
    """One M step at the true positions (bilinear R): the W the truth implies, smoothed by the PSEUDO prior."""
    return m_step([(t["A"], t["obs"], None) for t in ts], [onehot(t["tru"]) for t in ts], torch.full((M, M), density), False)[0]


def auc(score, label):
    """Mann-Whitney AUC, ties counted half (confirm_facebook.py's)."""
    r = stats.rankdata(score); pos = label.sum(); neg = len(label) - pos
    return float((r[label].sum() - pos * (pos + 1) / 2) / (pos * neg))


def arms_under(t, W, uniform, cand, oracle, perm):
    """{arm: (R, recovered positions or None)} under one frozen W."""
    A, obs, n = t["A"], t["obs"], t["n"]
    arms = {}
    for s in START_NAMES:
        u0 = STARTS[s](t)
        arms[f"{s} rank"] = (onehot(u0), u0)
        r = soft_e_step(A, obs, soft_init(u0), W, uniform)
        arms[f"soft EM from {s}"] = (r, r @ cand)
        u = hard_e_step(A, obs, u0.clone(), W, uniform)
        arms[f"hard EM from {s}"] = (onehot(u), u)
    for kind in ("soft", "hard"):
        obj = {s: objective(A, obs, arms[f"{kind} EM from {s}"][0], W) for s in START_NAMES}
        arms[f"{kind} EM"] = arms[f"{kind} EM from {max(obj, key=obj.get)}"]
    arms["uniform r"] = (torch.full((n, len(cand)), 1.0 / len(cand)), None)
    arms["random permutation"] = (onehot(t["tru"][perm]), t["tru"][perm])
    if oracle:
        arms["true positions"] = (onehot(t["tru"]), t["tru"])
    r = soft_e_step(A, obs, soft_init(t["tru"]), W, uniform)       # diagnostic (em_explore.py's truth start), in no test
    arms["soft EM from truth (diagnostic)"] = (r, r @ cand)
    objs = {k: objective(A, obs, arms[k][0], W) for k in ("soft EM", "soft EM from truth (diagnostic)")}
    return arms, objs


def split(b, graphs, seed):
    """The only way graphs reach the methods: seed's random train/test split of the bucket, every graph shuffled by its own
    permutation and prepared (train: all pairs observed; test: the HOLD mask of its seed). test_dd_shuffle.py calls this."""
    idx = np.random.default_rng((seed, b)).permutation(len(graphs))
    n_train = int(round(TRAIN_FRAC * len(graphs)))
    sh = lambda k: shuffle(graphs[k], np.random.default_rng((seed, b, int(k))))
    train = [as_test(sh(k), 0, False) for k in idx[:n_train]]
    tests = [(int(k), as_test(sh(k), seed * 100003 + int(k), True)) for k in idx[n_train:]]
    return idx, n_train, train, tests


def run_bucket(b, graphs, seed):
    M = int(round(M_DEFAULT[b] * MS))
    uniform, cand = set_grid(M), torch.linspace(0, 1, M)
    idx, n_train, train, tests = split(b, graphs, seed)
    t0 = time.time()
    W_learned, start, rho_train = fit_W(train, M, uniform)
    W_oracle = fit_oracle(train, M, rho_train)
    fit_s = time.time() - t0
    acc, per_graph = {}, []
    for k, t in tests:
        rho = float(t["A"].sum() / t["obs"].sum())
        scale = rho / rho_train
        Ws = dict(learned=(W_learned * scale).clamp(max=P_MAX), oracle=(W_oracle * scale).clamp(max=P_MAX))
        R_t = onehot(t["tru"])
        P_or = R_t @ Ws["oracle"] @ R_t.T
        off = ~torch.eye(t["n"], dtype=torch.bool)
        ref = float((P_or[off].double() ** 2).sum())
        lo, hi = t["hidden"].nonzero(as_tuple=True)
        label = t["A_full"][lo, hi].numpy() > 0
        perm = torch.as_tensor(np.random.default_rng((seed, b, k, 1)).permutation(t["n"]))
        torch.manual_seed(seed * 100003 + b * 10007 + k)
        row = dict(graph=k, n=t["n"], hidden_edges=int(label.sum()), hidden_pairs=len(label))
        for wk, W in Ws.items():
            arms, objs = arms_under(t, W, uniform, cand, wk == "oracle", perm)
            row[f"{wk} W: objective"] = objs
            for name, (R, u) in arms.items():
                P_hat = R @ W @ R.T
                err = float(((P_hat - P_or)[off].double() ** 2).sum())
                rho_s = float(abs(stats.spearmanr(u.numpy(), t["tru"].numpy())[0])) if u is not None else float("nan")
                a = auc(P_hat[lo, hi].numpy(), label)
                key = f"{wk} W: {name}"
                s = acc.setdefault(key, dict(err=0.0, ref=0.0, rho=[], auc=[]))
                s["err"] += err; s["ref"] += ref; s["rho"].append(rho_s); s["auc"].append(a)
                row[key] = dict(e=float(np.sqrt(err / ref)), rho=rho_s, auc=a)
        d = t["A"].sum(1)
        acc.setdefault("degree product (no W)", dict(err=float("nan"), ref=1.0, rho=[], auc=[]))["auc"].append(auc((d[lo] * d[hi]).numpy(), label))
        per_graph.append(row)
    nanmean = lambda x: float(np.mean(x)) if x and not np.isnan(x).all() else float("nan")
    scores = {key: dict(e=float(np.sqrt(s["err"] / s["ref"])), rho=nanmean(s["rho"]), auc=float(np.mean(s["auc"]))) for key, s in acc.items()}
    for wk in ("learned", "oracle"):
        o = np.array([[r[f"{wk} W: objective"][k] for k in ("soft EM", "soft EM from truth (diagnostic)")] for r in per_graph])
        scores[f"{wk} W: objective"] = dict(soft_em=float(o[:, 0].mean()), from_truth=float(o[:, 1].mean()),
                                            truth_start_higher=float(np.mean(o[:, 1] > o[:, 0])))
    meta = dict(M=M, train=len(train), test=len(tests), start=start, train_density=rho_train, fit_seconds=fit_s,
                seconds=time.time() - t0, train_graphs=[int(k) for k in idx[:n_train]])
    return scores, meta, per_graph


def paired(per_seed, a, b, metric):
    x = np.array([s[a][metric] for s in per_seed]); y = np.array([s[b][metric] for s in per_seed]); d = x - y
    half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
    return dict(a=a, b=b, metric=metric, mean=float(d.mean()), lo=float(d.mean() - half), hi=float(d.mean() + half), per_seed=d.tolist())


if __name__ == "__main__":
    t0 = time.time()
    dd = load_dd()
    by_bucket = {b: [g for g in dd if bucket_of(g.number_of_nodes()) == b] for b in BUCKET_IDS}
    if MAX_GRAPHS:
        by_bucket = {b: gs[:MAX_GRAPHS] for b, gs in by_bucket.items()}
    out = dict(buckets={}, config=dict(seeds=list(range(SEED0, SEED0 + SEEDS)), rounds=ROUNDS, train_frac=TRAIN_FRAC, ms=MS,
                                       m=[int(round(m * MS)) for m in M_DEFAULT], hold=HOLD, pseudo=PSEUDO, buckets=BUCKETS))
    for b in BUCKET_IDS:
        lo_n, hi_n = BUCKETS[b]
        name = f"{lo_n}-{hi_n - 1}"
        per_seed, metas, graphs_out = [], [], []
        for seed in range(SEED0, SEED0 + SEEDS):
            scores, meta, pg = run_bucket(b, by_bucket[b], seed)
            per_seed.append(scores); metas.append(meta); graphs_out.append(pg)
            print(f"bucket {name} ({len(by_bucket[b])} graphs), seed {seed}: M {meta['M']}, {meta['train']} train / {meta['test']} test, "
                  f"learned-W start {meta['start']}, fit {meta['fit_seconds']:.0f} s, bucket {meta['seconds']:.0f} s  [{time.time() - t0:.0f} s]", flush=True)
        names = [k for k in per_seed[0] if not k.endswith("objective")]
        mean = {k: {m: float(np.mean([s[k][m] for s in per_seed])) for m in METRICS} for k in names}
        for wk in ("learned", "oracle"):
            o = {m: float(np.mean([s[f"{wk} W: objective"][m] for s in per_seed])) for m in ("soft_em", "from_truth", "truth_start_higher")}
            mean[f"{wk} W: objective"] = o
        tests = {}
        for wk in ("learned", "oracle"):
            for m, sign in METRICS.items():
                comp = {c: mean[f"{wk} W: {c}"][m] for c in COMPETITORS}
                best = max(comp, key=lambda c: sign * comp[c])
                h = paired(per_seed, f"{wk} W: soft EM", f"{wk} W: {best}", m)
                h["holds"] = bool(h["hi"] < 0) if sign < 0 else bool(h["lo"] > 0)
                tests[f"H1 {wk} W {m}"] = h
                for c in COMPETITORS + CHANCE:
                    tests[f"soft EM - {c}, {wk} W, {m}"] = paired(per_seed, f"{wk} W: soft EM", f"{wk} W: {c}", m)
        tests["soft EM (learned W) - degree product, auc"] = paired(per_seed, "learned W: soft EM", "degree product (no W)", "auc")
        print(f"bucket {name}: {SEEDS} seeds; e vs P_oracle (pooled over the seed's test graphs), |Spearman| and hidden-pair AUC (means over test graphs)")
        for k in names:
            sd = {m: np.std([s[k][m] for s in per_seed], ddof=1) if SEEDS > 1 else float("nan") for m in METRICS}
            print(f"  {k:40s} e {mean[k]['e']:.3f} ({sd['e']:.3f})   |rho| {mean[k]['rho']:.3f} ({sd['rho']:.3f})   AUC {mean[k]['auc']:.3f} ({sd['auc']:.3f})", flush=True)
        for wk in ("learned", "oracle"):
            o = mean[f"{wk} W: objective"]
            print(f"  {wk} W objective (1) per observed pair: soft EM {o['soft_em']:.4f}, soft EM from truth {o['from_truth']:.4f}; "
                  f"truth start higher on {o['truth_start_higher']:.0%} of test graphs", flush=True)
        for k, v in tests.items():
            if k.startswith("H1"):
                print(f"  {k:22s} {v['a']} - {v['b']} = {v['mean']:+.4f}  95% [{v['lo']:+.4f}, {v['hi']:+.4f}]  holds {v['holds']}", flush=True)
        out["buckets"][name] = dict(graphs=len(by_bucket[b]), per_seed=per_seed, mean=mean, tests=tests, meta=metas, per_graph=graphs_out)
    tag = "_smoke" if (MAX_GRAPHS or SEEDS < 3 or ROUNDS != 8 or SEED0 != 0 or BUCKET_IDS != list(range(len(BUCKETS)))) else ""
    tag += "" if MS == 1.0 else f"_M{MS:g}"
    json.dump(out, open(L / f"confirm_dd{tag}.json", "w"), indent=1)
    print(f"-> results/confirm_dd{tag}.json  [{time.time() - t0:.0f} s]")
