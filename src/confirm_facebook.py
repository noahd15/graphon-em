"""Leave-one-ego-net-out AUC on the SNAP Facebook ego nets (proposal: fit W on 9 nets, infer positions on the held-out net
from 90% of its pairs with W frozen, score AUC on the other 10%, rotate). Protocol fixed in the README before the run
(2026-10-28).
  nets     the 10 ego nets of SNAP ego-Facebook (graphdiff third_party/SaGess/data/ego-facebook/raw/facebook): the nodes
           in <ego>.edges, ego dropped (adjacent to every node by construction of the sample), 52 to 1,034 nodes; net 0
           is the anchor's 333-actor net
  train    the other 9 nets, all pairs: confirm_learned.py's likelihood arm (start kept by objective (1) summed over the
           nets at round 0, ROUNDS x (soft E step, M step)); one W per held-out net, the same for every seed
  test     the held-out net, the HOLD mask from seed s hidden; W frozen up to a scalar, rescaled so its mean equals the
           net's observed density (one shape, a density per net; the nets' densities differ 4x); arms as confirm.py:
           degree, Fiedler, angular rank; soft EM and hard EM from each, kept per net by objective (1); the cut-norm E step
           from soft EM. P_hat = R W R^T on the hidden pairs, AUC of hidden edges against hidden non-edges. References: the
           degree product d_i d_j of the observed graph (no W), soft EM under the unscaled W
  tests    per net, AUC averaged over the seeds; paired over the 10 nets, t interval with 9 dof (each net weighs one)
           H1 (Facebook)  soft EM - best of degree, Fiedler, angular rank, hard EM (best = highest mean AUC); holds if above 0
           H2 (Facebook)  cut-norm E step - soft EM; refuted if above 0
  ./run.sh confirm_facebook.py          (SEED0=100 SEEDS=1 NETS=3980 ROUNDS=1 for a smoke test)
"""
import json, os, sys, time
from pathlib import Path
import networkx as nx
import numpy as np
import torch
from scipy import stats

SRC = Path(__file__).resolve().parent            # src/: the scripts
ROOT = SRC.parent                                  # the repo: results/, writeup/, data/
SEEDS, SEED0 = int(os.environ.get("SEEDS", 3)), int(os.environ.get("SEED0", 0))
ROUNDS = int(os.environ.get("ROUNDS", 8))
RAW = Path(os.environ.get("EGO_FACEBOOK", ROOT.parent / "graphdiff/third_party/SaGess/data/ego-facebook/raw/facebook"))
lib = (SRC / "confirm.py").read_text().split("\nt0 = time.time()")[0]
sys.argv = [str(SRC / "confirm.py"), "gph_sbm5_n300"]      # the library only; nothing synthetic is used
cs = {"__name__": "confirm_lib", "__file__": str(SRC / "confirm.py")}
exec(compile(lib, str(SRC / "confirm.py"), "exec"), cs)
sys.argv = [str(SRC / "confirm_facebook.py")]
M, uniform, prepare, objective, onehot, STARTS, START_NAMES = (cs[k] for k in "M uniform prepare objective onehot STARTS START_NAMES".split())
soft_init, soft_e_step, hard_e_step, cand = (cs[k] for k in "soft_init soft_e_step hard_e_step cand".split())
E = cs["ns"]["ns"]                      # em_positions.py's namespace
m_step, cut_e_step = E["m_step"], E["cut_e_step"]
L = ROOT / "results"


def ego_net(ego):
    g = nx.Graph(); g.add_edges_from(tuple(map(int, line.split())) for line in open(RAW / f"{ego}.edges"))
    g.remove_edges_from(nx.selfloop_edges(g))
    return nx.convert_node_labels_to_integers(g, ordering="sorted")


EGOS = sorted(int(p.stem) for p in RAW.glob("*.edges"))
NETS = [int(x) for x in os.environ["NETS"].split(",")] if "NETS" in os.environ else EGOS
nets = {ego: ego_net(ego) for ego in EGOS}


def fit_W(train):
    graphs = [prepare(g, torch.Generator().manual_seed(0), False) for g in train]
    ts = [dict(A=A, obs=obs, **extra) for A, obs, extra in graphs]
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
    return W, start


def auc(score, label):
    """Mann-Whitney AUC, ties counted half."""
    r = stats.rankdata(score); pos = label.sum(); neg = len(label) - pos
    return float((r[label].sum() - pos * (pos + 1) / 2) / (pos * neg))


def run_net(t, W_fit):
    A, obs, n = t["A"], t["obs"], t["n"]
    rho = float(A.sum() / obs.sum())
    off = ~torch.eye(M, dtype=torch.bool)
    W = (W_fit * rho / float(W_fit[off].mean())).clamp(max=1.0)
    E["density"] = rho                  # the cut-norm E step's scale (observed pairs x density)
    arms = {}
    for s in START_NAMES:
        u0 = STARTS[s](t)
        arms[f"{s} rank"] = onehot(u0)
        arms[f"soft EM from {s}"] = soft_e_step(A, obs, soft_init(u0), W, uniform)
        arms[f"hard EM from {s}"] = onehot(hard_e_step(A, obs, u0.clone(), W, uniform))
    for kind in ("soft", "hard"):
        obj = {s: objective(A, obs, arms[f"{kind} EM from {s}"], W) for s in START_NAMES}
        arms[f"{kind} EM"] = arms[f"{kind} EM from {max(obj, key=obj.get)}"]
    arms["cut-norm E step"] = cut_e_step(A, obs, arms["soft EM"], W)[0]
    rs_un = {s: soft_e_step(A, obs, soft_init(STARTS[s](t)), W_fit, uniform) for s in START_NAMES}
    r_un = max(rs_un.values(), key=lambda r: objective(A, obs, r, W_fit))
    lo, hi = t["hidden"].nonzero(as_tuple=True)
    label = t["A_full"][lo, hi].numpy() > 0
    out = {name: auc(((R @ W @ R.T)[lo, hi]).numpy(), label) for name, R in arms.items()}
    out["soft EM, W unscaled"] = auc(((r_un @ W_fit @ r_un.T)[lo, hi]).numpy(), label)
    d = A.sum(1)
    out["degree product (no W)"] = auc((d[lo] * d[hi]).numpy(), label)
    return out, dict(hidden_edges=int(label.sum()), hidden_pairs=len(label), density=rho)


t0 = time.time()
per_net, info = {}, {}
for ego in NETS:
    W_fit, start = fit_W([nets[o] for o in EGOS if o != ego])
    print(f"net {ego} ({nets[ego].number_of_nodes()} nodes): W fit on the other {len(EGOS) - 1} nets, start {start}  [{time.time() - t0:.0f} s]", flush=True)
    rows = []
    for seed in range(SEED0, SEED0 + SEEDS):
        A, obs, extra = prepare(nets[ego], torch.Generator().manual_seed(seed), True)
        torch.manual_seed(seed * 1000 + EGOS.index(ego))
        res, meta = run_net(dict(A=A, obs=obs, **extra), W_fit)
        rows.append(res)
        print(f"  seed {seed}: {meta['hidden_edges']} hidden edges of {meta['hidden_pairs']} pairs; soft EM {res['soft EM']:.3f}, "
              f"cut-norm {res['cut-norm E step']:.3f}, degree product {res['degree product (no W)']:.3f}  [{time.time() - t0:.0f} s]", flush=True)
    per_net[ego] = {name: float(np.mean([r[name] for r in rows])) for name in rows[0]}
    info[ego] = dict(nodes=nets[ego].number_of_nodes(), edges=nets[ego].number_of_edges(), train_start=start, per_seed=rows)

names = list(next(iter(per_net.values())))
a = {name: np.array([per_net[ego][name] for ego in NETS]) for name in names}
print(f"ego-Facebook, leave one net out: {len(NETS)} nets x {SEEDS} masks; AUC on the hidden pairs (mean over nets)")
for name in names:
    print(f"  {name:24s} AUC {a[name].mean():.3f}  (nets {' '.join(f'{x:.3f}' for x in a[name])})", flush=True)


def paired(x, y):
    d = a[x] - a[y]
    half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
    return dict(a=x, b=y, mean=float(d.mean()), lo=float(d.mean() - half), hi=float(d.mean() + half), per_net=d.tolist())


competitors = ["degree rank", "fiedler rank", "angular rank", "hard EM"]
tests = dict(H1=paired("soft EM", max(competitors, key=lambda k: a[k].mean())), H2=paired("cut-norm E step", "soft EM"),
             vs_degree_product=paired("soft EM", "degree product (no W)"), scaled_vs_unscaled=paired("soft EM", "soft EM, W unscaled"))
tests["H1"]["holds"] = tests["H1"]["lo"] > 0
tests["H2"]["refuted"] = tests["H2"]["lo"] > 0
for k, v in tests.items():
    verdict = {kk: vv for kk, vv in v.items() if kk in ("holds", "refuted")}
    print(f"  {k:18s} AUC[{v['a']}] - AUC[{v['b']}] = {v['mean']:+.4f}  95% [{v['lo']:+.4f}, {v['hi']:+.4f}]  {verdict or ''}", flush=True)
json.dump(dict(per_net={str(k): v for k, v in per_net.items()}, nets={str(k): v for k, v in info.items()}, tests=tests,
               config=dict(nets=NETS, seeds=list(range(SEED0, SEED0 + SEEDS)), M=M, rounds=ROUNDS, hold=E["HOLD"], pseudo=E["PSEUDO"],
                           cut_steps=E["CUT_STEPS"])),
          open(L / f"confirm_facebook{'' if SEED0 == 0 and SEEDS == 3 and NETS == EGOS and ROUNDS == 8 else '_smoke'}.json", "w"), indent=1)
