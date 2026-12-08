"""Step 3 of the football test, run BEFORE any H1 comparison: is the conference assignment a stable point of soft EM under
the W the conferences themselves imply? (On DD the truth start drifted away on 98-100% of graphs.)
  seasons  train TRAIN (default 2014-2016), test TEST (default 2017-2019); every graph shuffled (football_data.shuffle)
  layout   football_data.layout(train seasons): each label (10 conferences, the independents) one fixed interval of [0, 1]
           sized by its mean share over the train seasons; a grid cell belongs to the interval holding its centre
  truth R  block-uniform: team i's r_i spread evenly over its conference's cells (within-conference order is arbitrary)
  oracle W one M step on the train seasons at the block-uniform truth R (em_positions.py's m_step, PSEUDO prior toward the
           train density): block-constant; scaled per test season by its density over the train density, as in confirm_dd.py
  starts   on each test season (all pairs observed), under the oracle W:
             block truth     the block-uniform truth R
             point truth     soft_init(t) (em_positions.py's truth start, Gaussian SIGMA0 around evenly spaced positions)
             protocol pick   soft EM from the degree / Fiedler / angular starts, kept by objective (1) (what H1 would run)
           each run in blocks of ITERS mean-field passes until max |delta r| < TOL (or MAX_PASSES); the value after the
           protocol's ITERS passes kept alongside
  measures objective (1) per observed pair at start and end; for the conference teams (independents excluded): mean mass on
           the own conference's cells, block-argmax accuracy (the label whose cells hold most mass), and ARI to the
           conferences of (a) the block argmax, (b) exact 1-D k-means (k = 10) on the posterior mean r_i . cand, (c) k-means on
           the rows r_i (sklearn, 20 restarts)
  ./run.sh football_valid.py          (MS="32,64,128" by default)   -> results/football_valid.json, stdout
"""
import json, os, sys, time
from pathlib import Path
import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

SRC = Path(__file__).resolve().parent            # src/: the scripts
ROOT = SRC.parent                                  # the repo: results/, writeup/, data/
sys.path.insert(0, str(SRC))
from football_data import INDEP, _range, cell_blocks, layout, season_graph, set_truth, shuffle

TRAIN = _range(os.environ.get("TRAIN", "2014-2016"))
TEST = _range(os.environ.get("TEST", "2017-2019"))
MS = [int(m) for m in os.environ.get("MS", "32,64,128").split(",")]
TOL, MAX_PASSES = float(os.environ.get("TOL", 1e-6)), int(os.environ.get("MAX_PASSES", 20000))

lib = (SRC / "confirm.py").read_text().split("\nt0 = time.time()")[0]
sys.argv = [str(SRC / "confirm.py"), "gph_sbm5_n300"]      # the library only; nothing synthetic is used
cs = {"__name__": "confirm_lib", "__file__": str(SRC / "confirm.py")}
exec(compile(lib, str(SRC / "confirm.py"), "exec"), cs)
sys.argv = [str(SRC / "football_valid.py")]
ns, E = cs["ns"], cs["ns"]["ns"]
prepare, objective, STARTS, START_NAMES = (cs[k] for k in "prepare objective STARTS START_NAMES".split())
soft_init, soft_e_step, m_step = (E[k] for k in "soft_init soft_e_step m_step".split())
P_MAX, ITERS = E["P_MAX"], E["ITERS"]


def set_grid(m):
    for d in (E, ns, cs):
        d["M"], d["cand"] = m, torch.linspace(0, 1, m)
    return torch.full((m,), -float(np.log(m)))


def kmeans_1d(x, k):
    """Exact 1-D k-means (dynamic programme over the sorted values): labels in the input order."""
    order = np.argsort(x); xs = np.asarray(x, dtype=np.float64)[order]; n = len(xs)
    s1 = np.concatenate([[0], np.cumsum(xs)]); s2 = np.concatenate([[0], np.cumsum(xs ** 2)])
    cost = lambda j, i: s2[i] - s2[j] - (s1[i] - s1[j]) ** 2 / (i - j)          # SSE of xs[j:i]
    D = np.full((k + 1, n + 1), np.inf); D[0, 0] = 0; B = np.zeros((k + 1, n + 1), dtype=np.int64)
    for c in range(1, k + 1):
        for i in range(c, n + 1):
            js = np.arange(c - 1, i)
            v = D[c - 1, js] + np.array([cost(j, i) for j in js])
            B[c, i] = js[np.argmin(v)]; D[c, i] = v.min()
    lab = np.empty(n, dtype=np.int64); i = n
    for c in range(k, 0, -1):
        j = B[c, i]; lab[j:i] = c - 1; i = j
    out = np.empty(n, dtype=np.int64); out[order] = lab
    return out


def converge(A, obs, r, W, uniform):
    r40 = None; passes = 0
    while passes < MAX_PASSES:
        r_new = soft_e_step(A, obs, r, W, uniform); passes += ITERS
        if r40 is None:
            r40 = r_new
        delta = float((r_new - r).abs().max()); r = r_new
        if delta < TOL:
            break
    return r, r40, passes, delta


def measures(r, t, cb, conf_ok, block, K, cand):
    rb = torch.zeros(r.shape[0], K).index_add_(1, torch.as_tensor(cb), r)       # mass per label
    own = rb[torch.arange(r.shape[0]), torch.as_tensor(block)].numpy()
    arg = rb.argmax(1).numpy()
    y = block[conf_ok]; k = len(np.unique(y))
    mean = (r @ cand).numpy()
    km = KMeans(k, n_init=20, random_state=0).fit_predict(r.numpy()[conf_ok])
    return dict(own_mass=float(own[conf_ok].mean()), own_mass_min=float(own[conf_ok].min()),
                indep_own_mass=float(own[~conf_ok].mean()) if (~conf_ok).any() else float("nan"),
                argmax_acc=float((arg == block)[conf_ok].mean()), ari_argmax=float(adjusted_rand_score(y, arg[conf_ok])),
                ari_kmeans_1d=float(adjusted_rand_score(y, kmeans_1d(mean[conf_ok], k))),
                ari_kmeans_rows=float(adjusted_rand_score(y, km)))


if __name__ == "__main__":
    t0 = time.time()
    graphs = {y: season_graph(y) for y in TRAIN + TEST}
    lay = layout([graphs[y] for y in TRAIN])
    names = list(lay); K = len(names)
    print("layout (train seasons " + ", ".join(map(str, TRAIN)) + "): " + ", ".join(f"{c} [{a:.3f}, {b:.3f})" for c, (a, b) in lay.items()))
    prep = {}
    for y, g in graphs.items():
        h = shuffle(set_truth(g, lay), np.random.default_rng((0, y)))
        A, obs, extra = prepare(h, torch.Generator().manual_seed(0), False)
        prep[y] = dict(A=A, obs=obs, **extra, block=h.graph["block"], conf_ok=~np.asarray(h.graph["indep"]))
    out = dict(train=TRAIN, test=TEST, layout=lay, by_M={})
    for M in MS:
        uniform = set_grid(M); cand = torch.linspace(0, 1, M)
        cb = cell_blocks(lay, cand.numpy())
        cells = np.bincount(cb, minlength=K)
        assert (cells > 0).all(), f"M {M}: a label has no cell: {dict(zip(names, cells))}"
        Rb = lambda t: torch.as_tensor((t["block"][:, None] == cb[None, :]) / cells[t["block"]][:, None], dtype=torch.float32)
        tr = [prep[y] for y in TRAIN]
        dens = sum(float(t["A"].sum()) for t in tr) / sum(float(t["obs"].sum()) for t in tr)
        W = m_step([(t["A"], t["obs"], None) for t in tr], [Rb(t) for t in tr], torch.full((M, M), dens), False)[0]
        Wb = np.array([[W[np.ix_(cb == a, cb == b)].numpy() for b in range(K)] for a in range(K)], dtype=object)
        spread = max(float(Wb[a, b].max() - Wb[a, b].min()) for a in range(K) for b in range(K))
        diag = {names[a]: float(Wb[a, a].mean()) for a in range(K)}
        off = float(np.mean([Wb[a, b].mean() for a in range(K) for b in range(K) if a != b]))
        print(f"\nM {M}: cells per label {dict(zip(names, cells.tolist()))}; oracle W within-label spread {spread:.1e}; "
              f"within-conference W {min(diag.values()):.3f}-{max(diag.values()):.3f} (independents {diag[INDEP]:.3f}), mean between {off:.4f}")
        res = dict(cells=dict(zip(names, cells.tolist())), W_spread=spread, W_within=diag, W_between_mean=off, seasons={})
        for y in TEST:
            t = prep[y]; A, obs = t["A"], t["obs"]
            Wt = (W * (float(A.sum() / obs.sum()) / dens)).clamp(max=P_MAX)
            meas = lambda r: measures(r, t, cb, t["conf_ok"], t["block"], K, cand)
            starts = {"block truth": Rb(t), "point truth": soft_init(t["tru"])}
            row = {}
            for name, r0 in starts.items():
                r, r40, passes, delta = converge(A, obs, r0, Wt, uniform)
                row[name] = dict(start=dict(objective=objective(A, obs, r0, Wt), **meas(r0)),
                                 after_ITERS=dict(objective=objective(A, obs, r40, Wt), **meas(r40)),
                                 end=dict(objective=objective(A, obs, r, Wt), **meas(r)), passes=passes, last_delta=delta)
            picks = {}
            for s in START_NAMES:
                r40 = soft_e_step(A, obs, soft_init(STARTS[s](t)), Wt, uniform)
                picks[s] = (objective(A, obs, r40, Wt), r40)
            s = max(picks, key=lambda k: picks[k][0])
            r, _, passes, delta = converge(A, obs, picks[s][1], Wt, uniform)
            row["protocol pick"] = dict(start_name=s, after_ITERS=dict(objective=picks[s][0], **meas(picks[s][1])),
                                        end=dict(objective=objective(A, obs, r, Wt), **meas(r)), passes=passes + ITERS, last_delta=delta,
                                        objectives_after_ITERS={k: v[0] for k, v in picks.items()})
            res["seasons"][y] = row
            print(f"  {y}:")
            for name, v in row.items():
                parts = [f"{k} obj {v[k]['objective']:.4f} own {v[k]['own_mass']:.3f} (min {v[k]['own_mass_min']:.3f}; independents {v[k]['indep_own_mass']:.3f}) argmax {v[k]['argmax_acc']:.3f} "
                         f"ARI argmax/1d/rows {v[k]['ari_argmax']:.3f}/{v[k]['ari_kmeans_1d']:.3f}/{v[k]['ari_kmeans_rows']:.3f}"
                         for k in ("start", "after_ITERS", "end") if k in v]
                print(f"    {name:13s}" + (f" (from {v['start_name']})" if "start_name" in v else "") + f" [{v['passes']} passes, last delta {v['last_delta']:.0e}]")
                for p in parts:
                    print("      " + p)
        out["by_M"][M] = res
    out["seconds"] = time.time() - t0
    json.dump(out, open(ROOT / "results/football_valid.json", "w"), indent=1, default=float)
    print(f"\n{time.time() - t0:.0f} s")
