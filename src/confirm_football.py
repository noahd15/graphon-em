"""H1 on real data, college football (football_data.py): one graph per FBS season, edge = the two teams met in the regular
season, conferences the blocks. Degree is nearly flat (CV ~0.05), so unlike Facebook the degree carries little of the
structure, and unlike DD the truth is a stable point of soft EM (football_valid.py). Same protocol as confirm_dd.py except
where noted; new script, no DD, Facebook or synthetic result and no writeup text changes.
  seasons  SEASONS (default 2014-2019; 2020 excluded); per seed a distinct split (seed's entry of a fixed shuffle of
           the 20 ways to choose N_TRAIN = 3 of 6), N_TRAIN seasons train / the rest test. Seeds share test seasons, so
           they are not independent; LOSO=1 instead runs leave-one-season-out: fold f tests on season f alone and trains
           on the other five (fold f plays the role of seed f: shuffles and the HOLD mask seeded by it)
  shuffle  every season relabelled by its own random permutation (football_data.shuffle, seeded by (seed, season)) before
           any method sees it; conferences and the truth read only for fitting the oracle W and for scoring
           (test_football_shuffle.py checks that the labels then carry no conference)
  truth    football_data.layout(train seasons): each label (10 conferences, the independents) a fixed interval of [0, 1]
           sized by its mean share of teams over the seed's train seasons; truth R block-uniform (r_i spread evenly over its
           conference's cells: the order inside a conference is arbitrary); point truth t_i evenly spaced in the interval
  M        M_DEFAULT = 64, about half a season's team count (two teams per cell, the DD rule); MS scales it
  W        both fit on the train seasons only, then frozen up to a scalar per test season (its observed density over the
           train density):
             learned W  confirm_dd.py's fit_W (start kept by objective (1) at round 0, ROUNDS x (soft E, M)); no truth used
             oracle W   one M step at the block-uniform truth R (PSEUDO prior toward the constant): block-constant, the
                        step-3 W, and the reference P of the e score
  arms     confirm_dd.py's: degree, Fiedler, angular rank; soft EM and hard EM from each, kept per season by objective (1);
           uniform r and a random permutation of the point truth; under the oracle W also the block truth (the ceiling)
  scores   test seasons, HOLD of each season's pairs hidden from the E step (the Facebook protocol):
             e         ||P_hat - P_oracle||_F / ||P_oracle||_F over i != j, pooled over the seed's test seasons;
                       P_oracle = R_b W_oracle R_b^T at the block-uniform truth
             ARI       conferences (independents excluded) against exact 1-D k-means (k = 10) on the recovered position
                       (posterior mean r_i . cand; the position itself for point arms), mean over test seasons. Primary
             ARI rows  the same against k-means (sklearn, 20 restarts) on the rows r_i (one-hot rows for point arms);
                       secondary: a learned W need not keep a conference on contiguous cells, which 1-D k-means needs
             AUC       hidden edges against hidden non-edges by P_hat on the hidden pairs, mean over test seasons; the
                       observed degree product alongside (no W)
  tests    paired over matched seeds (or folds), t interval with (seeds - 1) dof, and a two-sided sign test on the per-seed
           differences (zeros dropped). H1 as the proposal states it (likelihood EM against degree sorting and 1-D
           spectral ordering): soft EM minus its best NON-likelihood competitor (degree, Fiedler, angular rank; best = best
           mean over seeds, per metric and W) on e (holds if below zero), ARI and AUC (hold if above zero); the same
           difference on ARI rows reported as descriptive (one-hot rows of 1-D ranks share no cells, so the competitors
           score ~0 there by construction). Hard EM optimises the same likelihood, so soft EM minus hard EM is reported
           separately as the soft-vs-hard ablation, not as H1. Soft EM minus each arm and each chance level alongside
  ./run.sh confirm_football.py                 -> results/confirm_football.json        (MS=0.5 / MS=2 -> _M0.5, _M2)
  LOSO=1 ./run.sh confirm_football.py          -> results/confirm_football_loso.json   (likewise _loso_M0.5, _loso_M2)
"""
import itertools, json, os, sys, time
from pathlib import Path
import numpy as np
import torch
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

SRC = Path(__file__).resolve().parent            # src/: the scripts
ROOT = SRC.parent                                  # the repo: results/, writeup/, data/
sys.path.insert(0, str(SRC))
from football_data import SEASONS, cell_blocks, layout, season_graph, set_truth, shuffle

SEEDS, SEED0 = int(os.environ.get("SEEDS", 5)), int(os.environ.get("SEED0", 0))
ROUNDS = int(os.environ.get("ROUNDS", 8))
N_TRAIN = int(os.environ.get("N_TRAIN", 3))
MS = float(os.environ.get("MS", 1.0))
LOSO = os.environ.get("LOSO", "0") == "1"
M_DEFAULT = 64

lib = (SRC / "confirm.py").read_text().split("\nt0 = time.time()")[0]
sys.argv = [str(SRC / "confirm.py"), "gph_sbm5_n300"]      # the library only; nothing synthetic is used
cs = {"__name__": "confirm_lib", "__file__": str(SRC / "confirm.py")}
exec(compile(lib, str(SRC / "confirm.py"), "exec"), cs)
sys.argv = [str(SRC / "confirm_football.py")]
ns, E = cs["ns"], cs["ns"]["ns"]
prepare, objective, onehot, STARTS, START_NAMES = (cs[k] for k in "prepare objective onehot STARTS START_NAMES".split())
soft_init, soft_e_step, hard_e_step, m_step = (E[k] for k in "soft_init soft_e_step hard_e_step m_step".split())
P_MAX, HOLD, PSEUDO = E["P_MAX"], E["HOLD"], E["PSEUDO"]
L = ROOT / "results"
H1_COMPETITORS = ["degree rank", "fiedler rank", "angular rank"]   # the non-likelihood orderings H1 names
ABLATION = "hard EM"                                                # same likelihood: the soft-vs-hard ablation, not H1
COMPETITORS = H1_COMPETITORS + [ABLATION]
CHANCE = ["uniform r", "random permutation"]
METRICS = dict(e=-1, ari=+1, ari_rows=+1, auc=+1)          # sign: +1 if higher is better
H1_METRICS = ("e", "ari", "auc")                            # ari_rows descriptive only: one-hot rows of 1-D ranks share no cells


def set_grid(m):
    """M and the cell centres in em_positions.py's, em_explore.py's and confirm.py's namespaces. Returns the uniform log prior."""
    for d in (E, ns, cs):
        d["M"], d["cand"] = m, torch.linspace(0, 1, m)
    return torch.full((m,), -float(np.log(m)))


def kmeans_1d(x, k):
    """Exact 1-D k-means (dynamic programme over the sorted values): labels in the input order."""
    order = np.argsort(x, kind="stable"); xs = np.asarray(x, dtype=np.float64)[order]; n = len(xs)
    s1 = np.concatenate([[0], np.cumsum(xs)]); s2 = np.concatenate([[0], np.cumsum(xs ** 2)])
    D = np.full((k + 1, n + 1), np.inf); D[0, 0] = 0; B = np.zeros((k + 1, n + 1), dtype=np.int64)
    for c in range(1, k + 1):
        for i in range(c, n + 1):
            js = np.arange(c - 1, i)
            v = D[c - 1, js] + (s2[i] - s2[js] - (s1[i] - s1[js]) ** 2 / (i - js))
            B[c, i] = js[np.argmin(v)]; D[c, i] = v.min()
    lab = np.empty(n, dtype=np.int64); i = n
    for c in range(k, 0, -1):
        j = B[c, i]; lab[j:i] = c - 1; i = j
    out = np.empty(n, dtype=np.int64); out[order] = lab
    return out


def ari_scores(R, u, y, ok, k):
    """(ARI of 1-D k-means on u, ARI of k-means on the rows of R) against the conferences y on the teams ok; 0 for an arm
    that puts every team at the same place (uniform r)."""
    if u is None or np.ptp(u[ok]) < 1e-9:
        a1 = 0.0
    else:
        a1 = float(adjusted_rand_score(y[ok], kmeans_1d(u[ok], k)))
    X = R[ok]
    if np.unique(np.round(X, 9), axis=0).shape[0] < k:
        a2 = 0.0 if np.unique(np.round(X, 9), axis=0).shape[0] == 1 else float(adjusted_rand_score(y[ok], np.unique(np.round(X, 9), axis=0, return_inverse=True)[1].ravel()))
    else:
        a2 = float(adjusted_rand_score(y[ok], KMeans(k, n_init=20, random_state=0).fit_predict(X)))
    return a1, a2


def as_test(g, seed_mask, hold):
    A, obs, extra = prepare(g, torch.Generator().manual_seed(seed_mask), hold)
    return dict(A=A, obs=obs, **extra, block=np.asarray(g.graph["block"]), ok=~np.asarray(g.graph["indep"]), year=g.graph["year"])


def fit_W(ts, M, uniform):
    """confirm_dd.py's fit_W: learned W, start name, train density."""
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


def auc(score, label):
    """Mann-Whitney AUC, ties counted half (confirm_facebook.py's)."""
    r = stats.rankdata(score); pos = label.sum(); neg = len(label) - pos
    return float((r[label].sum() - pos * (pos + 1) / 2) / (pos * neg))


def arms_under(t, W, uniform, cand, Rb, oracle, perm):
    """{arm: (R, recovered positions or None)} under one frozen W (confirm_dd.py's arms; the block truth for the ceiling)."""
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
        arms["true positions"] = (Rb, Rb @ cand)
    r = soft_e_step(A, obs, Rb, W, uniform)                         # diagnostic (the step-3 truth start), in no test
    arms["soft EM from truth (diagnostic)"] = (r, r @ cand)
    objs = {k: objective(A, obs, arms[k][0], W) for k in ("soft EM", "soft EM from truth (diagnostic)")}
    return arms, objs


def split(seed, graphs, loso=None):
    """The only way seasons reach the methods: seed's random season split (or, loso=True, test on the seed-th season and
    train on the rest), the layout from the train seasons, every season shuffled by its own permutation and prepared
    (train: all pairs observed; test: the HOLD mask of its seed). test_football_shuffle.py calls this."""
    years = sorted(graphs)
    if LOSO if loso is None else loso:
        train_y = [y for k, y in enumerate(years) if k != seed]
    else:
        combos = list(itertools.combinations(years, N_TRAIN))      # seeds take distinct splits (20 for 3 of 6)
        train_y = list(combos[np.random.default_rng(7).permutation(len(combos))[seed % len(combos)]])
    test_y = [y for y in years if y not in train_y]
    lay = layout([graphs[y] for y in train_y])
    sh = lambda y: shuffle(set_truth(graphs[y], lay), np.random.default_rng((seed, y)))
    train = [as_test(sh(y), 0, False) for y in train_y]
    tests = [as_test(sh(y), seed * 100003 + y, True) for y in test_y]
    return lay, train, tests


def run_seed(seed, graphs):
    M = int(round(M_DEFAULT * MS))
    uniform, cand = set_grid(M), torch.linspace(0, 1, M)
    lay, train, tests = split(seed, graphs)
    K = len(lay); cb = cell_blocks(lay, cand.numpy()); cells = np.bincount(cb, minlength=K)
    assert (cells > 0).all(), f"M {M}: a label has no cell"
    Rb = lambda t: torch.as_tensor((t["block"][:, None] == cb[None, :]) / cells[t["block"]][:, None], dtype=torch.float32)
    t0 = time.time()
    W_learned, start, rho_train = fit_W(train, M, uniform)
    W_oracle = m_step([(t["A"], t["obs"], None) for t in train], [Rb(t) for t in train], torch.full((M, M), rho_train), False)[0]
    fit_s = time.time() - t0
    acc, per_season = {}, []
    for t in tests:
        y = t["year"]
        k_conf = len(np.unique(t["block"][t["ok"]]))
        rho = float(t["A"].sum() / t["obs"].sum())
        Ws = dict(learned=(W_learned * rho / rho_train).clamp(max=P_MAX), oracle=(W_oracle * rho / rho_train).clamp(max=P_MAX))
        R_b = Rb(t)
        P_or = R_b @ Ws["oracle"] @ R_b.T
        off = ~torch.eye(t["n"], dtype=torch.bool)
        ref = float((P_or[off].double() ** 2).sum())
        lo, hi = t["hidden"].nonzero(as_tuple=True)
        label = t["A_full"][lo, hi].numpy() > 0
        perm = torch.as_tensor(np.random.default_rng((seed, y, 1)).permutation(t["n"]))
        torch.manual_seed(seed * 100003 + y)
        row = dict(season=y, n=t["n"], hidden_edges=int(label.sum()), hidden_pairs=len(label))
        for wk, W in Ws.items():
            arms, objs = arms_under(t, W, uniform, cand, R_b, wk == "oracle", perm)
            row[f"{wk} W: objective"] = objs
            for name, (R, u) in arms.items():
                P_hat = R @ W @ R.T
                err = float(((P_hat - P_or)[off].double() ** 2).sum())
                a1, a2 = ari_scores(R.numpy().astype(np.float64), None if u is None else u.numpy().astype(np.float64), t["block"], t["ok"], k_conf)
                a = auc(P_hat[lo, hi].numpy(), label)
                key = f"{wk} W: {name}"
                s = acc.setdefault(key, dict(err=0.0, ref=0.0, ari=[], ari_rows=[], auc=[]))
                s["err"] += err; s["ref"] += ref; s["ari"].append(a1); s["ari_rows"].append(a2); s["auc"].append(a)
                row[key] = dict(e=float(np.sqrt(err / ref)), ari=a1, ari_rows=a2, auc=a)
        d = t["A"].sum(1)
        acc.setdefault("degree product (no W)", dict(err=float("nan"), ref=1.0, ari=[], ari_rows=[], auc=[]))["auc"].append(auc((d[lo] * d[hi]).numpy(), label))
        per_season.append(row)
    nanmean = lambda x: float(np.mean(x)) if x else float("nan")
    scores = {key: dict(e=float(np.sqrt(s["err"] / s["ref"])), ari=nanmean(s["ari"]), ari_rows=nanmean(s["ari_rows"]), auc=float(np.mean(s["auc"])))
              for key, s in acc.items()}
    for wk in ("learned", "oracle"):
        o = np.array([[r[f"{wk} W: objective"][k] for k in ("soft EM", "soft EM from truth (diagnostic)")] for r in per_season])
        scores[f"{wk} W: objective"] = dict(soft_em=float(o[:, 0].mean()), from_truth=float(o[:, 1].mean()),
                                            truth_start_higher=float(np.mean(o[:, 1] > o[:, 0])))
    meta = dict(M=M, train=[t["year"] for t in train], test=[t["year"] for t in tests], start=start, train_density=rho_train,
                fit_seconds=fit_s, seconds=time.time() - t0, cells=dict(zip(lay, cells.tolist())))
    return scores, meta, per_season


def paired(per_seed, a, b, metric):
    x = np.array([s[a][metric] for s in per_seed]); y = np.array([s[b][metric] for s in per_seed]); d = x - y
    half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
    sign = METRICS[metric]
    good, bad = int((sign * d > 0).sum()), int((sign * d < 0).sum())
    p = float(stats.binomtest(good, good + bad, 0.5).pvalue) if good + bad else float("nan")
    return dict(a=a, b=b, metric=metric, mean=float(d.mean()), lo=float(d.mean() - half), hi=float(d.mean() + half), per_seed=d.tolist(),
                sign_better=good, sign_worse=bad, sign_p=p)


def verdict(h):
    """'soft better' / 'other better' if the t interval excludes zero (in the metric's direction), else 'no difference'."""
    sign = METRICS[h["metric"]]
    lo, hi = sign * h["lo"], sign * h["hi"]
    return "soft better" if min(lo, hi) > 0 else "other better" if max(lo, hi) < 0 else "no difference"


if __name__ == "__main__":
    t0 = time.time()
    graphs = {y: season_graph(y) for y in SEASONS}
    if LOSO:
        SEED0, SEEDS = 0, len(graphs)                                  # one fold per season
    per_seed, metas, seasons_out = [], [], []
    for seed in range(SEED0, SEED0 + SEEDS):
        scores, meta, ps = run_seed(seed, graphs)
        per_seed.append(scores); metas.append(meta); seasons_out.append(ps)
        print(f"seed {seed}: M {meta['M']}, train {meta['train']} / test {meta['test']}, learned-W start {meta['start']}, "
              f"fit {meta['fit_seconds']:.0f} s, seed {meta['seconds']:.0f} s  [{time.time() - t0:.0f} s]", flush=True)
    names = [k for k in per_seed[0] if not k.endswith("objective")]
    mean = {k: {m: float(np.mean([s[k][m] for s in per_seed])) for m in METRICS} for k in names}
    for wk in ("learned", "oracle"):
        mean[f"{wk} W: objective"] = {m: float(np.mean([s[f"{wk} W: objective"][m] for s in per_seed])) for m in ("soft_em", "from_truth", "truth_start_higher")}
    tests = {}
    for wk in ("learned", "oracle"):
        for m, sign in METRICS.items():
            comp = {c: mean[f"{wk} W: {c}"][m] for c in H1_COMPETITORS}
            best = max(comp, key=lambda c: sign * comp[c])
            h = paired(per_seed, f"{wk} W: soft EM", f"{wk} W: {best}", m)
            h["holds"] = bool(h["hi"] < 0) if sign < 0 else bool(h["lo"] > 0)
            tests[f"{'H1' if m in H1_METRICS else 'descriptive'} {wk} W {m}"] = h
            h = paired(per_seed, f"{wk} W: soft EM", f"{wk} W: {ABLATION}", m)
            h["verdict"] = verdict(h)
            tests[f"ablation soft-hard {wk} W {m}"] = h
            for c in COMPETITORS + CHANCE:
                tests[f"soft EM - {c}, {wk} W, {m}"] = paired(per_seed, f"{wk} W: soft EM", f"{wk} W: {c}", m)
    tests["soft EM (learned W) - degree product, auc"] = paired(per_seed, "learned W: soft EM", "degree product (no W)", "auc")
    print(f"{SEEDS} seeds; e vs P_oracle (pooled over the seed's test seasons), ARI (1-D k-means; rows k-means), hidden-pair AUC (means over test seasons)")
    for k in names:
        sd = {m: np.std([s[k][m] for s in per_seed], ddof=1) if SEEDS > 1 else float("nan") for m in METRICS}
        print(f"  {k:40s} e {mean[k]['e']:.3f} ({sd['e']:.3f})   ARI {mean[k]['ari']:.3f} ({sd['ari']:.3f})   ARI rows {mean[k]['ari_rows']:.3f} ({sd['ari_rows']:.3f})"
              f"   AUC {mean[k]['auc']:.3f} ({sd['auc']:.3f})", flush=True)
    for wk in ("learned", "oracle"):
        o = mean[f"{wk} W: objective"]
        print(f"  {wk} W objective (1) per observed pair: soft EM {o['soft_em']:.4f}, soft EM from truth {o['from_truth']:.4f}; "
              f"truth start higher on {o['truth_start_higher']:.0%} of test seasons", flush=True)
    unit = "fold" if LOSO else "seed"
    fmt = lambda v: (f"{v['a']} - {v['b']} = {v['mean']:+.4f}  95% [{v['lo']:+.4f}, {v['hi']:+.4f}]  sign {v['sign_better']}/{v['sign_better'] + v['sign_worse']} "
                     f"in soft EM's favour (p {v['sign_p']:.3f})  per {unit} [" + ", ".join(f"{x:+.3f}" for x in v["per_seed"]) + "]")
    print("H1 (soft EM minus the best non-likelihood competitor: degree, Fiedler, angular rank)")
    for k, v in tests.items():
        if k.startswith(("H1", "descriptive")):
            print(f"  {k:28s} {fmt(v)}  holds {v['holds']}", flush=True)
    print("soft-vs-hard ablation (soft EM minus hard EM: the same likelihood, not H1)")
    for k, v in tests.items():
        if k.startswith("ablation"):
            print(f"  {k:28s} {fmt(v)}  {v['verdict']}", flush=True)
    out = dict(config=dict(seeds=list(range(SEED0, SEED0 + SEEDS)), seasons=SEASONS, n_train=len(SEASONS) - 1 if LOSO else N_TRAIN,
                           loso=LOSO, rounds=ROUNDS, ms=MS, m=int(round(M_DEFAULT * MS)), hold=HOLD, pseudo=PSEUDO,
                           h1_competitors=H1_COMPETITORS, ablation=ABLATION),
               per_seed=per_seed, mean=mean, tests=tests, meta=metas, per_season=seasons_out)
    if LOSO:
        tag = "_loso" + ("_smoke" if (ROUNDS != 8 or SEASONS != list(range(2014, 2020))) else "")
    else:
        tag = "_smoke" if (SEEDS < 3 or ROUNDS != 8 or SEED0 != 0 or N_TRAIN != 3 or SEASONS != list(range(2014, 2020))) else ""
    tag += "" if MS == 1.0 else f"_M{MS:g}"
    json.dump(out, open(L / f"confirm_football{tag}.json", "w"), indent=1)
    print(f"-> results/confirm_football{tag}.json  [{time.time() - t0:.0f} s]")
