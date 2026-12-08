"""DD with a SIGL graphon (PROTOCOL_dd_sigl.md, written before the run): the report.
SIGL runs from results/dd_sigl/ (tag suffix _fin_sigl, _fin_emrank_sigl); momentnet runs from the 20-seed H3 rerun,
results/final_h3_more/ (read only; same splits, seeds and PARAS settings). D(a, b) per seed is item 4's score: the mean
over degree, clustering, orbit and spectral MMD of log(max(MMD_a, 1e-3) / max(MMD_b, 1e-3)); negative favours a.
Paired 95% t intervals over the 20 seeds (19 dof) and sign counts.
  primary     A  (the main question) em_rank vs fiedler, both under SIGL's W. EM's order helps on DD under SIGL if the interval lies below 0,
                 hurts if it lies above 0, otherwise no detectable difference.
  secondary   B  A minus the same comparison under momentnet's W (per seed): SIGL makes EM's order relatively better if
                 the interval lies below 0
              C1 fiedler under SIGL vs fiedler under momentnet       (does SIGL help PARAS's default)
              C2 em_rank under SIGL vs em_rank under momentnet
              C3 em_rank under SIGL vs fiedler under momentnet      (the new pipeline against PARAS's default)
  graphon     G1 SIGL minus momentnet, G2 SIGL minus constant, G3 momentnet minus constant: DD test graphs' log-likelihood
              per held-out pair (20% hidden; EM placement on the other 80%) (dd_sigl_graphon_check.py), paired over seeds. SIGL fits DD better if G1's interval
              lies above 0; SIGL is near-constant if G2's does not. Reading: near-constant -> inconclusive about the
              estimator; fits better and A not above 0 -> the momentnet estimate was the bottleneck; fits better and A
              above 0 -> a single graphon may not suit proteins, or the even-spacing step is the issue
  also        per-statistic log ratios, mean raw MMDs, max |dW| between the SIGL arms (0 by construction), the grids'
              mean and effective rank, SIGL fit times, start picks, and placement log-likelihoods per pair
  python3 src/dd_sigl_report.py | tee results/dd_sigl/report.txt      (also writes results/dd_sigl/report.json)
"""
import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
SIGL, MN = ROOT / "results/dd_sigl", ROOT / "results/final_h3_more"
SEEDS = list(range(10, 30))
STATS = ["degree", "clustering", "orbit", "spectral"]
FLOOR = 1e-3
RUNS = {("sigl", "fiedler"): (SIGL, "_fin_sigl"), ("sigl", "em_rank"): (SIGL, "_fin_emrank_sigl"),
        ("momentnet", "fiedler"): (MN, "_fin"), ("momentnet", "em_rank"): (MN, "_fin_emrank")}


def load(fit, arm, seed):
    d, suf = RUNS[fit, arm]
    path = d / f"dd_graphon_L2_global_momentnet_k4_draw_fiedler_s{seed}{suf}.json"
    if not path.exists():
        return None, None
    pos = Path(str(path).replace(".json", "_positions.json"))
    return json.load(open(path)), (json.load(open(pos)) if pos.exists() else None)


def interval(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return (float(x.mean()) if len(x) else np.nan), np.nan, np.nan
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean()), float(x.mean() - h), float(x.mean() + h)


def ratios(a, b):
    return np.array([np.log(max(a["mmd"][k], FLOOR) / max(b["mmd"][k], FLOOR)) for k in STATS])


def summarise(name, per_seed, per_stat=None, label="first"):
    vals = [per_seed[s] for s in SEEDS if s in per_seed]
    m, lo, hi = interval(vals)
    neg = int(sum(v < 0 for v in vals))
    verdict = "below 0" if hi < 0 else "above 0" if lo > 0 else "spans 0"
    ps = np.mean(per_stat, 0) if per_stat else [np.nan] * 4
    print(f"{name:58s} n {len(vals):2d}  D {m:+.3f} [{lo:+.3f}, {hi:+.3f}] ({verdict})  {neg}/{len(vals)} favour {label}  per stat "
          + " ".join(f"{k[:5]} {v:+.2f}" for k, v in zip(STATS, ps)))
    return dict(mean=m, lo=lo, hi=hi, n=len(vals), favour=neg, interval=verdict, per_seed={int(s): per_seed[s] for s in per_seed},
                per_stat=dict(zip(STATS, map(float, ps))))


def pair(fa, aa, fb, ab):
    D, per_stat = {}, []
    for s in SEEDS:
        a, _ = load(fa, aa, s); b, _ = load(fb, ab, s)
        if a is not None and b is not None:
            r = ratios(a, b); D[s] = float(r.mean()); per_stat.append(r)
    return D, per_stat


def effrank(W):
    ev = np.abs(np.linalg.eigvalsh(np.asarray(W, float) / len(W)))
    p = ev / ev.sum()
    return float(np.exp(-(p[p > 0] * np.log(p[p > 0])).sum()))


def graphon_check(A):
    """dd_sigl_graphon_check.py's output: test-graph log-likelihood per pair with EM placement, paired over seeds."""
    path = SIGL / "graphon_check.json"
    print("\n=== graphon check: DD test graphs, 20% of pairs held out; graphons rescaled to the observed density, EM placement on the observed pairs ===")
    if not path.exists():
        print("not run yet (dd_sigl_graphon_check.py)"); return None
    g = {int(k): v for k, v in json.load(open(path))["seeds"].items()}
    seeds = [s for s in SEEDS if s in g]
    res = {}
    for key, a, b, name in [("G1", "sigl_em", "momentnet_em", "G1 SIGL minus momentnet"),
                            ("G2", "sigl_em", "const", "G2 SIGL minus constant"),
                            ("G3", "momentnet_em", "const", "G3 momentnet minus constant")]:
        d = [g[s][a] - g[s][b] for s in seeds]
        m, lo, hi = interval(d)
        res[key] = dict(mean=m, lo=lo, hi=hi, n=len(d), interval="above 0" if lo > 0 else "below 0" if hi < 0 else "spans 0")
        print(f"{name:30s} ll/pair {m:+.4f} [{lo:+.4f}, {hi:+.4f}] ({res[key]['interval']}), n {len(d)}  (positive: the first fits better)")
    for fit in ("sigl", "momentnet"):
        print(f"{fit:9s} mean ll/pair EM {np.mean([g[s][fit + '_em'] for s in seeds]):.4f}  Fiedler placement "
              f"{np.mean([g[s][fit + '_fiedler'] for s in seeds]):.4f}  std/mean {np.mean([g[s][fit + '_cv'] for s in seeds]):.3f}  "
              f"cut norm of W/mean - 1 {np.mean([g[s][fit + '_cut_rel'] for s in seeds]):.3f}")
    print(f"{'constant':9s} mean ll/pair {np.mean([g[s]['const'] for s in seeds]):.4f}")
    better, near_const = res["G1"]["interval"] == "above 0", res["G2"]["interval"] != "above 0"
    reading = ("inconclusive about the estimator: SIGL's graphon is not clearly better than constant" if near_const else
               "SIGL does not fit DD better than momentnet: the test says little about misspecification" if not better else
               "the momentnet estimate was the bottleneck" if A["interval"] != "above 0" else
               "a single graphon may not suit proteins, or the even-spacing step is the issue")
    print(f"reading (protocol's table): {reading}")
    res.update(reading=reading, sigl_fits_better=better, sigl_near_constant=near_const)
    return res


if __name__ == "__main__":
    out = {}
    print("=== D = mean log MMD ratio over degree, clustering, orbit, spectral (negative favours the first) ===")
    A, A_stat = pair("sigl", "em_rank", "sigl", "fiedler")
    out["A"] = summarise("A  PRIMARY  em_rank vs fiedler, SIGL W", A, A_stat, "em_rank")
    M, M_stat = pair("momentnet", "em_rank", "momentnet", "fiedler")
    out["A_momentnet"] = summarise("   (reference) em_rank vs fiedler, momentnet W", M, M_stat, "em_rank")
    B = {s: A[s] - M[s] for s in A if s in M}
    out["B"] = summarise("B  A minus the same under momentnet", B, label="SIGL")
    for key, args, name in [("C1", ("sigl", "fiedler", "momentnet", "fiedler"), "C1 fiedler: SIGL vs momentnet"),
                            ("C2", ("sigl", "em_rank", "momentnet", "em_rank"), "C2 em_rank: SIGL vs momentnet"),
                            ("C3", ("sigl", "em_rank", "momentnet", "fiedler"), "C3 em_rank+SIGL vs fiedler+momentnet (default)")]:
        D, st = pair(*args)
        out[key] = summarise(name, D, st, "first")
    verdict = out["A"]["interval"]
    print(f"\nPRIMARY: EM's order under SIGL's W on DD: "
          f"{ {'below 0': 'helps', 'above 0': 'hurts', 'spans 0': 'no detectable difference'}[verdict] } "
          f"(D {out['A']['mean']:+.3f} [{out['A']['lo']:+.3f}, {out['A']['hi']:+.3f}], {out['A']['favour']}/{out['A']['n']} favour em_rank)"
          f"{'' if out['A']['n'] == len(SEEDS) else '  (INCOMPLETE)'}")

    print("\n=== mean raw MMD over seeds [degree, clustering, orbit, spectral]; grids; placements ===")
    out["raw"] = {}
    for (fit, arm) in RUNS:
        rows = [load(fit, arm, s) for s in SEEDS]
        rows = [(r, p) for r, p in rows if r is not None]
        if not rows:
            continue
        mmd = np.mean([[r["mmd"][k] for k in STATS] for r, _ in rows], 0)
        W = [np.array(r["W_hat"]) for r, _ in rows]
        g = [d for _, p in rows if p for d in p["graphs"]]
        starts = {k: sum(d["start"] == k for d in g) for k in ("fiedler", "degree", "angular")}
        ll = {k: float(np.mean([d[k] for d in g])) for k in ("ll_used", "ll_fiedler", "ll_const")} if g else {}
        fit_secs = [r["sigl_info"]["stage1_secs"] + r["sigl_info"]["stage2_secs"] for r, _ in rows if r.get("sigl_info")]
        out["raw"][f"{fit}/{arm}"] = dict(n=len(rows), mmd=dict(zip(STATS, map(float, mmd))), W_mean=float(np.mean([w.mean() for w in W])),
                                          W_effrank=float(np.mean([effrank(w) for w in W])), starts=starts, ll=ll,
                                          sigl_fit_secs=float(np.mean(fit_secs)) if fit_secs else None)
        print(f"{fit:9s} {arm:8s} n {len(rows):2d}  MMD " + " ".join(f"{v:.3f}" for v in mmd)
              + f"  W mean {out['raw'][f'{fit}/{arm}']['W_mean']:.4f} effrank {out['raw'][f'{fit}/{arm}']['W_effrank']:.1f}"
              + (f"  ll/pair used {ll['ll_used']:.4f} fiedler {ll['ll_fiedler']:.4f} const {ll['ll_const']:.4f}" if ll else "")
              + f"  starts {starts}" + (f"  SIGL fit {np.mean(fit_secs):.0f}s" if fit_secs else ""))
    dW = [float(np.abs(np.array(load("sigl", "em_rank", s)[0]["W_hat"]) - np.array(load("sigl", "fiedler", s)[0]["W_hat"])).max())
          for s in SEEDS if load("sigl", "em_rank", s)[0] is not None and load("sigl", "fiedler", s)[0] is not None]
    out["max_dW_sigl_arms"] = max(dW) if dW else None
    print(f"max |dW| between the SIGL arms: {out['max_dW_sigl_arms']}")
    out["graphon_check"] = graphon_check(out["A"])
    out["seeds"] = SEEDS
    json.dump(out, open(SIGL / "report.json", "w"), indent=1)
