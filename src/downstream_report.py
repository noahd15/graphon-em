"""Report of the downstream test (downstream_paras.py), written with the protocol before the run (README, "Downstream
test"). Reads results/downstream/<tag>.json and <tag>_positions.json.
  primary   D = mean over the four statistics (degree, clustering, orbit, spectral MMD) of log(max(MMD_em_map, FLOOR) /
            max(MMD_fiedler, FLOOR)), paired by dataset and seed; negative favours EM positions
  per set   mean D and a paired t 95% interval over the 5 seeds, and the sign count
  pooled    mean D and a t 95% interval over all dataset x seed pairs (25), and the sign count
  verdict   "EM positions help" if the pooled interval is below 0 and no dataset's interval is above 0; "EM positions
            hurt" if the pooled interval is above 0; otherwise "no detectable difference"
  secondary em_rank against fiedler (same D); per-statistic log ratios; the degree arm's raw MMDs; the paired runs' W
            difference (the arms should share W); training-placement log-likelihoods per pair
  python3 downstream_report.py            (MODE=off python3 downstream_report.py for the first, no-rescale run)
"""
import glob, json, os
from pathlib import Path

import numpy as np
from scipy import stats

SRC = Path(__file__).resolve().parent            # src/: the scripts
ROOT = SRC.parent                                  # the repo: results/, writeup/, data/
D_DIR = ROOT / "results/downstream"
DATASETS = ["gph_sbm5_n300", "gph_ring_n300", "gph_smooth_decay_n300", "gph_powerlaw_n300", "dd"]
SEEDS = [0, 1, 2, 3, 4]
STATS = ["degree", "clustering", "orbit", "spectral"]
FLOOR = 1e-3
MODE = os.environ.get("MODE", "global"); assert MODE in ("global", "off")   # off: the first run (no rescale), kept as recorded
SUFFIX = {"fiedler": "_dsp", "degree": "_dsp", "em_rank": "_dsp_emrank", "em_map": "_dsp_emmap"}


def load(dataset, arm, seed):
    order = "" if arm == "degree" else "_fiedler"
    pat = f"{dataset}_graphon_L2{'' if MODE == 'off' else '_' + MODE}_momentnet_k4_draw{order}{'_s' + str(seed) if seed else ''}{SUFFIX[arm]}.json"
    path = D_DIR / pat
    if not path.exists():
        return None, None
    pos = D_DIR / pat.replace(".json", "_positions.json")
    return json.load(open(path)), (json.load(open(pos)) if pos.exists() else None)


def log_ratios(a, b):
    return np.array([np.log(max(a["mmd"][k], FLOOR) / max(b["mmd"][k], FLOOR)) for k in STATS])


def interval(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return float(x.mean()) if len(x) else np.nan, np.nan, np.nan
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean()), float(x.mean() - h), float(x.mean() + h)


def compare(arm):
    print(f"\n=== {arm} against fiedler: D = mean log MMD ratio over {STATS} (negative favours {arm}) ===")
    pooled, upper_bad, rows = [], False, {}
    for ds in DATASETS:
        Ds, per_stat, wdiff = [], [], []
        for s in SEEDS:
            a, _ = load(ds, arm, s); b, _ = load(ds, "fiedler", s)
            if a is None or b is None:
                continue
            r = log_ratios(a, b); per_stat.append(r); Ds.append(r.mean())
            wdiff.append(float(np.abs(np.array(a["W_hat"]) - np.array(b["W_hat"])).max()))
        m, lo, hi = interval(Ds)
        upper_bad |= lo > 0
        pooled += Ds
        neg = sum(d < 0 for d in Ds)
        ps = np.mean(per_stat, 0) if per_stat else [np.nan] * 4
        print(f"{ds:24s} n {len(Ds)}  D {m:+.3f} [{lo:+.3f}, {hi:+.3f}]  {neg}/{len(Ds)} favour {arm}  per stat "
              + " ".join(f"{k[:5]} {v:+.2f}" for k, v in zip(STATS, ps)) + f"  max|dW| {max(wdiff) if wdiff else np.nan:.1e}")
    m, lo, hi = interval(pooled)
    neg = sum(d < 0 for d in pooled)
    sign_p = stats.binomtest(neg, len(pooled)).pvalue if pooled else np.nan
    print(f"{'pooled':24s} n {len(pooled)}  D {m:+.3f} [{lo:+.3f}, {hi:+.3f}]  {neg}/{len(pooled)} favour {arm} (sign p {sign_p:.3f})")
    if arm == "em_map":
        verdict = ("EM positions help" if hi < 0 and not upper_bad else "EM positions hurt" if lo > 0 else "no detectable difference")
        print(f"PRIMARY VERDICT: {verdict}" + ("" if len(pooled) == len(DATASETS) * len(SEEDS) else f"  (INCOMPLETE: {len(pooled)} pairs)"))


def raw_table():
    print("\n=== mean MMD over seeds [degree, clustering, orbit, spectral] ===")
    for ds in DATASETS:
        for arm in ("fiedler", "em_map", "em_rank", "degree"):
            rows = [load(ds, arm, s)[0] for s in SEEDS]
            rows = [[r["mmd"][k] for k in STATS] for r in rows if r is not None]
            if rows:
                print(f"{ds:24s} {arm:8s} n {len(rows)} " + " ".join(f"{v:.3f}" for v in np.mean(rows, 0)))


def placements():
    print("\n=== training placements: mean log-likelihood per pair under the fitted W (seed-averaged) ===")
    for ds in DATASETS:
        ll = {k: [] for k in ("em_map", "fiedler", "degree", "const")}
        cells = []
        for s in SEEDS:
            _, p = load(ds, "fiedler", s)
            if p is None:
                continue
            g = p["graphs"]
            ll["em_map"].append(np.mean([max(x["ll_starts"].values()) for x in g]))
            ll["fiedler"].append(np.mean([x["ll_fiedler"] for x in g]))
            ll["const"].append(np.mean([x["ll_const"] for x in g]))
            cells.append(np.mean([x["map_cells_used"] for x in g]))
        _, p = load(ds, "degree", 0)
        if p is not None:
            ll["degree"].append(np.mean([x["ll_degree"] for x in p["graphs"]]))
        print(f"{ds:24s} " + "  ".join(f"{k} {np.mean(v):+.4f}" for k, v in ll.items() if v)
              + (f"  MAP cells used {np.mean(cells):.1f}" if cells else ""))


if __name__ == "__main__":
    compare("em_map")
    compare("em_rank")
    raw_table()
    placements()
