"""Final report, item 4: report of the H3 confirmatory run (final_h3_paras.py), written with the protocol before the run
(PROTOCOL_final.md). Reads results/final_h3/<tag>.json and <tag>_positions.json.
  D          per dataset and seed, mean over the degree, clustering, orbit and spectral MMDs of
             log(max(MMD_arm, 1e-3) / max(MMD_fiedler, 1e-3)); negative favours the arm (downstream_report.py's score)
  intervals  paired t 95% over the 5 seeds per dataset, and over all 25 dataset x seed pairs (pooled), with sign counts
  H3 (primary, em_rank)   the even-spaced EM order wins if the pooled interval lies below zero and no dataset's interval
                          lies above zero
  crowding                supported if em_jitter's pooled interval lies below zero while em_map's does not
  also       per-statistic log ratios, raw MMDs, max |dW| between each arm and fiedler (should be 0), start picks,
             placement log-likelihoods and cells used
  python3 final_h3_report.py            (SMOKE=1 for the smoke runs)
"""
import json, os
from pathlib import Path

import numpy as np
from scipy import stats

SRC = Path(__file__).resolve().parent            # src/: the scripts
ROOT = SRC.parent                                  # the repo: results/, writeup/, data/
D_DIR = ROOT / "results/final_h3"
DATASETS = ["gph_sbm5_n300", "gph_ring_n300", "gph_smooth_decay_n300", "gph_powerlaw_n300", "dd"]
SEEDS = [int(s) for s in os.environ.get("SEEDS_H3", "5,6,7,8,9").split(",")]
STATS = ["degree", "clustering", "orbit", "spectral"]
FLOOR = 1e-3
SMOKE = "_smoke" if os.environ.get("SMOKE") else ""
SUFFIX = {"fiedler": "_fin", "em_rank": "_fin_emrank", "em_map": "_fin_emmap", "em_jitter": "_fin_emjit"}


def load(dataset, arm, seed):
    path = D_DIR / f"{dataset}_graphon_L2_global_momentnet_k4_draw_fiedler_s{seed}{SUFFIX[arm]}{SMOKE}.json"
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


def compare(arm):
    print(f"\n=== {arm} against fiedler: D = mean log MMD ratio over {STATS} (negative favours {arm}) ===")
    pooled, per_ds = [], {}
    for ds in DATASETS:
        Ds, per_stat, wdiff = [], [], []
        for s in SEEDS:
            a, _ = load(ds, arm, s); b, _ = load(ds, "fiedler", s)
            if a is None or b is None:
                continue
            r = np.array([np.log(max(a["mmd"][k], FLOOR) / max(b["mmd"][k], FLOOR)) for k in STATS])
            per_stat.append(r); Ds.append(float(r.mean()))
            wdiff.append(float(np.abs(np.array(a["W_hat"]) - np.array(b["W_hat"])).max()))
        m, lo, hi = interval(Ds)
        pooled += Ds
        ps = np.mean(per_stat, 0) if per_stat else [np.nan] * 4
        per_ds[ds] = dict(mean=m, lo=lo, hi=hi, n=len(Ds), favour=int(sum(d < 0 for d in Ds)), per_seed=Ds,
                          per_stat=dict(zip(STATS, map(float, ps))), max_dW=max(wdiff) if wdiff else None)
        print(f"{ds:24s} n {len(Ds)}  D {m:+.3f} [{lo:+.3f}, {hi:+.3f}]  {per_ds[ds]['favour']}/{len(Ds)} favour {arm}  per stat "
              + " ".join(f"{k[:5]} {v:+.2f}" for k, v in zip(STATS, ps)) + f"  max|dW| {per_ds[ds]['max_dW'] if wdiff else np.nan:.1e}")
    m, lo, hi = interval(pooled)
    neg = sum(d < 0 for d in pooled)
    sign_p = stats.binomtest(neg, len(pooled)).pvalue if pooled else np.nan
    print(f"{'pooled':24s} n {len(pooled)}  D {m:+.3f} [{lo:+.3f}, {hi:+.3f}]  {neg}/{len(pooled)} favour {arm} (sign p {sign_p:.3f})")
    return dict(datasets=per_ds, pooled=dict(mean=m, lo=lo, hi=hi, n=len(pooled), favour=int(neg), sign_p=float(sign_p)))


def degree_starts():
    """Graphs whose kept start is degree, per dataset and arm: this run (relabelled), and the midway run (unrelabelled,
    seeds 0-4, results/downstream; read only) for comparison."""
    print("\n=== training graphs placed from the degree start (EM arms; the fiedler arm runs the same E step for its diagnostics) ===")
    out = {}
    for ds in DATASETS:
        row = {}
        for arm in SUFFIX:
            pos = [p["graphs"] for _, p in (load(ds, arm, s) for s in SEEDS) if p is not None]
            row[arm] = [sum(g["start"] == "degree" for gs in pos for g in gs), sum(len(gs) for gs in pos)]
        mid = {}
        for arm, suf in (("em_rank", "_dsp_emrank"), ("em_map", "_dsp_emmap")):
            n_deg = n_all = 0
            for s in range(5):
                f = ROOT / f"results/downstream/{ds}_graphon_L2_global_momentnet_k4_draw_fiedler{'_s' + str(s) if s else ''}{suf}_positions.json"
                if f.exists():
                    gs = json.load(open(f))["graphs"]; n_deg += sum(g["start"] == "degree" for g in gs); n_all += len(gs)
            mid[arm] = [n_deg, n_all]
        out[ds] = dict(final=row, midway=mid)
        print(f"{ds:24s} " + "  ".join(f"{a} {v[0]}/{v[1]}" for a, v in row.items()) + "   | midway (unrelabelled) "
              + "  ".join(f"{a} {v[0]}/{v[1]}" for a, v in mid.items()))
    return out


def raw_and_placements():
    print("\n=== mean MMD over seeds [degree, clustering, orbit, spectral]; training placements (seed-averaged) ===")
    out = {}
    for ds in DATASETS:
        for arm in SUFFIX:
            rows = [load(ds, arm, s) for s in SEEDS]
            mmd = [[r["mmd"][k] for k in STATS] for r, _ in rows if r is not None]
            pos = [p["graphs"] for _, p in rows if p is not None]
            if not mmd:
                continue
            starts = {s: sum(g["start"] == s for gs in pos for g in gs) for s in ("fiedler", "degree", "angular")}
            ll = np.mean([np.mean([g["ll_used"] for g in gs]) for gs in pos])
            cells = np.mean([np.mean([g["used_cells"] for g in gs]) for gs in pos])
            out[f"{ds}/{arm}"] = dict(mmd=np.mean(mmd, 0).tolist(), starts=starts, ll_used=float(ll), cells_used=float(cells))
            print(f"{ds:24s} {arm:9s} n {len(mmd)}  MMD " + " ".join(f"{v:.3f}" for v in np.mean(mmd, 0))
                  + f"   ll/pair used {ll:+.4f}  cells used {cells:.1f}  starts {starts}")
    return out


if __name__ == "__main__":
    res = {arm: compare(arm) for arm in ("em_rank", "em_map", "em_jitter")}
    p = {arm: res[arm]["pooled"] for arm in res}
    complete = all(v["n"] == len(DATASETS) * len(SEEDS) for v in p.values())
    wins = bool(p["em_rank"]["hi"] < 0 and not any(d["lo"] > 0 for d in res["em_rank"]["datasets"].values()))
    crowding = bool(p["em_jitter"]["hi"] < 0 and not p["em_map"]["hi"] < 0)
    verdict = dict(even_spaced_order_wins=wins, crowding_supported=crowding,
                   em_rank_pooled_above_zero=bool(p["em_rank"]["lo"] > 0), complete=complete)
    print(f"\nH3 PRIMARY (em_rank against fiedler): {'the even-spaced EM order wins' if wins else 'does not win'}"
          f"{'' if complete else '  (INCOMPLETE)'}")
    print(f"CROWDING: {'supported' if crowding else 'not supported'} (em_jitter pooled [{p['em_jitter']['lo']:+.3f}, {p['em_jitter']['hi']:+.3f}], "
          f"em_map pooled [{p['em_map']['lo']:+.3f}, {p['em_map']['hi']:+.3f}])")
    manifest = D_DIR / "splits_manifest.json"
    out = dict(compare=res, verdict=verdict, degree_starts=degree_starts(), raw=raw_and_placements(), seeds=SEEDS, datasets=DATASETS,
               splits=json.load(open(manifest)) if manifest.exists() else None)
    json.dump(out, open(D_DIR / f"report{SMOKE}.json", "w"), indent=1)
