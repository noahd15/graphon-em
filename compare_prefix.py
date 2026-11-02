"""Old against new for amendment 2026-11-01 (node order leaked the truth): every interval and verdict of the confirmatory
runs, read from results/prefix_4d8069c/ (pre-fix, commit 4d8069c) and results/ (post-fix), plus the paired old-vs-new
difference of e for each arm the leak touched. No new analysis: only fields the runs already wrote.
  intervals  every entry of tests / comparisons / H2_learned: mean [lo, hi] old and new, its verdict field if it has one,
             and the side of zero the interval sits on (below / above / spans); 'FLIP' when a verdict or that side changes
  verdicts   the verdict fields of the cut-norm scripts; start picks of confirm.py, confirm_gibbs.py, confirm_learned.py
             and em_explore.py's learned-W run
  arms       new - old per seed, paired over the 3 seeds (t interval, 2 dof), for the degree-touched arms: e, and every
             other measure the run recorded per arm (pair error; the cut-norm scripts' worst cuts), so a flipped verdict
             can be traced to the arm that moved
  ./run.sh compare_prefix.py          -> results/compare_prefix.json, tables on stdout
"""
import json
from pathlib import Path
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent
OLD, NEW = ROOT / "results/prefix_4d8069c", ROOT / "results"
FAMILIES = ["gph_sbm5_n300", "gph_ring_n300", "gph_smooth_decay_n300", "gph_powerlaw_n300"]
RUNS = ([f"confirm_{d}{s}" for s in ("", "_n100", "_n1000") for d in FAMILIES]
        + [f"confirm_gibbs_{d}" for d in FAMILIES] + ["confirm_gibbs_gph_ring_n300_long"]
        + [f"confirm_learned_{d}{s}" for s in ("", "_ktrain1", "_ktrain5", "_ktrain20") for d in FAMILIES]
        + [f"confirm_{c}_{d}" for c in ("cutcheck", "pointcut", "intervalcut", "nodecut") for d in FAMILIES])
TOUCHED = ["degree rank", "soft EM from degree", "hard EM from degree", "soft EM", "hard EM", "soft EM, argmax",
           "cut-norm E step", "cut-norm E step, argmax"]


def side(t):
    return "below" if t["hi"] < 0 else "above" if t["lo"] > 0 else "spans"


def paired(d):
    d = np.asarray(d); half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
    return dict(mean=float(d.mean()), lo=float(d.mean() - half), hi=float(d.mean() + half), per_seed=d.tolist())


def measures_of(row):
    """(arm, measure) -> value: a bare float is that arm's e; an arm's dict holds e and the run's other measures."""
    return {(k, m): x for k, v in row.items()
            for m, x in ((("e", v),) if isinstance(v, float) else v.items() if isinstance(v, dict) and "e" in v else ())
            if isinstance(x, float)}


out = {}
for run in RUNS:
    old, new = (json.load(open(p / f"{run}.json")) for p in (OLD, NEW))
    rec = dict(intervals={}, verdicts={}, picks={}, arms={})
    for key in ("tests", "comparisons"):
        for name in new.get(key, {}):
            o, n = old[key][name], new[key][name]
            v = {k: (o.get(k), n.get(k)) for k in ("holds", "refuted", "real") if k in n}
            flip = side(o) != side(n) or any(a != b for a, b in v.values())
            rec["intervals"][name] = dict(old={k: o[k] for k in ("mean", "lo", "hi")}, new={k: n[k] for k in ("mean", "lo", "hi")},
                                          side=(side(o), side(n)), verdict=v, flip=flip)
    if "H2_learned" in new:
        o, n = old["H2_learned"], new["H2_learned"]
        rec["intervals"]["H2_learned"] = dict(old={k: o[k] for k in ("mean", "lo", "hi")}, new={k: n[k] for k in ("mean", "lo", "hi")},
                                              side=(side(o), side(n)), verdict=dict(refuted=(o["refuted"], n["refuted"])),
                                              flip=side(o) != side(n) or o["refuted"] != n["refuted"])
    if "verdict" in new:
        rec["verdicts"] = dict(old=old["verdict"], new=new["verdict"], flip=old["verdict"] != new["verdict"])
    for key in ("start_picks", "gibbs_start_picks"):
        if key in new:
            rec["picks"] = dict(old=old[key], new=new[key])
    if run.startswith("confirm_learned"):
        rec["picks"] = dict(old=[s["start"] for s in old["per_seed"]], new=[s["start"] for s in new["per_seed"]])
        for arm in ("likelihood", "cut-norm"):
            rec["arms"][f"{arm}, e"] = paired([n[arm]["e"] - o[arm]["e"] for o, n in zip(old["per_seed"], new["per_seed"])])
    else:
        mo, mn = [measures_of(r) for r in old["per_seed"]], [measures_of(r) for r in new["per_seed"]]
        for arm in TOUCHED:
            for a, m in mn[0]:
                if a == arm:
                    rec["arms"][f"{arm}, {m}"] = paired([n[a, m] - o[a, m] for o, n in zip(mo, mn)])
    out[run] = rec

old_x, new_x = (json.load(open(p / "em_explore_gph_powerlaw_n300.json"))["scores"]["start_by_likelihood"] for p in (OLD, NEW))
out["em_explore_gph_powerlaw_n300"] = dict(picks=dict(old=old_x, new=new_x), same=old_x == new_x)

f3 = lambda t: f"{t['mean']:+.4f} [{t['lo']:+.4f}, {t['hi']:+.4f}]"
for run, rec in out.items():
    print(run)
    for name, t in rec.get("intervals", {}).items():
        v = "  ".join(f"{k} {a}->{b}" for k, (a, b) in t["verdict"].items())
        print(f"  {name:44s} old {f3(t['old'])}  new {f3(t['new'])}  {t['side'][0]}->{t['side'][1]}  {v}{'  FLIP' if t['flip'] else ''}")
    if rec.get("verdicts"):
        print(f"  verdict  old {rec['verdicts']['old']}  new {rec['verdicts']['new']}{'  FLIP' if rec['verdicts']['flip'] else ''}")
    if rec.get("picks"):
        print(f"  start picks  old {rec['picks']['old']}  new {rec['picks']['new']}")
    for arm, t in rec.get("arms", {}).items():
        print(f"  new - old, {arm:42s} {f3(t)}")
flips = [(run, name) for run, rec in out.items() for name, t in rec.get("intervals", {}).items() if t["flip"]] + \
        [(run, "verdict") for run, rec in out.items() if rec.get("verdicts", {}).get("flip")]
print(f"flips: {len(flips)}" + "".join(f"\n  {r}: {n}" for r, n in flips))
json.dump(dict(runs=out, flips=flips, config=dict(old=str(OLD.relative_to(ROOT)), new=str(NEW.relative_to(ROOT)))),
          open(NEW / "compare_prefix.json", "w"), indent=1)
