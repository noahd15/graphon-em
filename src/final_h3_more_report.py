"""H3 rerun with 20 fresh seeds (PROTOCOL_h3_more.md, fixed before the run): the report. Executes final_h3_report.py's
definitions unchanged (load, interval, compare, degree_starts, raw_and_placements) and points them at the new runs.
  primary     seeds 10-29 (results/final_h3_more/): em_rank against fiedler, with item 4's D, paired 95% t intervals
              (19 dof per dataset, 99 pooled) and H3 rule: the even-spaced EM order wins if the pooled interval lies
              below zero and no dataset's interval lies above zero
  secondary   seeds 5-29: item 4's seeds 5-9 (results/final_h3/, read only) together with seeds 10-29, same score and rule
  python3 src/final_h3_more_report.py | tee results/final_h3_more/report.txt     (also writes report.json there)
"""
import json
from pathlib import Path

SRC = Path(__file__).resolve().parent            # src/: the scripts
ROOT = SRC.parent                                  # the repo: results/, writeup/, data/
NEW = ROOT / "results/final_h3_more"
OLD = ROOT / "results/final_h3"
PRIMARY = list(range(10, 30))
SECONDARY = list(range(5, 30))

src = (SRC / "final_h3_report.py").read_text()
ns = {"__file__": str(SRC / "final_h3_report.py"), "__name__": "final_h3_report"}
exec(compile(src[:src.index('if __name__ == "__main__":')], "final_h3_report.py", "exec"), ns)
ns["SUFFIX"] = {"fiedler": "_fin", "em_rank": "_fin_emrank"}       # the two arms this rerun has
_load = ns["load"]


def load(dataset, arm, seed):
    """Seeds 5-9 from item 4's results (read only), seeds 10-29 from this rerun."""
    ns["D_DIR"] = OLD if seed < 10 else NEW
    return _load(dataset, arm, seed)


ns["load"] = load


def run(seeds, label):
    ns["SEEDS"] = seeds
    print(f"\n######## {label}: seeds {seeds[0]}-{seeds[-1]} ({len(seeds)} per dataset) ########")
    res = ns["compare"]("em_rank")
    p = res["pooled"]
    complete = p["n"] == len(ns["DATASETS"]) * len(seeds)
    wins = bool(p["hi"] < 0 and not any(d["lo"] > 0 for d in res["datasets"].values()))
    verdict = dict(even_spaced_order_wins=wins, em_rank_pooled_above_zero=bool(p["lo"] > 0), complete=complete)
    print(f"H3 ({label}, em_rank against fiedler): {'the even-spaced EM order wins' if wins else 'does not win'}"
          f"{'' if complete else '  (INCOMPLETE)'}; pooled D {p['mean']:+.3f} [{p['lo']:+.3f}, {p['hi']:+.3f}], "
          f"{p['favour']}/{p['n']} favour em_rank")
    return dict(compare=res, verdict=verdict)


if __name__ == "__main__":
    out = dict(primary=run(PRIMARY, "PRIMARY"), secondary=run(SECONDARY, "SECONDARY, with item 4's seeds"))
    ns["SEEDS"] = PRIMARY
    out["raw"] = ns["raw_and_placements"]()
    out["degree_starts"] = ns["degree_starts"]()
    manifest = NEW / "splits_manifest.json"
    out.update(seeds_primary=PRIMARY, seeds_secondary=SECONDARY, datasets=ns["DATASETS"],
               splits=json.load(open(manifest)) if manifest.exists() else None)
    json.dump(out, open(NEW / "report.json", "w"), indent=1)
