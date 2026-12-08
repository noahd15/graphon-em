"""Checks the H3 PARAS runs from their output files, not from launcher exit codes. For every expected (dataset, arm, seed):
  - the result JSON exists and parses; its dataset and config seed match; config split is that seed's split file
  - mmd has degree, clustering, orbit and spectral, each finite and >= 0; the run did not diverge; generation produced
    graphs (gen_edges non-empty); the denoiser was trained (train_secs > 0)
  - W_hat is a 64 x 64 grid of finite values in [0, 1]
  - the _positions.json exists, names the same arm and seed, and has one entry per training graph (config n_train)
  - the run's log ends with the driver's "wrote" line
  - both arms of a seed have the identical W_hat (max |dW| = 0)
  For sigl, also the 20 cached SIGL grids and the graphon check's 20 seeds (every score present and finite).
  python3 src/check_h3_outputs.py item4 | more20 | sigl
"""
import json, math, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SYN = ["gph_sbm5_n300", "gph_ring_n300", "gph_smooth_decay_n300", "gph_powerlaw_n300"]
RUNS = {   # name: (results dir, datasets, seeds, {arm: suffix}, split dir, log name pattern, "wrote" marker)
    "item4": ("results/final_h3", SYN + ["dd"], range(5, 10),
              {"fiedler": "_fin", "em_rank": "_fin_emrank", "em_map": "_fin_emmap", "em_jitter": "_fin_emjit"},
              "results/final_h3/splits", None, "[final_h3] wrote"),
    "more20": ("results/final_h3_more", ["dd"] + SYN, range(10, 30), {"fiedler": "_fin", "em_rank": "_fin_emrank"},
               "results/final_h3_more/splits", "logs/{ds}_{arm}_s{seed}.log", "[final_h3] wrote"),
    "sigl": ("results/dd_sigl", ["dd"], range(10, 30), {"fiedler": "_fin_sigl", "em_rank": "_fin_emrank_sigl"},
             "results/final_h3_more/splits", "logs/dd_{arm}_s{seed}.log", "[dd_sigl] wrote"),
}
STATS = ["degree", "clustering", "orbit", "spectral"]


def check(name):
    d, datasets, seeds, arms, split_dir, log_pat, marker = RUNS[name]
    d = ROOT / d
    problems, ok = [], 0
    for ds in datasets:
        for seed in seeds:
            W = {}
            for arm, suf in arms.items():
                tag = f"{ds}_graphon_L2_global_momentnet_k4_draw_fiedler_s{seed}{suf}"
                p, pp = d / f"{tag}.json", d / f"{tag}_positions.json"
                where = f"{ds} {arm} s{seed}"
                if not p.exists():
                    problems.append(f"{where}: no result"); continue
                try:
                    r = json.load(open(p))
                except Exception as e:
                    problems.append(f"{where}: result does not parse ({e.__class__.__name__})"); continue
                c, bad = r.get("config", {}), []
                if r.get("dataset") != ds: bad.append(f"dataset {r.get('dataset')}")
                if c.get("seed") != seed: bad.append(f"config seed {c.get('seed')}")
                if Path(str(c.get("split"))).name != f"{ds}_split3_s{seed}.pkl": bad.append(f"split {c.get('split')}")
                mmd = r.get("mmd") or {}
                if not all(isinstance(mmd.get(k), (int, float)) and math.isfinite(mmd[k]) and mmd[k] >= 0 for k in STATS):
                    bad.append(f"mmd {mmd}")
                if r.get("diverged"): bad.append("diverged")
                if not r.get("gen_edges"): bad.append("no generated graphs")
                if not (r.get("train_secs") or 0) > 0: bad.append("no training")
                w = r.get("W_hat")
                if not (isinstance(w, list) and len(w) == 64 and all(len(row) == 64 for row in w)
                        and all(math.isfinite(v) and 0 <= v <= 1 for row in w for v in row)):
                    bad.append("W_hat not a valid 64 x 64 grid")
                else:
                    W[arm] = w
                if not pp.exists():
                    bad.append("no _positions.json")
                else:
                    pos = json.load(open(pp))
                    if pos.get("arm") != arm or pos.get("seed") != seed: bad.append(f"positions arm/seed {pos.get('arm')}/{pos.get('seed')}")
                    if len(pos.get("graphs", [])) != c.get("n_train"): bad.append(f"positions {len(pos.get('graphs', []))} graphs, n_train {c.get('n_train')}")
                if log_pat:
                    lp = d / log_pat.format(ds=ds, arm=arm, seed=seed)
                    if not lp.exists() or marker not in lp.read_text(errors="replace").strip().splitlines()[-1]:
                        bad.append(f"log {lp.name} does not end with '{marker}'")
                if bad:
                    problems.append(f"{where}: " + "; ".join(bad))
                else:
                    ok += 1
            if len(W) == len(arms):
                ref = W[next(iter(arms))]
                for arm, w in W.items():
                    dw = max(abs(a - b) for ra, rb in zip(w, ref) for a, b in zip(ra, rb))
                    if dw != 0:
                        problems.append(f"{ds} s{seed}: max |dW| {arm} vs {next(iter(arms))} = {dw:g}")
    expected = len(datasets) * len(seeds) * len(arms)
    print(f"{name}: {ok}/{expected} runs pass every check; {len(problems)} problem(s)")
    for line in problems:
        print("  " + line)
    return ok == expected and not problems


def check_sigl_extras():
    """The SIGL run's other outputs: 20 cached grids and the graphon check's 20 seeds."""
    import numpy as np
    problems = []
    for seed in range(10, 30):
        p = ROOT / f"results/dd_sigl/sigl_W/dd_s{seed}.npz"
        if not p.exists():
            problems.append(f"grid s{seed}: missing"); continue
        z = np.load(p, allow_pickle=False)
        if z["W"].shape != (64, 64) or not np.isfinite(z["W"]).all() or not (z["W"] >= 0).all() or len(str(z["fingerprint"])) != 64:
            problems.append(f"grid s{seed}: invalid")
    p = ROOT / "results/dd_sigl/graphon_check.json"
    if not p.exists():
        problems.append("graphon check: missing")
    else:
        g = json.load(open(p))["seeds"]
        keys = [f"{f}_{k}" for f in ("sigl", "momentnet") for k in ("em", "fiedler", "cv", "cut_rel")] + ["const"]
        for seed in range(10, 30):
            r = g.get(str(seed))
            if r is None:
                problems.append(f"graphon check s{seed}: missing"); continue
            if not (r.get("n_test", 0) > 0 and all(isinstance(r.get(k), float) and math.isfinite(r[k]) for k in keys)):
                problems.append(f"graphon check s{seed}: incomplete")
    print(f"sigl grids and graphon check: {len(problems)} problem(s)")
    for line in problems:
        print("  " + line)
    return not problems


if __name__ == "__main__":
    names = sys.argv[1:] or ["item4", "more20"]
    results = [check(n) for n in names] + ([check_sigl_extras()] if "sigl" in names else [])
    sys.exit(0 if all(results) else 1)
