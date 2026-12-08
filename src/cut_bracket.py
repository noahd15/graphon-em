"""Certified bracket on em_positions.py's 'worst cut, graph vs W' readout: the search value (cut_value: worst_cut, 16
starts, 30 iterations) is a lower bound; cut_sdp.sdp_cut_upper is a certified upper bound; hyperplane rounding of the SDP
solution plus the same cleanup is a second lower bound. Same normalisation as cut_value (observed pairs x density).
True W, M = 256, the 16 test graphs of each family, the arms of the earlier audit:
  true        one-hot at the true cell (em_positions.py line 229)
  permuted    the true one-hot rows under a random node permutation (5 per graph, bounds averaged per graph)
  EM one-hot  soft EM (Fiedler start, true W) argmax
  EM soft     soft EM's R
Certified separation (the summary): arm a is certifiably below arm b on a graph when a's SDP upper bound is below b's best
lower bound (max of search and rounding); for the permuted arm this must hold for each of its PERMS permutations
separately (the largest upper / the smallest lower), not only for their average. Pairs: EM one-hot vs true, EM soft vs
true, true vs permuted, each in both directions; a pair is separated in a family when one direction holds on all 16 graphs.
No existing result is changed; nothing here is used in any optimisation.
  ./run.sh cut_bracket.py          -> results/cut_bracket.json, the table on stdout
"""
import json, sys, time
from pathlib import Path
import numpy as np, torch

SRC = Path(__file__).resolve().parent            # src/: the scripts
ROOT = SRC.parent                                  # the repo: results/, writeup/, data/
sys.path.insert(0, str(SRC))
from cut_sdp import round_sdp, sdp_solve

FAMILIES = ["gph_sbm5_n300", "gph_ring_n300", "gph_smooth_decay_n300", "gph_powerlaw_n300"]
ARMS = ["true", "permuted", "EM one-hot", "EM soft"]
PERMS = 5
PAIRS = [("EM one-hot", "true"), ("EM soft", "true"), ("true", "permuted")]
out, times = {}, []


def below(rows, a, b):
    """Per graph: b's smallest best lower bound minus a's largest upper bound (> 0: a certifiably below b)."""
    return np.array([min(max(s, r) for s, r in zip(rw[b]["search_each"], rw[b]["rounding_each"])) - max(rw[a]["upper_each"]) for rw in rows])


def separation(rows):
    sep = {}
    for a, b in PAIRS:
        ab, ba = below(rows, a, b), below(rows, b, a)
        n = len(rows)
        verdict = (f"{a} < {b} certified on every graph" if (ab > 0).all() else f"{b} < {a} certified on every graph" if (ba > 0).all()
                   else "not certified")
        sep[f"{a} vs {b}"] = dict(verdict=verdict, graphs=n, a_below_b=int((ab > 0).sum()), b_below_a=int((ba > 0).sum()),
                                  margin_a_below_b=dict(min=float(ab.min()), max=float(ab.max())),
                                  margin_b_below_a=dict(min=float(ba.min()), max=float(ba.max())))
    return sep
for dataset in FAMILIES:
    sys.argv = [str(SRC / "em_positions.py"), dataset]
    lib = (SRC / "em_positions.py").read_text().split('\nprint("true W fixed")')[0]
    ns = {"__name__": "em_positions_lib", "__file__": str(SRC / "em_positions.py")}
    exec(compile(lib, str(SRC / "em_positions.py"), "exec"), ns)
    tests, W, uniform, M, density = (ns[k] for k in "tests W_true uniform M density".split())
    cut_matrix, cut_value, worst_cut, CUT_STARTS = (ns[k] for k in "cut_matrix cut_value worst_cut CUT_STARTS".split())
    soft_e_step, soft_init, even, fiedler_rank = (ns[k] for k in "soft_e_step soft_init even fiedler_rank".split())
    assert M == 256, M
    rng = np.random.default_rng(0)
    rows = []
    for gi, t in enumerate(tests):
        A, obs, n = t["A"], t["obs"], t["n"]
        scale = float(obs.sum()) * density
        onehot = lambda cells: torch.zeros(n, M).index_put_((torch.arange(n), cells), torch.ones(n))
        r = soft_e_step(A, obs, soft_init(even(fiedler_rank(t["g_obs"]), n)), W, uniform)
        Rt = onehot((t["tru"] * M).long().clamp(max=M - 1))
        perms = [torch.as_tensor(rng.permutation(n)) for _ in range(PERMS)]
        Rs = {"true": [Rt], "permuted": [Rt[p] for p in perms], "EM one-hot": [onehot(r.argmax(1))], "EM soft": [r]}
        row = {}
        for arm, Rl in Rs.items():
            vals = []
            for R in Rl:
                U = cut_matrix(A, obs, R, W).double().numpy()
                lo = worst_cut(U, starts=CUT_STARTS, iters=30)[2] / scale
                s = sdp_solve(U)
                rd = round_sdp(U, s["U"], s["V"])[2] / scale
                times.append(s["seconds"])
                vals.append((lo, rd, s["upper"] / scale, s["gap"], s["iters"]))
            if arm == "true":
                assert abs(vals[0][0] - cut_value(A, obs, Rt, W)) < 1e-12, "search value differs from cut_value"
            row[arm] = dict(zip(["search", "rounding", "upper", "gap", "iters"], [float(np.mean(v)) for v in zip(*vals)]))
            row[arm].update(search_each=[v[0] for v in vals], rounding_each=[v[1] for v in vals], upper_each=[v[2] for v in vals])
        rows.append(row)
        print(dataset, gi, "  ".join(f"{a}: [{v['search']:.4f} | {v['rounding']:.4f}, {v['upper']:.4f}]" for a, v in row.items()), flush=True)
    res = {}
    for arm in ARMS:
        get = lambda k: np.array([rw[arm][k] for rw in rows])
        lo, rd, up = get("search"), get("rounding"), get("upper")
        res[arm] = dict(search=(lo.mean(), lo.std(ddof=1)), rounding=(rd.mean(), rd.std(ddof=1)), upper=(up.mean(), up.std(ddof=1)),
                        ratio=((up / lo).mean(), (up / lo).std(ddof=1)), ratio_best=((up / np.maximum(lo, rd)).mean(), (up / np.maximum(lo, rd)).std(ddof=1)),
                        rounding_beats_search=int((rd > lo * (1 + 1e-9)).sum()), rounding_minus_search_max=float((rd - lo).max()),
                        max_gap=float(get("gap").max()), max_iters=int(get("iters").max()))
    best_lo_true = np.array([max(rw["true"]["search"], rw["true"]["rounding"]) for rw in rows])
    for arm in ("EM one-hot", "EM soft"):
        up = np.array([rw[arm]["upper"] for rw in rows])
        res[f"certified: {arm} upper < true lower"] = int((up < best_lo_true).sum())
        res[f"{arm} upper (mean) < true lower (mean)"] = bool(up.mean() < best_lo_true.mean())
    res["certified separation"] = separation(rows)
    out[dataset] = dict(summary=res, per_graph=rows)
    print(dataset, json.dumps(res), flush=True)

print(f"\nSDP per matrix at M = 256 (N = {2 * 257}): median {np.median(times):.2f} s, max {np.max(times):.2f} s over {len(times)} matrices")
print("bounds relative to observed pairs x density, mean (sd) over the 16 test graphs; ratio = upper / search lower, per graph")
for dataset in FAMILIES:
    s = out[dataset]["summary"]
    print(dataset)
    for arm in ARMS:
        a = s[arm]
        print(f"  {arm:11s} search {a['search'][0]:.4f} ({a['search'][1]:.4f})  rounding {a['rounding'][0]:.4f} ({a['rounding'][1]:.4f})  "
              f"SDP upper {a['upper'][0]:.4f} ({a['upper'][1]:.4f})  ratio {a['ratio'][0]:.3f} ({a['ratio'][1]:.3f})  "
              f"[rounding > search on {a['rounding_beats_search']}/16; max gap {a['max_gap']:.0e}]")
    for arm in ("EM one-hot", "EM soft"):
        print(f"  certified {arm} < truth (upper below the truth's best lower bound) on {s[f'certified: {arm} upper < true lower']}/16 graphs")
print("\ncertified separation (one arm's SDP upper bound below the other's best lower bound; permuted: every permutation)")
summary = {}
for a, b in PAIRS:
    print(f"  {a} vs {b}:")
    for dataset in FAMILIES:
        v = out[dataset]["summary"]["certified separation"][f"{a} vs {b}"]
        summary.setdefault(f"{a} vs {b}", {})[dataset] = v["verdict"]
        print(f"    {dataset:22s} {v['verdict']:45s} ({a} below on {v['a_below_b']}/{v['graphs']}, {b} below on {v['b_below_a']}/{v['graphs']}; "
              f"worst margin {max(v['margin_a_below_b']['min'], v['margin_b_below_a']['min']):+.4f})")
json.dump(dict(certified_separation=summary, results=out, seconds=dict(median=float(np.median(times)), max=float(np.max(times)), n=len(times))),
          open(ROOT / "results/cut_bracket.json", "w"), indent=1, default=float)
