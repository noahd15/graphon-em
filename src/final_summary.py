"""Final report: tables for items 1-4 and the table of every decision-rule outcome (PROTOCOL_final.md), from the results
files; midway numbers (results/confirm_*.json, seeds 0-2) next to the new ones where an item reruns a midway comparison.
Writes results/final_summary.md.
  python3 final_summary.py
"""
import json
from pathlib import Path
import numpy as np
from scipy import stats

SRC = Path(__file__).resolve().parent            # src/: the scripts
ROOT = SRC.parent                                  # the repo: results/, writeup/, data/
R = ROOT / "results"
FAMILIES = ["sbm5", "ring", "smooth_decay", "powerlaw"]
out = []


def iv(v, f="+.3f"):
    return f"{v['mean']:{f}} [{v['lo']:{f}}, {v['hi']:{f}}]"


def paired(a, b):
    d = np.asarray(a) - np.asarray(b)
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return dict(mean=float(d.mean()), lo=float(d.mean() - h), hi=float(d.mean() + h))


def midway(family):
    return json.load(open(R / f"confirm_gph_{family}_n300.json"))


decisions = []

# item 1
out.append("## Item 1. Held-out refinement (cut-norm E step after soft EM; 20% of pairs held out; seeds 5-9 x 10 graphs)\n")
out.append("Training worst cut: fresh 256-start ascent, relative to training pairs x density. Held-out error: e over the held-out "
           "pairs. (a) = training worst cut falls (interval of after - before below 0); (b) = held-out error interval above 0; "
           "noise fitting supported = (a) and (b).\n")
out.append("| Family | n | DF | avg deg | Train worst cut, before -> after | after - before | (a) | Held-out error, before -> after | after - before | (b) | Supported | Held-out loglik, after - before |")
out.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
for f in FAMILIES:
    for n in (100, 300, 1000):
        for df in ("0.25", "0.5", "1"):
            p = R / f"final_heldout_{f}_n{n}_df{df}.json"
            if not p.exists():
                out.append(f"| {f} | {n} | {df} | missing |"); continue
            j = json.load(open(p)); t, v = j["tests"], j["verdict"]
            c, h = t["train_cut_fresh"], t["heldout_error"]
            flag = " (below 0)" if v["heldout_error_below_zero"] else ""
            out.append(f"| {f} | {n} | {df} | {j['config']['avg_degree']:.2f} | {c['before']:.4f} -> {c['after']:.4f} | {iv(c, '+.4f')} | "
                       f"{'yes' if v['train_cut_falls'] else 'no'} | {h['before']:.3f} -> {h['after']:.3f} | {iv(h)}{flag} | "
                       f"{'yes' if v['heldout_error_above_zero'] else 'no'} | **{'yes' if v['noise_fitting_supported'] else 'no'}** | "
                       f"{iv(t['heldout_loglik'], '+.4f')} |")
            decisions.append((f"1. Noise fitting, {f} n {n} DF {df}", f"(a) cut falls: {'yes' if v['train_cut_falls'] else 'no'}; "
                              f"(b) held-out error up: {'yes' if v['heldout_error_above_zero'] else 'no'}"
                              + ("; held-out error interval BELOW 0" if v["heldout_error_below_zero"] else ""),
                              "supported" if v["noise_fitting_supported"] else "not supported"))
out.append("\nMidway reference (H2 at n 300, 10% mask, seeds 0-2; e over all pairs): " + "; ".join(
    f"{f} cut - soft {iv(midway(f)['tests']['H2'])}" for f in FAMILIES) + ".\n")

# item 2
out.append("## Item 2. Hard EM protocol: H1 rerun on fresh seeds 5-9 (same rule; midway seeds 0-2 alongside)\n")
out.append("| Family | Soft EM e (new / midway) | Hard EM, selected (new / midway) | Hard EM, Fiedler only | Soft EM, Fiedler only | Best competitor (new) | H1 new | H1 midway | (a) soft - hard, both selected: new / midway | (b) soft selected - soft Fiedler: new / midway | ll_c pick agrees with objective (1) |")
out.append("|---|---|---|---|---|---|---|---|---|---|---|")
h1_all = []
for f in ("sbm5", "ring"):
    p = R / f"final_hardem_gph_{f}_n300.json"
    if not p.exists():
        out.append(f"| {f} | missing |"); continue
    j = json.load(open(p)); t = j["tests"]; m = midway(f)
    e = {k: np.mean([s[k] for s in j["per_seed"]]) for k in j["per_seed"][0]}
    me = {k: [s[k]["e"] for s in m["per_seed"]] for k in m["per_seed"][0]}
    a_mid = paired(me["soft EM"], me["hard EM"]); b_mid = paired(me["soft EM"], me["soft EM from fiedler"])
    holds = t["H1"]["hi"] < 0; h1_all.append(holds)
    out.append(f"| {f} | {e['soft EM']:.3f} / {np.mean(me['soft EM']):.3f} | {e['hard EM']:.3f} / {np.mean(me['hard EM']):.3f} | "
               f"{e['hard EM from fiedler']:.3f} | {e['soft EM from fiedler']:.3f} | {j['best_competitor']} {e[j['best_competitor']]:.3f} | "
               f"**{iv(t['H1'])}** | {iv(m['tests']['H1'])} | {iv(t['soft_sel_minus_hard_sel'])} / {iv(a_mid)} | "
               f"{iv(t['soft_sel_minus_soft_fiedler'])} / {iv(b_mid)} | {j['hard_pick_agreement']}/50 |")
    decisions.append((f"2. H1 (rerun, seeds 5-9), {f}", f"soft - {j['best_competitor']} {iv(t['H1'])}", "holds" if holds else "does not hold"))
if len(h1_all) == 2:
    decisions.append(("2. H1 (rerun), both families", "must hold on sbm5 and ring", "holds" if all(h1_all) else "does not hold"))
out.append("")

# item 3
out.append("## Item 3. Grid sensitivity (n 300, true W, seeds 5-9; descriptive)\n")
out.append("e against the 256-cell P; e_M against W_M at the true positions; truth floor = true positions under W_M. "
           "H1 is soft - best competitor (sbm5, ring); H2 is cut - soft.\n")
out.append("| Family | M | Soft EM e (e_M) | Truth floor e | Best competitor | H1: soft - best | H2: cut - soft | Worst cut soft -> cut (truth) |")
out.append("|---|---|---|---|---|---|---|---|")
trend = {}
for f in FAMILIES:
    excess = {}
    for M in (256, 128, 64, 32, 16):
        p = R / f"final_grid_gph_{f}_n300_M{M}.json"
        if not p.exists():
            out.append(f"| {f} | {M} | missing |"); continue
        j = json.load(open(p)); t = j["tests"]; b = j["best_competitor"]
        e = {k: np.mean([s[k] for s in j["per_seed"]]) for k in j["per_seed"][0]}
        eM = {k: np.mean([s[k] for s in j["per_seed_eM"]]) for k in j["per_seed_eM"][0]}
        excess[M] = t["H2"]["mean"]; c = j["worst_cut"]
        out.append(f"| {f} | {M} | {e['soft EM']:.3f} ({eM['soft EM']:.3f}) | {e['true positions (floor)']:.3f} | {b} {e[b]:.3f} | "
                   f"{iv(t['H1']) if f in ('sbm5', 'ring') else '(' + iv(t['H1']) + ')'} | {iv(t['H2'])} | "
                   f"{c['soft_before']:.4f} -> {c['soft_after']:.4f} ({c['truth']:.4f}) |")
    m = midway(f)
    out.append(f"| {f} | 256, midway (seeds 0-2) | {np.mean([s['soft EM']['e'] for s in m['per_seed']]):.3f} | 0.000 | | "
               f"{iv(m['tests']['H1'])} | {iv(m['tests']['H2'])} | {m['worst_cut']['soft_before']:.4f} -> {m['worst_cut']['soft_after']:.4f} ({m['worst_cut']['truth']:.4f}) |")
    if len(excess) == 5:
        seq = [excess[M] for M in (256, 128, 64, 32, 16)]
        seq_M = [json.load(open(R / f"final_grid_gph_{f}_n300_M{M}.json"))["tests"]["H2_eM"]["mean"] for M in (256, 128, 64, 32, 16)]
        word = lambda q: ("falls monotonically" if all(x >= y for x, y in zip(q, q[1:])) else          # noqa: E731
                          "rises monotonically" if all(x <= y for x, y in zip(q, q[1:])) else "is not monotone")
        decisions.append((f"3. Grid (descriptive; prediction: excess shrinks as M decreases), {f}",
                          "cut - soft at M 256..16, e: " + ", ".join(f"{x:+.3f}" for x in seq) + "; e_M: " + ", ".join(f"{x:+.3f}" for x in seq_M),
                          f"as M decreases the excess {word(seq)} (e), {word(seq_M)} (e_M)"))
out.append("")

# item 4
rep = R / "final_h3/report.json"
if rep.exists():
    r = json.load(open(rep)); c = r["compare"]
    out.append("## Item 4. H3 confirmatory (PARAS at e9b9eab; seeds 5-9; fresh split per seed; every graph relabelled)\n")
    out.append("| Arm against fiedler | " + " | ".join(r["datasets"]) + " | Pooled (25) |")
    out.append("|---|" + "---|" * (len(r["datasets"]) + 1))
    for arm in ("em_rank", "em_map", "em_jitter"):
        out.append(f"| {arm} | " + " | ".join(f"{iv(c[arm]['datasets'][d], '+.2f')}, {c[arm]['datasets'][d]['favour']}/{c[arm]['datasets'][d]['n']}"
                                         for d in r["datasets"]) + f" | **{iv(c[arm]['pooled'], '+.2f')}**, {c[arm]['pooled']['favour']}/{c[arm]['pooled']['n']} |")
    out.append("\nTraining graphs placed from the degree start, this run (relabelled) | midway run (unrelabelled, seeds 0-4):\n")
    out.append("| Dataset | fiedler | em_rank | em_map | em_jitter | midway em_rank | midway em_map |")
    out.append("|---|---|---|---|---|---|---|")
    for d, v in r["degree_starts"].items():
        f, mw = v["final"], v["midway"]
        out.append(f"| {d} | " + " | ".join(f"{f[a][0]}/{f[a][1]}" for a in ("fiedler", "em_rank", "em_map", "em_jitter"))
                   + f" | {mw['em_rank'][0]}/{mw['em_rank'][1]} | {mw['em_map'][0]}/{mw['em_map'][1]} |")
    v = r["verdict"]; p = {a: c[a]["pooled"] for a in c}
    bad = [d for d, x in c["em_rank"]["datasets"].items() if x["lo"] > 0]
    decisions.append(("4. H3 primary: even-spaced EM order vs Fiedler", f"pooled {iv(p['em_rank'], '+.2f')}; datasets above 0: {bad or 'none'}",
                      "wins" if v["even_spaced_order_wins"] else "does not win"))
    decisions.append(("4. Crowding", f"em_jitter pooled {iv(p['em_jitter'], '+.2f')}; em_map pooled {iv(p['em_map'], '+.2f')}",
                      "supported" if v["crowding_supported"] else "not supported"))
    out.append("")

out.append("## Every decision-rule outcome\n")
out.append("| Test | Evidence | Outcome |")
out.append("|---|---|---|")
for test, ev, outcome in decisions:
    out.append(f"| {test} | {ev} | **{outcome}** |")
text = "\n".join(out) + "\n"
(R / "final_summary.md").write_text(text)
print(text)
