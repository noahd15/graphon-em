"""e for em_positions.py's arms at the true W, the numbers slide 10 and proposal.tex (Scientific reasoning) quote. Same test
graphs, masks, starts and torch stream as em_positions.py's run, so its pair error is printed alongside and reproduces
results/_em_positions_<dataset>.log:
  e        the proposal's score, ||P_hat - P||_F / ||P||_F over i != j pooled over the 16 test graphs (confirm.py's
           convention: soft EM's R as is, point positions as bilinear weights on the two bracketing cells)
  arms     degree rank, Fiedler rank (spectral), hard EM and soft EM from Fiedler; soft EM also by its MAP cell (the
           readout pair error scores); hard EM also over 8 torch seeds (its random quarters are the only randomness)
  FIX=0    replays the pre-fix labels (identity permutation; amendment 2026-11-01) for the leak's before/after
  ./run.sh e_prelim.py gph_sbm5_n300 gph_ring_n300 gph_powerlaw_n300      -> results/e_prelim{_prefix}.json
"""
import json, os, sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
FIX = os.environ.get("FIX", "1") == "1"
DATASETS = sys.argv[1:] or ["gph_sbm5_n300", "gph_ring_n300", "gph_powerlaw_n300"]
HARD_SEEDS = 8


class Identity:
    """Stands in for em_positions.py's relabel_rng under FIX=0: every permutation is the identity."""
    def permutation(self, n):
        return np.arange(n)


out = {}
for dataset in DATASETS:
    sys.argv = [str(ROOT / "em_positions.py"), dataset]
    lib = (ROOT / "em_positions.py").read_text().split('\nprint("true W fixed")')[0]
    if not FIX:
        lib = lib.replace("relabel_rng = np.random.default_rng(0)", "relabel_rng = Identity()")
    ns = {"__name__": "em_positions_lib", "__file__": str(ROOT / "em_positions.py"), "Identity": Identity}
    exec(compile(lib, str(ROOT / "em_positions.py"), "exec"), ns)
    tests, W, uniform, M, cand = (ns[k] for k in "tests W_true uniform M cand".split())
    even, fiedler_rank, degree_rank, hard_e_step, soft_e_step, soft_init, score, eval_graphon_pairs = (ns[k] for k in
        "even fiedler_rank degree_rank hard_e_step soft_e_step soft_init score eval_graphon_pairs".split())

    def onehot(u):
        """confirm.py's R of point positions: bilinear weights on the two bracketing cells."""
        x = (u * (M - 1)).clamp(0, M - 1 - 1e-4); lo = x.floor().long(); fr = x - lo
        R = torch.zeros(len(u), M); R[torch.arange(len(u)), lo] = 1 - fr; R[torch.arange(len(u)), (lo + 1).clamp(max=M - 1)] += fr
        return R

    def e(Rs):
        err = ref = 0.0
        for t, R in zip(tests, Rs):
            P = eval_graphon_pairs(t["tru"][:, None], t["tru"][None, :], W); off = ~torch.eye(t["n"], dtype=torch.bool)
            err += float(((R @ W @ R.T - P)[off].double() ** 2).sum()); ref += float((P[off].double() ** 2).sum())
        return float(np.sqrt(err / ref))

    def pair_error(us):
        return float(np.mean([score(t, u, W)[0] for t, u in zip(tests, us)]))

    # em_positions.py's arm order, so hard EM draws the same torch stream as its run
    u_fiedler = [even(fiedler_rank(t["g_obs"]), t["n"]) for t in tests]
    u_degree = [even(degree_rank(t["g_obs"]), t["n"]) for t in tests]
    u_hard = [hard_e_step(t["A"], t["obs"], u.clone(), W, uniform) for t, u in zip(tests, u_fiedler)]
    rs = [soft_e_step(t["A"], t["obs"], soft_init(u), W, uniform) for t, u in zip(tests, u_fiedler)]
    u_soft = [cand[r.argmax(1)] for r in rs]
    print(f"{dataset} ({'fixed' if FIX else 'pre-fix'} labels), W true", flush=True)
    res = {}
    for name, Rs, us in (("degree rank", [onehot(u) for u in u_degree], u_degree), ("Fiedler rank", [onehot(u) for u in u_fiedler], u_fiedler),
                         ("hard EM", [onehot(u) for u in u_hard], u_hard), ("soft EM", rs, u_soft),
                         ("soft EM, MAP cell", [onehot(u) for u in u_soft], u_soft)):
        res[name] = dict(e=e(Rs), pair_error=pair_error(us))
        print(f"  {name:20s} e {res[name]['e']:.3f}   pair error {res[name]['pair_error']:.3f}", flush=True)
    hs = []
    for s in range(HARD_SEEDS):
        torch.manual_seed(s)
        hs.append(e([onehot(hard_e_step(t["A"], t["obs"], u.clone(), W, uniform)) for t, u in zip(tests, u_fiedler)]))
    res["hard EM, seeds"] = dict(e=hs, mean=float(np.mean(hs)), sd=float(np.std(hs, ddof=1)))
    print(f"  hard EM over {HARD_SEEDS} seeds  e {np.mean(hs):.3f} sd {np.std(hs, ddof=1):.3f} [{min(hs):.3f}, {max(hs):.3f}]", flush=True)
    out[dataset] = res

json.dump(dict(scores=out, config=dict(fix=FIX, hard_seeds=HARD_SEEDS)),
          open(ROOT / "results" / f"e_prelim{'' if FIX else '_prefix'}.json", "w"), indent=1)
