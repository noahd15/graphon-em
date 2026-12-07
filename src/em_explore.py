"""Exploration arms on top of em_positions.py (10-12), asking whether soft EM's misses are optimization or objective:
  starts     Fiedler (em_positions.py), degree, angular (angle of the 2nd and 3rd eigenvectors of D^-1/2 A D^-1/2: a ring's
             Fiedler vector is cos(2 pi t), which folds the ring; the angle does not), truth (diagnostic: an EM that drifts
             away from the truth has an objective problem, one that stays has an optimization problem, proposal section 5),
             and uniform (no ordering at all) under annealing
  annealing  the E step's softmax at inverse temperature beta ramped from BETA0 to 1 over the first 70% of the passes
  seeds      SEEDS hold-out masks (and hard-EM / ascent randomness); intervals are 95% over the test graphs of each seed
  learned W  (LEARN=1) EM rounds from each start on the training graphs, scored like em_positions.py; the start is also
             chosen by the training log-likelihood after round 0 (no truth used), the selection rule a method could ship
em_positions.py is executed up to its arms (its helpers, constants and setup are reused verbatim), so nothing there changes.
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 PYTHONPATH=. python3 em_explore.py gph_ring_n300
"""
import json, os, sys, time
from pathlib import Path
import networkx as nx
import numpy as np
import scipy.sparse as sp
import torch

SRC = Path(__file__).resolve().parent            # src/: the scripts
ROOT = SRC.parent                                  # the repo: results/, writeup/, data/
dataset = sys.argv[1] if len(sys.argv) > 1 else "gph_ring_n300"
SEEDS, LEARN, ROUNDS = int(os.environ.get("SEEDS", 3)), os.environ.get("LEARN", "0") == "1", int(os.environ.get("ROUNDS", 8))
BETA0, ANNEAL_ITERS = float(os.environ.get("BETA0", 0.1)), int(os.environ.get("ANNEAL_ITERS", 80))
lib = (SRC / "em_positions.py").read_text().split('\nprint("true W fixed")')[0]
sys.argv = [str(SRC / "em_positions.py"), dataset]
ns = {"__name__": "em_positions_lib", "__file__": str(SRC / "em_positions.py")}
exec(compile(lib, str(SRC / "em_positions.py"), "exec"), ns)
sys.argv = [str(SRC / "em_explore.py"), dataset]
M, ITERS, DAMP = ns["M"], ns["ITERS"], ns["DAMP"]
cand, even, soft_init, logs, soft_e_step, hard_e_step, m_step, prepare, score = (ns[k] for k in
    "cand even soft_init logs soft_e_step hard_e_step m_step prepare score".split())
W_true, density, family, uniform, test, train, sg = (ns[k] for k in "W_true density family uniform test train sg".split())
degree_rank, fiedler_rank = ns["degree_rank"], ns["fiedler_rank"]
L = ROOT / "results"


def angular_rank(g):
    n = g.number_of_nodes()
    A = nx.to_scipy_sparse_array(g, nodelist=range(n), format="csr").astype(np.float64)
    d = np.asarray(A.sum(1)).ravel(); d[d == 0] = 1
    N = (sp.diags(1 / np.sqrt(d)) @ A @ sp.diags(1 / np.sqrt(d))).toarray()
    vals, vecs = np.linalg.eigh(N)
    idx = np.argsort(vals)[::-1]
    ang = np.arctan2(vecs[:, idx[2]], vecs[:, idx[1]])
    rank = np.empty(n, dtype=np.int64); rank[np.argsort(ang)] = np.arange(n)
    return rank


def soft_e_step_anneal(A, obs, r, W, log_pi, iters=ANNEAL_ITERS, beta0=BETA0):
    log_on, log_off = logs(W)
    for k in range(iters):
        beta = beta0 + (1 - beta0) * min(1.0, k / (0.7 * iters))
        S = (A @ r) @ (log_on - log_off).T + (obs @ r) @ log_off.T + log_pi[None, :]
        r = DAMP * r + (1 - DAMP) * torch.softmax(beta * S, 1)
    return r


STARTS = dict(fiedler=lambda t: even(fiedler_rank(t["g_obs"]), t["n"]), degree=lambda t: even(degree_rank(t["g_obs"]), t["n"]),
              angular=lambda t: even(angular_rank(t["g_obs"]), t["n"]), truth=lambda t: t["tru"])
ARMS = [("degree rank", "degree", "none"), ("Fiedler rank", "fiedler", "none"), ("angular rank", "angular", "none"),
        ("soft EM from Fiedler", "fiedler", "soft"), ("soft EM from degree", "degree", "soft"), ("soft EM from angular", "angular", "soft"),
        ("soft EM from truth", "truth", "soft"), ("soft EM from Fiedler, 200 passes", "fiedler", "soft200"),
        ("annealed soft EM from Fiedler", "fiedler", "anneal"), ("annealed soft EM from angular", "angular", "anneal"),
        ("annealed soft EM from uniform", "uniform", "anneal"), ("hard EM from angular", "angular", "hard"),
        ("soft EM from Fiedler, posterior mean", "fiedler", "soft_mean"), ("soft EM from degree, posterior mean", "degree", "soft_mean"),
        ("annealed soft EM from Fiedler, posterior mean", "fiedler", "anneal_mean")]
ARMS3 = [("annealed soft EM from Fiedler, re-spread", "fiedler", "anneal_respread"), ("annealed soft EM from degree, re-spread", "degree", "anneal_respread"),
         ("annealed soft EM from angular, re-spread", "angular", "anneal_respread")]
if os.environ.get("ARMS2") == "1":    # follow-up only
    ARMS = ARMS[-3:]
if os.environ.get("ARMS3") == "1":
    ARMS = ARMS3


def run_arm(tests_, W, log_pi, start, method):
    rows = []
    for t in tests_:
        A, obs, n = t["A"], t["obs"], t["n"]
        r0 = torch.full((n, M), 1 / M) if start == "uniform" else soft_init(STARTS[start](t))
        if method == "none":
            u = STARTS[start](t)
        elif method == "soft":
            u = cand[soft_e_step(A, obs, r0, W, log_pi).argmax(1)]
        elif method == "soft200":
            u = cand[soft_e_step(A, obs, r0, W, log_pi, iters=200).argmax(1)]
        elif method == "anneal":
            u = cand[soft_e_step_anneal(A, obs, r0, W, log_pi).argmax(1)]
        elif method == "hard":
            u = hard_e_step(A, obs, STARTS[start](t).clone(), W, log_pi)
        elif method == "soft_mean":      # posterior mean instead of the MAP cell (meaningless under the ring's cyclic symmetry)
            u = soft_e_step(A, obs, r0, W, log_pi) @ cand
        elif method == "anneal_mean":
            u = soft_e_step_anneal(A, obs, r0, W, log_pi) @ cand
        elif method == "anneal_respread":   # posterior means re-spread evenly by rank: the even-spacing prior a rank start has for free
            m = soft_e_step_anneal(A, obs, r0, W, log_pi) @ cand
            rank = torch.empty(n, dtype=torch.long); rank[m.argsort()] = torch.arange(n); u = even(rank, n)
        rows.append(score(t, u, W))
    return np.array(rows)


def ci(x):
    x = np.asarray(x); return 1.96 * x.std(ddof=1) / np.sqrt(len(x))


def report(name, per_seed, out, extra=""):
    pe = np.concatenate([r[:, 0] for r in per_seed]); rc = np.concatenate([r[:, 1] for r in per_seed]); mb = np.concatenate([r[:, 2] for r in per_seed])
    seed_means = [float(r[:, 0].mean()) for r in per_seed]
    print(f"  {name:36s} pair error {pe.mean():.3f} ± {ci(pe):.3f}  (seeds {' '.join(f'{m:.3f}' for m in seed_means)})"
          f"   rank corr {rc.mean():.3f}   masked bits/edge {mb.mean():6.3f}{extra}   [{time.time() - t0:.0f} s]", flush=True)
    out[name] = dict(pair_error=float(pe.mean()), pair_error_ci95=float(ci(pe)), pair_error_seeds=seed_means, rank_corr=float(rc.mean()),
                     masked_bits=float(mb.mean()), per_graph_pair_error=pe.tolist())


t0, out = time.time(), {}
tests_by_seed = []
for seed in range(SEEDS):
    gen = torch.Generator().manual_seed(seed)
    tests_by_seed.append([dict(A=A, obs=obs, **extra) for A, obs, extra in (prepare(g, gen, True) for g in test)])
print(f"{dataset}: {len(test)} test graphs, {SEEDS} hold-out seeds; true W {family}, density {density:.4f}; anneal beta0 {BETA0} over {ANNEAL_ITERS} passes", flush=True)
print("true W fixed")
for name, start, method in ARMS:
    per_seed = []
    for seed, tests_ in enumerate(tests_by_seed):
        torch.manual_seed(seed)
        per_seed.append(run_arm(tests_, W_true, uniform, start, method))
    report(name, per_seed, out)

if LEARN:
    print(f"W learned from the {len(train)} training graphs, {ROUNDS} rounds, one run per start (the truth is never used)", flush=True)
    log_on_t, log_off_t = logs(W_true)

    def train_loglik(graphs, rs, W):
        log_on, log_off = logs(W); ll, pairs = 0.0, 0.0
        for (A, obs, _), r in zip(graphs, rs):
            a = r.argmax(1); ll += float((A * log_on[a][:, a]).sum() + ((obs - A) * log_off[a][:, a]).sum()) / 2; pairs += float(obs.sum()) / 2
        return ll / pairs / np.log(2)

    learned = {}
    ANNEAL_EM = os.environ.get("ANNEAL_EM", "0") == "1"
    e_step_train = soft_e_step_anneal if ANNEAL_EM else soft_e_step
    for start in os.environ.get("STARTS", "fiedler,degree,angular").split(","):
        graphs = [prepare(g, torch.Generator().manual_seed(0), False)[:2] + (STARTS[start](dict(g_obs=g, n=g.number_of_nodes())),) for g in train]
        ns["graphs"] = graphs
        rs = [soft_init(u0) for *_, u0 in graphs]
        W, log_pi = m_step(graphs, rs, torch.full((M, M), density), False)
        ll0 = train_loglik(graphs, rs, W)
        for r_ in range(1, ROUNDS + 1):
            rs = [e_step_train(A, obs, r, W, log_pi) for (A, obs, _), r in zip(graphs, rs)]
            W, log_pi = m_step(graphs, rs, W, False)
        ll = train_loglik(graphs, rs, W)
        rec = sg.recovery_error(W, family); spec = sg.spectral_recovery_error(W, family)
        per_seed = [run_arm(tests_, W, log_pi, start, "anneal" if ANNEAL_EM else "soft") for tests_ in tests_by_seed]
        cut = ns["cut_report"](W, rs, f"from {start}", [torch.as_tensor(g.graph["t"], dtype=torch.float32) for g in train])
        report(f"{'annealed ' if ANNEAL_EM else ''}soft EM, learned W from {start}", per_seed, out,
               extra=f"   train bits/pair round0 {-ll0:.4f} -> {-ll:.4f}; W recovery deg {('n/a' if rec is None else f'{rec:.3f}')} spec {spec:.4f}")
        learned[start] = dict(loglik_round0=ll0, loglik=ll, recovery_degree_sorted=rec, recovery_spectral=spec, cut=cut)
        out[f"{'annealed ' if ANNEAL_EM else ''}soft EM, learned W from {start}"].update(learned[start])
    pick = max(learned, key=lambda s: learned[s]["loglik_round0"])
    pick_final = max(learned, key=lambda s: learned[s]["loglik"])
    print(f"  start chosen by training likelihood: after round 0 -> {pick}, after round {ROUNDS} -> {pick_final}", flush=True)
    out["start_by_likelihood"] = dict(round0=pick, final=pick_final)

json.dump(dict(scores=out, config=dict(dataset=dataset, seeds=SEEDS, learn=LEARN, rounds=ROUNDS, beta0=BETA0, anneal_iters=ANNEAL_ITERS, M=M, iters=ITERS)),
          open(L / f"em_explore_{dataset}{os.environ.get('TAG', '')}.json", "w"), indent=1)
