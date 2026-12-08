"""DD with a SIGL graphon (PROTOCOL_dd_sigl.md): does each fitted graphon describe DD, and how far is it from constant?
For seeds 10-29, the grid PARAS actually used (W_hat in the fiedler run's JSON: after the Fiedler sort and the density
rescale) under SIGL (results/dd_sigl/) and under momentnet (results/final_h3_more/), scored on the seed's DD test graphs,
which neither fit saw.
  held-out pairs   on each test graph 20% of the pairs i < j are hidden (rng seeded by seed and graph index). Everything is
                   fitted on the observed 80% and scored on the hidden 20%:
                   - p = density of the observed pairs; each graphon is rescaled to it, min(1, W p / mean W), so that the
                     score is about structure, not density; the constant graphon is p
                   - placement: downstream_paras.py's soft EM (same SIGMA0, ITERS, DAMP, P_MAX, three starts) with the
                     hidden pairs left out of the mean-field sums; the starts' ranks are computed on the observed graph
                     (hidden edges removed); the start is kept by log-likelihood on the observed pairs; MAP cells
                   - also the Fiedler placement of the observed graph (even spacing)
                   - score: mean log-likelihood per hidden pair
  per seed         the mean over test graphs
  distance from constant   std(W) / mean(W), and the cut norm of W / mean(W) - 1 (cutnorm.py's fine ascent)
  CUDA_VISIBLE_DEVICES=0 python src/dd_sigl_graphon_check.py       (writes results/dd_sigl/graphon_check.json)
  SMOKE=1: code path only (seed 5, item 4's momentnet grid in both slots, 3 test graphs, nothing written)
"""
import json, os, sys, time
from pathlib import Path

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
sys.path.insert(0, str(SRC))
os.environ.setdefault("ARM", "em_map"); os.environ.setdefault("SEED", "10")
os.environ["SPLIT"] = str(ROOT / "results/final_h3_more/splits/dd_split3_s10.pkl")   # downstream_paras.py's prefix checks it
lib = (SRC / "downstream_paras.py").read_text().split("\ndiagnostics = []")[0]
dp = {"__name__": "downstream_lib", "__file__": str(SRC / "downstream_paras.py")}
sys.argv = [str(SRC / "downstream_paras.py"), "dd"]
exec(compile(lib, str(SRC / "downstream_paras.py"), "exec"), dp)
np, torch, nx = dp["np"], dp["torch"], dp["nx"]
latent_positions, adjacency = dp["latent_positions"], dp["adjacency"]
RANKS = (("fiedler", dp["fiedler_rank"]), ("degree", dp["degree_rank"]), ("angular", dp["angular_rank"]))
SIGMA0, ITERS, DAMP, P_MAX = dp["SIGMA0"], dp["ITERS"], dp["DAMP"], dp["P_MAX"]
from paras.data import load_split                  # noqa: E402
from cutnorm import ascent                         # noqa: E402

HOLD = 0.2
SMOKE = bool(os.environ.get("SMOKE"))
SEEDS = [5] if SMOKE else list(range(10, 30))
GRIDS = {"sigl": (ROOT / "results/dd_sigl", "_fin_sigl"), "momentnet": (ROOT / "results/final_h3_more", "_fin")}
if SMOKE:
    GRIDS = {k: (ROOT / "results/final_h3", "_fin") for k in GRIDS}
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def pair_ll(A, cells, log_on, log_off, M):
    """Mean log-likelihood per pair over the pairs i < j where M is 1."""
    L = torch.where(A > 0, log_on[cells][:, cells], log_off[cells][:, cells])
    return float((L * M).sum() / M.sum())


def em_masked(g_obs, A, M, W):
    """downstream_paras.py's em_fit with the hidden pairs (M = 0) left out; returns MAP cells and log on / off."""
    R, n = W.size(0), A.size(0)
    cand = torch.linspace(0, 1, R, device=device)
    Wp = W.to(device).float().clamp(1e-12, P_MAX)
    log_on, log_off = torch.log(Wp), torch.log1p(-Wp)
    A_obs = A * M
    best = None
    for start, rank_fn in RANKS:
        u0 = (torch.as_tensor(rank_fn(g_obs), device=device).float() + 0.5) / n
        r = torch.exp(-((cand[None, :] - u0[:, None]) ** 2) / (2 * SIGMA0 ** 2)); r = r / r.sum(1, keepdim=True)
        for _ in range(ITERS):
            S = (A_obs @ r) @ (log_on - log_off).T + (M @ r) @ log_off.T
            r = DAMP * r + (1 - DAMP) * torch.softmax(S, 1)
        a = r.argmax(1)
        ll = pair_ll(A, a, log_on, log_off, M)
        if best is None or ll > best[0]:
            best = (ll, start, a)
    return best[2], best[1], log_on, log_off


out = dict(seeds={}, hold=HOLD)
for seed in SEEDS:
    Ws = {}
    for fit, (d, suf) in GRIDS.items():
        p = d / f"dd_graphon_L2_global_momentnet_k4_draw_fiedler_s{seed}{suf}.json"
        if p.exists():
            Ws[fit] = torch.tensor(json.load(open(p))["W_hat"], dtype=torch.float32)
    if len(Ws) < 2:
        print(f"seed {seed}: missing {set(GRIDS) - set(Ws)}, skipped", flush=True); continue
    _, test = load_split("dd", str(ROOT / f"results/{'final_h3' if SMOKE else 'final_h3_more'}/splits/dd_split3_s{seed}.pkl"), 0, seed)
    test = [g for g in test if g.number_of_nodes() >= 3 and g.number_of_edges() > 0][:3 if SMOKE else None]
    t0, rows = time.time(), []
    for k, g in enumerate(test):
        n = g.number_of_nodes()
        A = adjacency(g, device)
        rng = np.random.default_rng([seed, k])
        iu = np.triu_indices(n, 1)
        hide = rng.random(len(iu[0])) < HOLD
        H = torch.zeros(n, n, device=device)
        H[iu[0][hide], iu[1][hide]] = 1; H = H + H.T                     # hidden pairs
        M = (1 - torch.eye(n, device=device)) - H                         # observed pairs
        if H.sum() == 0 or (A * M).sum() == 0:
            continue
        g_obs = nx.from_numpy_array((A * M).cpu().numpy())                # the graph without its hidden edges
        p = float((A * M).sum() / M.sum())
        hidden_on = float((A * H).sum() / H.sum())
        row = dict(n=n, const=float(hidden_on * np.log(p) + (1 - hidden_on) * np.log1p(-p)))
        R = next(iter(Ws.values())).size(0)
        fied = latent_positions(n, R, device)[torch.as_tensor(dp["fiedler_rank"](g_obs), device=device)]
        for fit, W in Ws.items():
            Wg = (W * p / W.mean()).clamp(0, 1)
            a, start, log_on, log_off = em_masked(g_obs, A, M, Wg)
            row[f"{fit}_em"] = pair_ll(A, a, log_on, log_off, H)
            row[f"{fit}_fiedler"] = pair_ll(A, (fied * (R - 1)).round().long(), log_on, log_off, H)
            row[f"{fit}_start"] = start
        rows.append(row)
    s = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "n" and not k.endswith("_start")}
    for fit, W in Ws.items():
        W = W.double().numpy(); U = W / W.mean() - 1
        s[f"{fit}_cv"] = float(W.std() / W.mean()); s[f"{fit}_cut_rel"] = float(ascent(U))
        s[f"{fit}_starts"] = {st: sum(r[f"{fit}_start"] == st for r in rows) for st, _ in RANKS}
    s["n_test"] = len(rows)
    out["seeds"][seed] = s
    print(f"seed {seed}: {len(rows)} test graphs in {time.time() - t0:.0f}s  held-out ll/pair EM sigl {s['sigl_em']:.4f} "
          f"momentnet {s['momentnet_em']:.4f}  fiedler sigl {s['sigl_fiedler']:.4f} momentnet {s['momentnet_fiedler']:.4f}  "
          f"const {s['const']:.4f}  cv sigl {s['sigl_cv']:.3f} momentnet {s['momentnet_cv']:.3f}  cut/mean sigl "
          f"{s['sigl_cut_rel']:.3f} momentnet {s['momentnet_cut_rel']:.3f}", flush=True)
    if not SMOKE:
        json.dump(out, open(ROOT / "results/dd_sigl/graphon_check.json", "w"), indent=1)
