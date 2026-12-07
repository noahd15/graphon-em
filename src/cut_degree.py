"""Degree sweep of the certified cut-norm bracket (cut_bracket.py): is the graph-vs-W cut norm uninformative at our sizes
because of n or because of the average degree? The sampling noise of A - P in the cut norm, relative to observed pairs x
density, should scale like 1/sqrt(average degree) whatever n is (||A - P||_{inf->1} <= n ||A - P||_op ~ n sqrt(n p)),
while the structural signal (truth vs a random relabelling) is a fixed property of the graphon. New file; no existing
result is changed and nothing here is used in any optimisation.
  graphs   fresh exact Bernoulli draws from the graphon, as graphdiff's scripts/build_synthetic_graphon_splits.py samples
           them (bilinear interpolation of sg.graphon(family) to n x n, node i at (i + 0.5) / n, scaled to the target average
           degree), then relabelled by a random permutation (em_positions.relabel) and masked (HOLD, em_positions.prepare).
           Cells are chosen so no edge probability clips at 1 (sbm5 clips above degree ~83 at n = 300, ring above ~100)
  W        em_positions.py's true W at M = 256 (sg.graphon(family, r=M)), scaled so its off-diagonal mean is the target
           density d / (n - 1), so the block contrast is the same at every degree
  arms     cut_bracket.py's: true (one-hot at the true cell), permuted (the true one-hot under PERMS random relabellings),
           EM one-hot and EM soft (soft EM from the Fiedler start under the true W)
  bounds   lower = max(search (worst_cut, 16 starts, 30 iterations), hyperplane rounding); upper = cut_sdp's certified SDP
           bound; all relative to observed pairs x density, as cut_value
  certify  a certifiably below b on a graph: a's largest upper bound below b's smallest lower bound (permuted: over its
           PERMS relabellings), as cut_bracket.py's summary
  grid     sbm5 and ring; n 300 at degree 10, 20, 40, 80; n 1200 at degree 10, 40, 160, 320; n 600 at degree 10
           (n-independence at fixed degree: 10 at n 300 / 600 / 1200, 40 at n 300 / 1200)
  ./run.sh cut_degree.py <family> <n> <degree>   -> results/cut_degree/<family>_n<n>_d<degree>.json (one cell)
  ./run.sh cut_degree.py summary                 -> results/cut_degree.json, the table on stdout
"""
import json, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

SRC = Path(__file__).resolve().parent            # src/: the scripts
ROOT = SRC.parent                                  # the repo: results/, writeup/, data/
sys.path.insert(0, str(SRC))
OUT = ROOT / "results/cut_degree"
FAMILIES = ["sbm5", "ring"]
GRID = [(300, 10), (300, 20), (300, 40), (300, 80), (600, 10), (1200, 10), (1200, 40), (1200, 160), (1200, 320)]
N_GRAPHS, PERMS = 16, 5
ARMS = ["true", "permuted", "EM one-hot", "EM soft"]
PAIRS = [("EM one-hot", "true"), ("EM soft", "true"), ("true", "permuted")]


def load_lib():
    """em_positions.py's functions only (the part before it loads a split)."""
    src = (SRC / "em_positions.py").read_text().split("\ntrain, test = load_split(dataset)")[0]
    sys.argv = [str(SRC / "em_positions.py"), "gph_sbm5_n300"]
    ns = {"__name__": "em_positions_lib", "__file__": str(SRC / "em_positions.py")}
    exec(compile(src, str(SRC / "em_positions.py"), "exec"), ns)
    return ns


def sample_graph(w, n, avg_degree, rng):
    """graphdiff's scripts/build_synthetic_graphon_splits.sample_graph (copied: it lives in a script); also returns the
    largest edge probability before clipping."""
    import networkx as nx
    p = F.interpolate(w[None, None], size=(n, n), mode="bilinear", align_corners=False)[0, 0].numpy().astype(np.float64)
    p = (p + p.T) / 2
    np.fill_diagonal(p, 0.0)
    p = p * (avg_degree / (n - 1)) / (p.sum() / (n * (n - 1)))
    pmax = float(p.max())
    p = np.clip(p, 0.0, 1.0)
    iu = np.triu_indices(n, k=1)
    hit = rng.random(iu[0].shape[0]) < p[iu]
    g = nx.Graph(); g.add_nodes_from(range(n)); g.add_edges_from(zip(iu[0][hit].tolist(), iu[1][hit].tolist()))
    return g, pmax


def below(rows, a, b):
    """Per graph: b's smallest best lower bound minus a's largest upper bound (> 0: a certifiably below b)."""
    return np.array([min(rw[b]["lower_each"]) - max(rw[a]["upper_each"]) for rw in rows])


def run_cell(family, n, d):
    from graphdiff import synthetic as sg
    from cut_sdp import round_sdp, sdp_solve
    ns = load_lib()
    M, cand = ns["M"], ns["cand"]
    soft_e_step, soft_init, even, fiedler_rank = (ns[k] for k in "soft_e_step soft_init even fiedler_rank".split())
    cut_matrix, worst_cut, CUT_STARTS, prepare, relabel = (ns[k] for k in "cut_matrix worst_cut CUT_STARTS prepare relabel".split())
    uniform = torch.full((M,), -float(np.log(M)))
    density = d / (n - 1)
    W = sg.graphon(family, r=M)
    W = W * density / float((W.sum() - W.diag().sum()) / (M * (M - 1)))
    rng = np.random.default_rng((FAMILIES.index(family), n, d))
    gen = torch.Generator().manual_seed(n * 1000 + d)
    t0 = time.time(); rows = []; pmaxes = []; sdp_s = []
    for gi in range(N_GRAPHS):
        g, pmax = sample_graph(sg.graphon(family), n, d, rng); pmaxes.append(pmax)
        assert pmax <= 1.0, f"{family} n {n} d {d}: edge probability {pmax:.3f} clips"
        g = relabel(g, rng)
        A, obs, extra = prepare(g, gen, True)
        t = dict(A=A, obs=obs, **extra)
        scale = float(obs.sum()) * density
        onehot = lambda cells: torch.zeros(n, M).index_put_((torch.arange(n), cells), torch.ones(n))
        r = soft_e_step(A, obs, soft_init(even(fiedler_rank(t["g_obs"]), n)), W, uniform)
        Rt = onehot((t["tru"] * M).long().clamp(max=M - 1))
        perms = [torch.as_tensor(rng.permutation(n)) for _ in range(PERMS)]
        Rs = {"true": [Rt], "permuted": [Rt[p] for p in perms], "EM one-hot": [onehot(r.argmax(1))], "EM soft": [r]}
        row = dict(edges=g.number_of_edges(), pmax=pmax)
        for arm, Rl in Rs.items():
            lo, up, se, gaps = [], [], [], []
            for R in Rl:
                U = cut_matrix(A, obs, R, W).double().numpy()
                s_val = worst_cut(U, starts=CUT_STARTS, iters=30)[2] / scale
                s = sdp_solve(U); sdp_s.append(s["seconds"])
                rd = round_sdp(U, s["U"], s["V"])[2] / scale
                se.append(s_val); lo.append(max(s_val, rd)); up.append(s["upper"] / scale); gaps.append(s["gap"])
            row[arm] = dict(search_each=se, lower_each=lo, upper_each=up, max_gap=float(max(gaps)))
        rows.append(row)
        print(f"{family} n {n} d {d} graph {gi}: " + "  ".join(f"{a} [{np.mean(row[a]['lower_each']):.4f}, {np.mean(row[a]['upper_each']):.4f}]" for a in ARMS)
              + f"  [{time.time() - t0:.0f} s]", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    out = dict(family=family, n=n, degree=d, density=density, graphs=N_GRAPHS, perms=PERMS, M=M, pmax=max(pmaxes),
               mean_degree=float(np.mean([2 * rw["edges"] / n for rw in rows])), sdp_seconds=dict(median=float(np.median(sdp_s)), max=float(np.max(sdp_s))),
               seconds=time.time() - t0, per_graph=rows)
    json.dump(out, open(OUT / f"{family}_n{n}_d{d}.json", "w"), indent=1)


def summary():
    cells = {}
    for family in FAMILIES:
        for n, d in GRID:
            f = OUT / f"{family}_n{n}_d{d}.json"
            if f.exists():
                cells[(family, n, d)] = json.load(open(f))
    print("cut norm, graph vs true W, relative to observed pairs x density; mean (sd) over 16 graphs per cell; "
          "lower = max(search, rounding), upper = certified SDP bound")
    print("floor x sqrt(d) = the truth's lower bound times sqrt(mean degree) (constant if the noise floor scales like 1/sqrt(degree))")
    res = {}
    for family in FAMILIES:
        print(f"\n{family}")
        print(f"  {'n':>5s} {'deg':>5s} {'pmax':>5s} | {'true [lower, upper]':>21s} {'floor*sqrt(d)':>13s} | {'permuted [lower, upper]':>23s} | "
              f"{'EM one-hot [lower, upper]':>25s} | {'EM soft [lower, upper]':>22s} | certified on 16 graphs: one-hot<true, soft<true, true<permuted")
        for n, d in GRID:
            c = cells.get((family, n, d))
            if c is None:
                print(f"  {n:5d} {d:5d}  (missing)")
                continue
            rows = c["per_graph"]
            m = {a: dict(lower=[np.mean(rw[a]["lower_each"]) for rw in rows], upper=[np.mean(rw[a]["upper_each"]) for rw in rows]) for a in ARMS}
            stat = {a: {k: (float(np.mean(v)), float(np.std(v, ddof=1))) for k, v in m[a].items()} for a in ARMS}
            cert = {}
            for a, b in PAIRS:
                ab, ba = below(rows, a, b), below(rows, b, a)
                cert[f"{a} vs {b}"] = dict(a_below_b=int((ab > 0).sum()), b_below_a=int((ba > 0).sum()), graphs=len(rows),
                                           certified=(f"{a} < {b}" if (ab > 0).all() else f"{b} < {a}" if (ba > 0).all() else "not certified"),
                                           worst_margin_a_below_b=float(ab.min()))
            floor = stat["true"]["lower"][0] * np.sqrt(c["mean_degree"])
            res[f"{family} n{n} d{d}"] = dict(family=family, n=n, degree=d, mean_degree=c["mean_degree"], pmax=c["pmax"], bounds=stat,
                                              floor_times_sqrt_degree=float(floor), certified=cert, sdp_seconds=c["sdp_seconds"])
            fmt = lambda a: f"[{stat[a]['lower'][0]:.4f}, {stat[a]['upper'][0]:.4f}]"
            cs = ", ".join(f"{v['a_below_b']}/{v['graphs']}" + (" *" if v["a_below_b"] == v["graphs"] else "") for v in cert.values())
            print(f"  {n:5d} {d:5d} {c['pmax']:5.2f} | {fmt('true'):>21s} {floor:13.3f} | {fmt('permuted'):>23s} | {fmt('EM one-hot'):>25s} | {fmt('EM soft'):>22s} | {cs}")
        print("  (* = certified on every graph)")
    t = [v["sdp_seconds"]["max"] for v in res.values()]
    print(f"\nSDP per matrix (M = 256): max {max(t):.2f} s over all cells")
    json.dump(dict(grid=GRID, families=FAMILIES, cells=res), open(ROOT / "results/cut_degree.json", "w"), indent=1)
    print("-> results/cut_degree.json")


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        summary()
    else:
        run_cell(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
