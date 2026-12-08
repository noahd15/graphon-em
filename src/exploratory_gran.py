"""EXPLORATORY (not pre-registered; no decision rule): does EM's node order help an order-dependent generator?
GRAN (Liao et al. 2019; official code github.com/lrjconan/GRAN at fc9c04a, cloned to external/GRAN, not modified) generates
the adjacency matrix one node at a time (block size 1, stride 1) in a fixed node order. Three arms differ only in the node
order of the training graphs:
  default   GRAN's own default from its configs, node_order DFS: depth-first from the largest-degree node, per connected
            component, largest component first
  fiedler   PARAS's Fiedler rank (paras.positions.fiedler_rank), as in item 4's fiedler arm
  em        item 4's em_rank order exactly: downstream_paras.py's em_fit (soft EM, 3 starts, start kept by log-likelihood)
            under that seed's fitted W (W_hat of results/final_h3/<..>_s<seed>_fin_emrank.json), nodes by MAP cell, ties
            by posterior mean. On ring the order is cut on the circle where the fewest edges cross the seam (an edge
            crosses if its shorter circular path passes the seam); the cut is recorded per graph
Hook: GRAN's GRANData._get_graph_data uses adj_0 = the graph's own node order whenever node_order is not one of its named
orders, so the fiedler and em arms pass graphs whose nodes are inserted in the arm's order with node_order 'none'.
Relabelling: the splits are final_h3_splits.py's (every graph relabelled by a random permutation); every graph is also
rebuilt with nodes and edges inserted in sorted label order, so no iteration order inherited from before the relabelling
reaches an ordering (DFS visits neighbours in adjacency insertion order and breaks degree ties by node order).
DD is restricted to 100-500 nodes in train and test (GRAN's own DD filter, utils/data_helper.py), the same for all arms.
Training: GRAN's DD config (GRANMixtureBernoulli, 20 mixture components, hidden 512, 7 GNN layers, attention, block 1,
stride 1, Adam lr 1e-4, 2 sampled subgraphs per graph per visit) with the budget EPOCHS (same for every arm of a dataset);
max_num_nodes = the largest training graph. The training and sampling loops mirror GRAN's runner (gran_runner.py train and
test), which needs tensorboardX and pre-3.0 networkx; nx.to_numpy_matrix is shimmed. Generated graphs: len(test), node
counts from the training pmf, all-zero rows dropped (GRAN's get_graph). Score: PARAS's compute_standard_mmd(test,
generated, compute_emd=True, orbit=True), the call PARAS's run_experiment.py makes for item 4's MMDs.
  python src/exploratory_gran.py <dataset> <arm> <seed>      one run (GPU from CUDA_VISIBLE_DEVICES) -> results/exploratory_gran/
  python src/exploratory_gran.py report                       D tables -> results/exploratory_gran/report.{json,txt}
Environment: EPOCHS (training epochs; default 75 on DD, 750 on sbm5 and ring: 3,000 steps), TIMING=1 (train TIMING_ITERS iterations and sample one batch, write nothing to results).
"""
import json, os, pickle, sys, time
from pathlib import Path

SRC = Path(__file__).resolve().parent            # src/: the scripts
ROOT = SRC.parent                                  # the repo: results/, writeup/, data/
GRAN = ROOT / "external/GRAN"
OUT = ROOT / "results/exploratory_gran"
DATASETS = ["gph_sbm5_n300", "gph_ring_n300", "dd"]
SEEDS = [5, 6, 7]
ARMS = ["default", "fiedler", "em"]
STATS = ["degree", "clustering", "orbit", "spectral"]
FLOOR = 1e-3                                       # final_h3_report.py's floor in the log ratio

if sys.argv[1] == "report":
    import numpy as np
    from scipy import stats as st

    def iv(d):
        d = np.asarray(d, float); m = d.mean(); h = st.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
        return dict(mean=float(m), lo=float(m - h), hi=float(m + h), n=len(d), favour=int((d < 0).sum()))

    runs = {(r["dataset"], r["arm"], r["seed"]): r for r in (json.load(open(p)) for p in OUT.glob("*_s*.json"))}
    lr = lambda a, b, s: np.log(max(a["mmd"][s], FLOOR) / max(b["mmd"][s], FLOOR))   # noqa: E731
    rep, lines = {"compare": {}, "mmd": {}, "orders": {}}, []
    for ref in ("default", "fiedler"):
        rep["compare"][ref] = {}; pooled = []
        lines.append(f"=== em against {ref}: D = mean log MMD ratio over {STATS} (negative favours em) ===")
        for ds in DATASETS:
            pairs = [(runs[ds, "em", s], runs[ds, ref, s]) for s in SEEDS if (ds, "em", s) in runs and (ds, ref, s) in runs]
            if len(pairs) < 2:
                lines.append(f"{ds:22s} {len(pairs)} paired seeds"); continue
            D = [np.mean([lr(a, b, s) for s in STATS]) for a, b in pairs]; pooled += D
            per = {s: float(np.mean([lr(a, b, s) for a, b in pairs])) for s in STATS}
            rep["compare"][ref][ds] = dict(**iv(D), per_stat=per, per_seed=[float(x) for x in D])
            v = rep["compare"][ref][ds]
            lines.append(f"{ds:22s} n {v['n']}  D {v['mean']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}]  {v['favour']}/{v['n']} favour em  "
                         "per stat " + " ".join(f"{s[:5]} {per[s]:+.2f}" for s in STATS))
        if len(pooled) > 1:
            rep["compare"][ref]["pooled"] = v = iv(pooled)
            lines.append(f"{'pooled':22s} n {v['n']}  D {v['mean']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}]  {v['favour']}/{v['n']} favour em")
        lines.append("")
    lines.append("=== mean MMD over seeds [degree, clustering, orbit, spectral] ===")
    for ds in DATASETS:
        for arm in ARMS:
            rs = [runs[ds, arm, s] for s in SEEDS if (ds, arm, s) in runs]
            if rs:
                m = [float(np.mean([r["mmd"][s] for r in rs])) for s in STATS]; rep["mmd"][f"{ds} {arm}"] = m
                lines.append(f"{ds:22s} {arm:8s} n {len(rs)}  " + " ".join(f"{x:.4f}" for x in m)
                             + f"  final loss {np.mean([r['train']['loss_last_epoch'] for r in rs]):.4f}")
    lines.append("\n=== training loss (mean over the 100 steps ending at step k), mean over seeds ===")
    ks = [100, 500, 1000, 1500, 2000, 2500, 3000]
    for ds in DATASETS:
        for arm in ARMS:
            rs = [runs[ds, arm, s] for s in SEEDS if (ds, arm, s) in runs]
            if rs:
                tr = np.mean([r["train"]["loss_per_100_steps"] for r in rs], axis=0); rep.setdefault("loss", {})[f"{ds} {arm}"] = tr.tolist()
                lines.append(f"{ds:22s} {arm:8s} " + " ".join(f"{k}: {tr[k // 100 - 1]:.4f}" for k in ks if k // 100 <= len(tr)))
    lines.append("\n=== em orders: start kept, and on ring the cut on the circle ===")
    for ds in DATASETS:
        rs = [runs[ds, "em", s] for s in SEEDS if (ds, "em", s) in runs]
        if rs:
            o = [g for r in rs for g in r["orders"]]
            starts = {k: sum(g["start"] == k for g in o) for k in ("fiedler", "degree", "angular")}
            cut = [g["cut"] for g in o if g.get("cut") is not None]
            rep["orders"][ds] = dict(starts=starts, graphs=len(o), cut_nonzero=sum(c != 0 for c in cut), cuts=len(cut),
                                     crossing_min=[g["crossing_min"] for g in o if "crossing_min" in g])
            lines.append(f"{ds:22s} starts {starts}" + (f"; cut away from the order's own ends on {sum(c != 0 for c in cut)}/{len(cut)} "
                                                        f"graphs; edges crossing the seam mean {np.mean(rep['orders'][ds]['crossing_min']):.1f}" if cut else ""))
    json.dump(rep, open(OUT / "report.json", "w"), indent=1)
    print("\n".join(lines))
    sys.exit()

dataset, arm, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
assert dataset in DATASETS and arm in ARMS, (dataset, arm)
TIMING = bool(os.environ.get("TIMING"))
EPOCHS = int(os.environ.get("EPOCHS", {"dd": 75}.get(dataset, 750)))   # 3,000 steps: 41 steps/epoch on DD, 4 on sbm5 and ring
tag = f"{dataset}_{arm}_s{seed}"

# item 4's E step and PARAS (downstream_paras.py up to its training patch, executed, not copied)
lib = (SRC / "downstream_paras.py").read_text().split("\ndiagnostics = []")[0]
os.environ["ARM"] = "em_rank"; argv = sys.argv; sys.argv = [str(SRC / "downstream_paras.py"), dataset]
dp = {"__name__": "downstream_lib", "__file__": str(SRC / "downstream_paras.py")}
exec(compile(lib, str(SRC / "downstream_paras.py"), "exec"), dp)
sys.argv = argv
np, torch, em_fit, fiedler_rank = dp["np"], dp["torch"], dp["em_fit"], dp["fiedler_rank"]
from paras.eval import compute_standard_mmd        # noqa: E402

import networkx as nx                              # noqa: E402
import yaml                                        # noqa: E402
from easydict import EasyDict                      # noqa: E402
nx.to_numpy_matrix = lambda G, nodelist=None: np.asmatrix(nx.to_numpy_array(G, nodelist=nodelist))   # removed in networkx 3
sys.path.insert(0, str(GRAN))
from dataset.gran_data import GRANData                       # noqa: E402
from model.gran_mixture_bernoulli import GRANMixtureBernoulli   # noqa: E402

device = "cuda:0"
np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def rebuild(g, order=None):
    """Nodes 0..n-1 inserted in `order` (old labels; default sorted labels), edges inserted sorted."""
    nodes = sorted(g.nodes()) if order is None else [int(v) for v in order]
    idx = {v: i for i, v in enumerate(nodes)}
    h = nx.Graph(); h.add_nodes_from(range(len(nodes)))
    h.add_edges_from(sorted((min(idx[a], idx[b]), max(idx[a], idx[b])) for a, b in g.edges() if a != b))
    return h


def seam_cut(order, g):
    """Cut the circular order where the fewest edges cross the seam: (cut index c, crossings at c, crossings uncut)."""
    n = len(order); pos = np.empty(n, dtype=np.int64); pos[order] = np.arange(n)
    p = pos[np.array(g.edges(), dtype=np.int64).reshape(-1, 2)]
    cross = np.array([int((np.abs((p[:, 0] - c) % n - (p[:, 1] - c) % n) > n / 2).sum()) for c in range(n)])
    c = int(cross.argmin())
    return c, int(cross[c]), int(cross[0])


split = pickle.load(open(ROOT / f"results/final_h3/splits/{dataset}_split3_s{seed}.pkl", "rb"))
keep = (lambda g: 100 <= g.number_of_nodes() <= 500) if dataset == "dd" else (lambda g: True)   # noqa: E731
train = [rebuild(g) for g in split["train"] if keep(g)]
test = [rebuild(g) for g in split["test"] if keep(g)]
t0 = time.time()
orders = []
if arm == "default":
    gran_train, node_order = train, "DFS"
else:
    if arm == "em":
        W = torch.tensor(json.load(open(ROOT / f"results/final_h3/{dataset}_graphon_L2_global_momentnet_k4_draw_fiedler_s{seed}_fin_emrank.json"))["W_hat"])
    gran_train, node_order = [], "none"            # not a GRAN order name: GRAN keeps the graph's own node order (adj_0)
    for k, g in enumerate(train):
        if arm == "fiedler":
            order = np.argsort(fiedler_rank(g), kind="stable"); rec = dict(graph=k)
        else:
            a, mean, start, lls, *_ = em_fit(g, W, device)
            order = np.lexsort((mean.cpu().numpy(), a.cpu().numpy()))     # by MAP cell, ties by posterior mean (em_rank)
            rec = dict(graph=k, start=start, ll=float(max(lls.values())))
            if dataset == "gph_ring_n300":
                c, cmin, c0 = seam_cut(order, g)
                order = np.roll(order, -c); rec.update(cut=c, crossing_min=cmin, crossing_uncut=c0)
        orders.append(rec)
        gran_train.append(rebuild(g, order))
order_secs = time.time() - t0

cfg = EasyDict(yaml.safe_load(open(GRAN / "config/gran_DD.yaml")))
work = (Path(os.environ.get("TMPDIR", "/tmp")) if TIMING else OUT / "work") / tag
cfg.seed, cfg.device, cfg.gpus, cfg.use_gpu = seed, device, [0], True
cfg.dataset.name, cfg.dataset.data_path, cfg.dataset.node_order = tag, str(work), node_order
cfg.dataset.is_overwrite_precompute = True
cfg.model.max_num_nodes = max(g.number_of_nodes() for g in train)
data = GRANData(cfg, gran_train, tag="train")
loader = torch.utils.data.DataLoader(data, batch_size=cfg.train.batch_size, shuffle=True, num_workers=4,
                                     collate_fn=data.collate_fn, drop_last=False, persistent_workers=True)
model = GRANMixtureBernoulli(cfg).to(device)
opt = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=cfg.train.lr, weight_decay=cfg.train.wd)
KEYS = ["adj", "edges", "node_idx_gnn", "node_idx_feat", "label", "att_idx", "subgraph_idx", "subgraph_idx_base"]
t1, losses, it, loss100, window = time.time(), [], 0, [], []
n_iter = int(os.environ.get("TIMING_ITERS", 50)) if TIMING else None
for epoch in range(EPOCHS if not TIMING else 10 ** 9):
    model.train(); ep = []
    for batch in loader:
        opt.zero_grad()
        loss = 0.0
        for ff in range(cfg.dataset.num_fwd_pass):
            d = {k: batch[ff][k].to(device, non_blocking=True) for k in KEYS}
            l = model(d).mean(); l.backward(); loss += float(l)
        opt.step(); it += 1; ep.append(loss / cfg.dataset.num_fwd_pass); window.append(ep[-1])
        if it % 100 == 0:                          # training loss every 100 steps: mean over those 100 steps
            loss100.append(float(np.mean(window))); window = []
            print(f"step {it} epoch {epoch + 1}/{EPOCHS} loss (last 100 steps) {loss100[-1]:.4f} [{time.time() - t1:.0f} s]", flush=True)
        if TIMING and it >= n_iter:
            break
    losses.append(float(np.mean(ep)))
    if TIMING and it >= n_iter:
        break
train_secs = time.time() - t1

# sampling, as GRAN's runner test(): node counts from the training pmf, then all-zero rows and columns dropped
pmf = np.bincount([g.number_of_nodes() for g in train])[1:]; pmf = pmf / pmf.sum()
n_gen = cfg.test.batch_size if TIMING else len(test)
model.eval(); gen, t2 = [], time.time()
with torch.no_grad():
    while len(gen) < n_gen:
        bs = min(cfg.test.batch_size, n_gen - len(gen))
        for A in model({"is_sampling": True, "batch_size": bs, "num_nodes_pmf": pmf}):
            A = A.cpu().numpy(); A = A[~np.all(A == 0, axis=1)][:, ~np.all(A == 0, axis=0)]
            gen.append(nx.from_numpy_array(A))
gen_secs = time.time() - t2
print(f"{tag}: {len(train)} train, {len(test)} test, order {order_secs:.0f} s, {it} iterations in {train_secs:.0f} s "
      f"({train_secs / max(it, 1):.3f} s/it, {len(loader)} it/epoch), {len(gen)} graphs sampled in {gen_secs:.0f} s; "
      f"mean nodes {np.mean([g.number_of_nodes() for g in gen]):.0f}, mean degree {np.mean([2 * g.number_of_edges() / max(g.number_of_nodes(), 1) for g in gen]):.2f}",
      flush=True)
if TIMING:
    sys.exit()

# isolated nodes: GRAN's sampler drops them from generated graphs (all-zero rows), so they are dropped from the test graphs
# too before scoring, so that the degree and spectral MMDs compare like with like
test_scored = []
for g in test:
    h = g.copy(); h.remove_nodes_from(list(nx.isolates(h))); test_scored.append(nx.convert_node_labels_to_integers(h))
iso_test = sum(g.number_of_nodes() - h.number_of_nodes() for g, h in zip(test, test_scored))
mmd = compute_standard_mmd(test_scored, gen, train_graphs=train, kind=None, compute_emd=True, orbit=True)
OUT.mkdir(parents=True, exist_ok=True); (OUT / "gen").mkdir(exist_ok=True)
pickle.dump([(g.number_of_nodes(), list(g.edges())) for g in gen], open(OUT / f"gen/{tag}.pkl", "wb"))
json.dump(dict(dataset=dataset, arm=arm, seed=seed, exploratory=True, gran_commit="fc9c04a", node_order=node_order,
               n_train=len(train), n_test=len(test), epochs=EPOCHS, iterations=it, max_num_nodes=cfg.model.max_num_nodes,
               train=dict(secs=train_secs, loss_per_100_steps=loss100, loss_per_epoch=losses, loss_last_epoch=losses[-1]),
               order_secs=order_secs, isolates=dict(convention="dropped from generated (GRAN's get_graph) and from test graphs before scoring",
                                                    test_nodes_dropped=iso_test, test_nodes=sum(g.number_of_nodes() for g in test)),
               gen=dict(n=len(gen), secs=gen_secs, mean_nodes=float(np.mean([g.number_of_nodes() for g in gen])),
                        mean_degree=float(np.mean([2 * g.number_of_edges() / max(g.number_of_nodes(), 1) for g in gen]))),
               test_mean_degree=float(np.mean([2 * g.number_of_edges() / g.number_of_nodes() for g in test_scored])),
               mmd={k: mmd[k] for k in ("degree", "clustering", "orbit", "spectral")}, orders=orders,
               config=dict(model=dict(cfg.model), dataset={k: v for k, v in cfg.dataset.items() if k != "save_path"},
                           train=dict(cfg.train))), open(OUT / f"{tag}.json", "w"), indent=1, default=str)
import shutil                                      # noqa: E402
shutil.rmtree(work, ignore_errors=True)
print(f"-> {OUT / (tag + '.json')}  MMD " + " ".join(f"{k} {mmd[k]:.4f}" for k in STATS))
