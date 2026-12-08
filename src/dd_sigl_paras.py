"""DD with a SIGL graphon (PROTOCOL_dd_sigl.md): final_h3_paras.py's run with PARAS's moment-matching graphon fit
(fit_momentnet) replaced by SIGL (Azizpour, Zilberstein and Segarra, "Scalable Implicit Graphon Learning"). Everything
after the fit is PARAS's own code, unchanged: the 64 x 64 grid is sorted by its Fiedler vector and rescaled to the
training density, exactly as the momentnet grid is. PARAS (~/repos/paras at e9b9eab) and SIGL's code (graphdiff's
third_party/Graphon-Moment-Matching/SIGL/tools.py) are used as libraries and not changed.

SIGL, with trainSIGL.py's defaults: stage 1 trains a GCN (8, 8, 8; random node features) that gives each node a latent
position, jointly with an auxiliary SIREN (20, 20, w0 10), on per-graph edge reconstruction (MSE, Adam lr 0.01, 100
epochs); stage 2 sorts each training graph by its GCN positions, average-pools it with h = floor(ln n), and fits a fresh
SIREN to the pooled histograms of all training graphs, weighted by graph size (100 epochs, batch 1024). The grid is
W[i, j] = (f(x_i, x_j) + f(x_j, x_i)) / 2 at cell centres x = (i + 1/2) / 64 (SIGL's get_graphon without zeroing the
diagonal: a cell's diagonal block holds pairs of distinct nodes).

Phase 1 runs all fits at once: stage 1 (about 20 GB of GPU memory) is admitted two at a time per GPU through lock
slots, stage 2 (single-threaded, under 1 GB) runs in parallel. This is scheduling only.

SIGL's GPU fit is not bit-reproducible (random GCN features, scatter sums), so the fit runs once per seed and is cached
in results/dd_sigl/sigl_W/dd_s<SEED>.npz under a file lock: both arms of a seed read the same grid, so max |dW| = 0
between them, as in item 4. The cache stores a fingerprint of the training graphs and is refused if it does not match.

  CUDA_VISIBLE_DEVICES=0 FIT=1 SEED=10 python dd_sigl_paras.py dd    phase 1: fit and cache the seed's grid, no PARAS run
  CUDA_VISIBLE_DEVICES=0 ARM=em_rank SEED=10 python dd_sigl_paras.py dd    phase 2: the PARAS run, reading the cache
The fit phase reads the training graphs with PARAS's own load_split, as run_experiment.py does (N_TRAIN 0).
Environment: ARM (fiedler, em_rank), SEED, SPLIT (default results/final_h3_more/splits/dd_split3_s<SEED>.pkl), STEPS.
"""
import fcntl, hashlib, importlib.util, json, os, random, runpy, shutil, sys, time
from pathlib import Path

SRC = Path(__file__).resolve().parent            # src/: the scripts
ROOT = SRC.parent                                  # the repo: results/, writeup/, data/
OUT = ROOT / "results/dd_sigl"
CACHE = Path(os.environ.get("SIGL_CACHE", OUT / "sigl_W"))   # SIGL_CACHE: elsewhere for the smoke test
SIGL_TOOLS = Path(os.environ.get("GRAPHDIFF", ROOT.parent / "graphdiff")) / "third_party/Graphon-Moment-Matching/SIGL/tools.py"
HYPER = dict(gnn_dim_hidden=[8, 8, 8], inr_dim_hidden=[20, 20], n_epochs=100, w0=10, lr=0.01, batch_size=1024, hsize=4)
R = 64                                             # PARAS's cfg.R; render() checks it
dataset = sys.argv[1]; assert dataset == "dd", dataset
SEED = int(os.environ.get("SEED", 10))
os.environ["SEED"] = str(SEED)
os.environ.setdefault("SPLIT", str(ROOT / f"results/final_h3_more/splits/{dataset}_split3_s{SEED}.pkl"))

import networkx as nx                              # noqa: E402
import numpy as np                                 # noqa: E402
import torch                                       # noqa: E402


def fingerprint(graphs):
    h = hashlib.sha256()
    for g in graphs:
        h.update(np.asarray(sorted(tuple(sorted(e)) for e in g.edges()), dtype=np.int64).tobytes())
        h.update(str(g.number_of_nodes()).encode())
    return h.hexdigest()


class stage1_slot:
    """One of STAGE1_SLOTS (2) file-lock slots per GPU, so that only that many stage-1 fits share a GPU's memory at once.
    Scheduling only: the fit itself is unchanged."""
    def __enter__(self):
        CACHE.mkdir(parents=True, exist_ok=True)
        gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "all").replace(",", "_")
        while True:
            for k in range(int(os.environ.get("STAGE1_SLOTS", 2))):
                f = open(CACHE / f"stage1_gpu{gpu}_slot{k}.lock", "w")
                try:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB); self.f = f; return self
                except BlockingIOError:
                    f.close()
            time.sleep(10)

    def __exit__(self, *exc):
        fcntl.flock(self.f, fcntl.LOCK_UN); self.f.close()


def fit_sigl(graphs, seed):
    """SIGL's two stages with trainSIGL.py's defaults; returns the symmetrised R x R grid and the fit's diagnostics."""
    spec = importlib.util.spec_from_file_location("sigl_tools", SIGL_TOOLS)
    tools = importlib.util.module_from_spec(spec); spec.loader.exec_module(tools)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    adj = [nx.to_numpy_array(g, nodelist=range(g.number_of_nodes())) for g in graphs]
    with stage1_slot():                                # stage 1 holds about 20 GB of GPU memory; stage 2 under 1 GB
        t0 = time.time()
        model, loss1 = tools.coords_prediction(HYPER["inr_dim_hidden"], HYPER["gnn_dim_hidden"], HYPER["n_epochs"],
                                               HYPER["n_epochs"] + 1, HYPER["w0"], adj, HYPER["lr"])
        t1 = time.time()
        with torch.no_grad():
            X, y, w = tools.graph2XY(adj, model, hsize=HYPER["hsize"])
        del model
        torch.cuda.empty_cache()
    inr = tools.train_graphon(HYPER["inr_dim_hidden"], HYPER["w0"], X, y, w, HYPER["n_epochs"], HYPER["n_epochs"] + 1,
                              HYPER["lr"], HYPER["batch_size"])
    inr.eval()
    c = (torch.arange(R, dtype=torch.float32, device=tools.device) + 0.5) / R
    xx, yy = torch.meshgrid(c, c, indexing="ij")
    with torch.no_grad():
        f = inr(torch.stack([xx.ravel(), yy.ravel()], 1)).reshape(R, R)
    W = ((f + f.T) / 2).cpu().numpy().astype(np.float32)
    info = dict(estimator="sigl", stage1_loss=float(loss1), stage1_secs=t1 - t0, stage2_secs=time.time() - t1,
                pooled_pairs=int(X.shape[0]), pooled_target_mean=float(y.mean()), hyper=HYPER, seed=seed)
    return W, info


def cached_sigl(graphs, seed):
    """The seed's SIGL grid: fitted by the first arm to get here (under a lock), read by the other."""
    CACHE.mkdir(parents=True, exist_ok=True)
    path, fp = CACHE / f"{dataset}_s{seed}.npz", fingerprint(graphs)
    with open(CACHE / f"{dataset}_s{seed}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            z = np.load(path, allow_pickle=False)
            assert str(z["fingerprint"]) == fp, f"{path} was fitted on other training graphs"
            info = json.loads(str(z["info"])); info["cache"] = "read"
            print(f"[sigl] grid read from {path}", flush=True)
            return z["W"], info
        W, info = fit_sigl(graphs, seed)
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, W=W, fingerprint=fp, info=json.dumps(info)); os.replace(tmp, path)
        info["cache"] = "fitted"
        print(f"[sigl] fitted in {info['stage1_secs'] + info['stage2_secs']:.0f}s, grid saved to {path}", flush=True)
        return W, info


class Grid(torch.nn.Module):
    """Stands in for the momentnet net: momentnet.render(net, R) evaluates it on PARAS's R x R cell-centre pairs."""
    def __init__(self, W, device):
        super().__init__(); self.W = torch.as_tensor(W, device=device)

    def forward(self, pairs):
        assert pairs.shape[:2] == self.W.shape, (pairs.shape, self.W.shape)
        return self.W[..., None]


if os.environ.get("FIT"):   # phase 1: the fit (cached), then PARAS's own sort and a density check, no denoiser
    sys.path.insert(0, str(Path(os.environ.get("PARAS", Path.home() / "repos/paras"))))
    from paras.data import load_split
    from paras.estimators.momentnet import render, sort_by_fiedler
    train, _ = load_split(dataset, os.environ["SPLIT"], 0, SEED)
    W, info = cached_sigl(train, SEED)
    G = sort_by_fiedler(render(Grid(W, "cpu"), R, "cpu"))
    dens = np.mean([2 * g.number_of_edges() / (g.number_of_nodes() * (g.number_of_nodes() - 1)) for g in train])
    print(json.dumps({k: v for k, v in info.items() if k != "hyper"}), flush=True)
    print(f"grid mean {float(G.mean()):.4f} (training density {dens:.4f}), min {float(G.min()):.4f} max {float(G.max()):.4f}, "
          f"symmetric {bool(torch.equal(G, G.T))}, row-mean spread {float(G.mean(1).std()):.4f}", flush=True)
    sys.exit(0)

# final_h3_paras.py up to its PARAS run (its imports, the downstream_paras.py E step and the train_denoiser patch), then
# this file's fit patch, suffix and output folder
os.environ["H3_DIR"] = str(OUT.relative_to(ROOT))
ARM = os.environ.get("ARM", "fiedler"); assert ARM in ("fiedler", "em_rank"), ARM
lib = (SRC / "final_h3_paras.py").read_text().split("\nMODE = os.environ.get")[0]
fh = {"__name__": "final_h3_lib", "__file__": str(SRC / "final_h3_paras.py")}
sys.argv = [str(SRC / "final_h3_paras.py"), dataset]
exec(compile(lib, str(SRC / "final_h3_paras.py"), "exec"), fh)
os.environ["SUFFIX"] = "_fin" + ("_emrank" if ARM == "em_rank" else "") + "_sigl"
fit_info = {}

import paras.estimators.momentnet as mn           # noqa: E402  (on the path after final_h3_paras.py's prefix)


def fit_sigl_as_momentnet(graphs, device, make_net=None, seed=0, **_):
    """Called where run_experiment.py calls fit_momentnet; its momentnet-only options are ignored."""
    W, info = cached_sigl(graphs, seed)
    fit_info.update(info)
    return Grid(W, device), dict(info)


mn.fit_momentnet = fit_sigl_as_momentnet           # run_experiment.py imports it by name at the fit

sys.argv = [str(fh["PARAS"] / "scripts/run_experiment.py"), dataset, "graphon", "2", os.environ.get("STEPS", "6000"), "global"]
ns = runpy.run_path(str(fh["PARAS"] / "scripts/run_experiment.py"), run_name="__main__")
OUT.mkdir(parents=True, exist_ok=True)
tag = ns["tag"]
res = json.load(open(ns["OUT"]))
res["config"]["graphon_fit"] = "sigl"              # the tag and config.estimator still say momentnet: PARAS's code path
res["sigl_info"] = fit_info
json.dump(res, open(OUT / f"{tag}.json", "w"))
json.dump(dict(arm=ARM, dataset=dataset, seed=SEED, tag=tag, split=os.environ["SPLIT"], graphon_fit="sigl",
               graphs=fh["diagnostics"]), open(OUT / f"{tag}_positions.json", "w"), indent=1)
print(f"[dd_sigl] wrote {OUT / tag}.json and _positions.json", flush=True)
