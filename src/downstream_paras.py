"""Downstream test: do EM-inferred node positions, in place of the Fiedler rank, make the graphon-prior generator (PARAS,
~/repos/paras) generate better graphs? PARAS is used as a library and is not changed: this driver patches one function in
memory (paras.sampler.train_denoiser) and then runs PARAS's own driver, scripts/run_experiment.py, as is.

What the arms change. PARAS fits W by moment matching (MomentNet), which never sees node positions, then sorts W by its
Fiedler vector and scales it to the training density. Training graphs then need a position for every node, so the
denoiser's prior features read W at the right place; generated graphs use evenly spaced positions. So the arms share W
(same seed, same fit) and differ only in the training graphs' positions, which only the denoiser's training sees:
  fiedler   PARAS's default: latent_positions(n, R)[Fiedler rank]
  degree    PARAS's ablation (ORDER=degree): W sorted by degree and degree-rank positions, so W differs from the others
  em_rank   soft EM under the fitted W (R = 64 cells; ITERS 40 damped mean-field passes from the Fiedler, degree and angular
            starts, the start kept by the log-likelihood under W of its MAP cells, as in confirm.py), the nodes ordered by MAP
            cell (ties by posterior mean) and placed like the Fiedler arm: latent_positions(n, R)[EM rank]. Only the order
            differs from the fiedler arm
  em_map    the same E step, each node at its MAP cell, u = a / (R - 1) (the 10-12 ORDER=em hook's convention: nodes share
            cells, the prior reads W exactly at the cell)
The E step sees no truth. Diagnostics per training graph (written beside the result): the start chosen, and the mean
log-likelihood per pair under W of the em, fiedler and degree positions (cells round(u (R - 1))), the constant graphon's
(the graph's density), and how many of the R cells the MAP placement uses.

  CUDA_VISIBLE_DEVICES=0 ARM=em_rank SEED=0 python downstream_paras.py gph_ring_n300
Environment: ARM (fiedler | degree | em_rank | em_map), SEED, MODE (global, the paper's rescale at every reverse step,
the default since the 11-13 amendment; off, the first run's setting), STEPS (default PARAS's 6000), PARAS (default ~/repos/paras),
SPLITS (default ~/repos/graphdiff/results), SMOKE=1 (tag suffix _smoke, a mechanics check). PARAS writes its JSON to its own gitignored results/misc/local_smoke/<tag>.json
(tag suffix _dsp, _dsp_emrank or _dsp_emmap); the result JSON and the diagnostics are copied to results/downstream/.
"""
import json, os, runpy, shutil, sys, time
from pathlib import Path

import numpy as np
import torch

SRC = Path(__file__).resolve().parent            # src/: the scripts
ROOT = SRC.parent                                  # the repo: results/, writeup/, data/
PARAS = Path(os.environ.get("PARAS", Path.home() / "repos/paras"))
SPLITS = Path(os.environ.get("SPLITS", Path.home() / "repos/graphdiff/results"))
OUT = ROOT / "results/downstream"
ITERS, DAMP, SIGMA0 = 40, 0.5, 0.05

dataset = sys.argv[1]
ARM = os.environ.get("ARM", "fiedler"); assert ARM in ("fiedler", "degree", "em_rank", "em_map"), ARM
os.environ["ORDER"] = "degree" if ARM == "degree" else "fiedler"     # em arms: W sorted by Fiedler, as in the fiedler arm
os.environ["SUFFIX"] = "_dsp" + {"em_rank": "_emrank", "em_map": "_emmap"}.get(ARM, "") + ("_smoke" if os.environ.get("SMOKE") else "")
os.environ.setdefault("DENSITY", "draw"); os.environ.setdefault("KAPPA", "4")     # the settings of PARAS's synthetic and DD rows
split = SPLITS / f"{dataset}_split3.pkl"
assert split.exists(), split
os.environ["SPLIT"] = str(split)
sys.path.insert(0, str(PARAS))

import networkx as nx                                                     # noqa: E402
import scipy.sparse as sp                                                 # noqa: E402
import paras.sampler as sampler                                           # noqa: E402
from paras.graphon import P_MAX, latent_positions                        # noqa: E402
from paras.positions import degree_rank, fiedler_rank                     # noqa: E402


def angular_rank(g):
    """Nodes sorted by the angle of the 2nd and 3rd eigenvectors of D^-1/2 A D^-1/2 (em_explore.py's angular start)."""
    n = g.number_of_nodes()
    A = nx.to_scipy_sparse_array(g, nodelist=range(n), format="csr").astype(np.float64)
    d = np.asarray(A.sum(1)).ravel(); d[d == 0] = 1
    N = (sp.diags(1 / np.sqrt(d)) @ A @ sp.diags(1 / np.sqrt(d))).toarray()
    vals, vecs = np.linalg.eigh(N)
    idx = np.argsort(vals)[::-1]
    ang = np.arctan2(vecs[:, idx[2]], vecs[:, idx[1]])
    rank = np.empty(n, dtype=np.int64); rank[np.argsort(ang)] = np.arange(n)
    return rank


def adjacency(g, device):
    n = g.number_of_nodes()
    A = torch.zeros(n, n, device=device)
    e = torch.as_tensor(np.array(g.edges(), dtype=np.int64).reshape(-1, 2), device=device)
    e = e[e[:, 0] != e[:, 1]]
    A[e[:, 0], e[:, 1]] = 1; A[e[:, 1], e[:, 0]] = 1
    return A


def loglik(A, cells, log_on, log_off):
    """Mean log-likelihood per pair i < j of A at the given cells under W."""
    L = torch.where(A > 0, log_on[cells][:, cells], log_off[cells][:, cells])
    n = A.size(0)
    return float((L.sum() - L.diagonal().sum()) / (n * (n - 1)))


def em_fit(g, W, device):
    """Soft EM under W from three starts; returns (MAP cells, posterior mean, start, loglik per start)."""
    R, n = W.size(0), g.number_of_nodes()
    cand = torch.linspace(0, 1, R, device=device)
    Wp = W.to(device).float().clamp(1e-12, P_MAX)
    log_on, log_off = torch.log(Wp), torch.log1p(-Wp)
    A = adjacency(g, device)
    obs = 1 - torch.eye(n, device=device)
    best, lls = None, {}
    for start, rank_fn in (("fiedler", fiedler_rank), ("degree", degree_rank), ("angular", angular_rank)):
        u0 = (torch.as_tensor(rank_fn(g), device=device).float() + 0.5) / n
        r = torch.exp(-((cand[None, :] - u0[:, None]) ** 2) / (2 * SIGMA0 ** 2)); r = r / r.sum(1, keepdim=True)
        for _ in range(ITERS):
            S = (A @ r) @ (log_on - log_off).T + (obs @ r) @ log_off.T
            r = DAMP * r + (1 - DAMP) * torch.softmax(S, 1)
        a = r.argmax(1)
        lls[start] = loglik(A, a, log_on, log_off)
        if best is None or lls[start] > best[0]:
            best = (lls[start], start, a, r @ cand)
    return best[2], best[3], best[1], lls, A, log_on, log_off


diagnostics = []


def patched_train_denoiser(train, prior, cfg, device, positions, log=print):
    """Places every training graph once, before training (no RNG is drawn), then calls PARAS's train_denoiser."""
    t0 = time.time()
    placed = {}
    for k, g in enumerate(train):
        R, n = cfg.R, g.number_of_nodes()
        base = latent_positions(n, R, device)
        a, mean, start, lls, A, log_on, log_off = em_fit(g, prior.W, device)
        if ARM == "em_rank":
            order = np.lexsort((mean.cpu().numpy(), a.cpu().numpy()))      # by MAP cell, ties by posterior mean
            rank = np.empty(n, dtype=np.int64); rank[order] = np.arange(n)
            u = base[torch.as_tensor(rank, device=device)]
        elif ARM == "em_map":
            u = a.float() / (R - 1)
        else:
            u = positions(g, R, device)
        cells = lambda v: (v * (R - 1)).round().long()                    # noqa: E731
        fied = base[torch.as_tensor(fiedler_rank(g), device=device)]
        deg = base[torch.as_tensor(degree_rank(g), device=device)]
        p = float(A.sum() / (n * (n - 1)))                                 # the graph's own density: the constant graphon's fit
        occupied = torch.bincount(a, minlength=R)
        diagnostics.append(dict(graph=k, n=n, start=start, ll_starts=lls, ll_used=loglik(A, cells(u), log_on, log_off),
                                ll_fiedler=loglik(A, cells(fied), log_on, log_off), ll_degree=loglik(A, cells(deg), log_on, log_off),
                                ll_const=p * np.log(p) + (1 - p) * np.log1p(-p) if 0 < p < 1 else 0.0,
                                map_cells_used=int((occupied > 0).sum()), map_max_cell_share=float(occupied.max() / n)))
        placed[id(g)] = u
    log(f"[downstream] {ARM}: placed {len(train)} training graphs in {time.time() - t0:.1f}s; starts "
        f"{ {s: sum(d['start'] == s for d in diagnostics) for s in ('fiedler', 'degree', 'angular')} }; mean ll/pair used "
        f"{np.mean([d['ll_used'] for d in diagnostics]):.5f} fiedler {np.mean([d['ll_fiedler'] for d in diagnostics]):.5f} "
        f"degree {np.mean([d['ll_degree'] for d in diagnostics]):.5f} EM MAP {np.mean([max(d['ll_starts'].values()) for d in diagnostics]):.5f} "
        f"constant {np.mean([d['ll_const'] for d in diagnostics]):.5f}; MAP cells used {np.mean([d['map_cells_used'] for d in diagnostics]):.1f}/{cfg.R}", flush=True)
    return _train_denoiser(train, prior, cfg, device, lambda g, R, dev: placed[id(g)], log=log)


_train_denoiser = sampler.train_denoiser
sampler.train_denoiser = patched_train_denoiser     # run_experiment.py imports it by name after this

MODE = os.environ.get("MODE", "global"); assert MODE in ("global", "off"), MODE   # global: the paper's rescale (amendment 11-13)
sys.argv = [str(PARAS / "scripts/run_experiment.py"), dataset, "graphon", "2", os.environ.get("STEPS", "6000"), MODE]
ns = runpy.run_path(str(PARAS / "scripts/run_experiment.py"), run_name="__main__")
OUT.mkdir(parents=True, exist_ok=True)
tag = ns["tag"]
shutil.copy(ns["OUT"], OUT / f"{tag}.json")
json.dump(dict(arm=ARM, dataset=dataset, seed=int(os.environ.get("SEED", 0)), tag=tag, graphs=diagnostics),
          open(OUT / f"{tag}_positions.json", "w"), indent=1)
print(f"[downstream] wrote {OUT / tag}.json and _positions.json", flush=True)
