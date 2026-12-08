"""Final report, item 4: H3 confirmatory run on GPU (PROTOCOL_final.md, fixed before the run). downstream_paras.py's driver
with one new arm and per-seed relabelled splits; PARAS (~/repos/paras at e9b9eab) is used as a library and not changed.
downstream_paras.py is executed up to its patch (its imports, angular_rank, adjacency, loglik and em_fit: the same E step
as the midway run), then this file's patch replaces PARAS's train_denoiser:
  fiedler     control: PARAS's Fiedler-rank positions
  em_rank     primary: EM's order (MAP cell, ties by posterior mean) at even spacing, latent_positions(n, R)[EM rank]
  em_map      each node at its MAP cell, u = a / (R - 1)
  em_jitter   the MAP cells kept, the crowding removed: the m nodes in cell a (ordered by posterior mean) spread evenly
              across that cell in PARAS's pixel-centre convention, x = a - 1/2 + (j + 1/2) / m, clamped to [0, R - 1] as
              latent_positions clamps, u = x / (R - 1)
The split is results/final_h3/splits/<dataset>_split3_s<SEED>.pkl (final_h3_splits.py). PARAS writes its JSON to its own
gitignored results/misc/local_smoke/<tag>.json (tag suffix _fin, _fin_emrank, _fin_emmap or _fin_emjit); the JSON and the
placement diagnostics are copied to results/final_h3/.
  CUDA_VISIBLE_DEVICES=0 ARM=em_jitter SEED=5 python final_h3_paras.py gph_ring_n300
Environment: ARM, SEED (5-9), MODE (global), STEPS (6000), SMOKE=1 (tag _smoke), SPLIT (override the per-seed split).
"""
import json, os, runpy, shutil, sys, time
from pathlib import Path

SRC = Path(__file__).resolve().parent            # src/: the scripts
ROOT = SRC.parent                                  # the repo: results/, writeup/, data/
OUT = ROOT / os.environ.get("H3_DIR", "results/final_h3")   # H3_DIR: results/final_h3_more for the 20-seed rerun
dataset = sys.argv[1]
ARM = os.environ.get("ARM", "fiedler"); assert ARM in ("fiedler", "em_rank", "em_map", "em_jitter"), ARM
SEED = int(os.environ.get("SEED", 5))
os.environ["SEED"] = str(SEED)
split = Path(os.environ.get("SPLIT", OUT / f"splits/{dataset}_split3_s{SEED}.pkl")); assert split.exists(), split
os.environ["ARM"] = "em_map" if ARM == "em_jitter" else ARM     # downstream_paras.py's prefix checks ARM and sets ORDER from it
lib = (SRC / "downstream_paras.py").read_text().split("\ndiagnostics = []")[0]
dp = {"__name__": "downstream_lib", "__file__": str(SRC / "downstream_paras.py")}
sys.argv = [str(SRC / "downstream_paras.py"), dataset]
exec(compile(lib, str(SRC / "downstream_paras.py"), "exec"), dp)
os.environ["ARM"] = ARM
os.environ["SPLIT"] = str(split)                                 # after the prefix, which points SPLIT at graphdiff's split
os.environ["SUFFIX"] = "_fin" + {"em_rank": "_emrank", "em_map": "_emmap", "em_jitter": "_emjit"}.get(ARM, "") + ("_smoke" if os.environ.get("SMOKE") else "")
assert os.environ["ORDER"] == "fiedler"
np, torch, sampler, PARAS = dp["np"], dp["torch"], dp["sampler"], dp["PARAS"]
latent_positions, fiedler_rank, degree_rank, em_fit, loglik = (dp[k] for k in "latent_positions fiedler_rank degree_rank em_fit loglik".split())

diagnostics = []


def jitter(a, mean, R, device):
    """Nodes of each MAP cell spread evenly across the cell, ordered by posterior mean."""
    order = np.lexsort((mean.cpu().numpy(), a.cpu().numpy()))
    a_sorted = a.cpu().numpy()[order]
    x = np.empty(len(order))
    for cell in np.unique(a_sorted):
        idx = np.nonzero(a_sorted == cell)[0]; m = len(idx)
        x[order[idx]] = cell - 0.5 + (np.arange(m) + 0.5) / m
    return torch.as_tensor(np.clip(x, 0, R - 1) / (R - 1), dtype=torch.float32, device=device)


def patched_train_denoiser(train, prior, cfg, device, positions, log=print):
    """Places every training graph once, before training (no RNG is drawn), then calls PARAS's train_denoiser."""
    t0 = time.time()
    placed = {}
    for k, g in enumerate(train):
        R, n = cfg.R, g.number_of_nodes()
        base = latent_positions(n, R, device)
        a, mean, start, lls, A, log_on, log_off = em_fit(g, prior.W, device)
        if ARM == "em_rank":
            order = np.lexsort((mean.cpu().numpy(), a.cpu().numpy()))
            rank = np.empty(n, dtype=np.int64); rank[order] = np.arange(n)
            u = base[torch.as_tensor(rank, device=device)]
        elif ARM == "em_map":
            u = a.float() / (R - 1)
        elif ARM == "em_jitter":
            u = jitter(a, mean, R, device)
        else:
            u = positions(g, R, device)
        cells = lambda v: (v * (R - 1)).round().long()                    # noqa: E731
        fied = base[torch.as_tensor(fiedler_rank(g), device=device)]
        p = float(A.sum() / (n * (n - 1)))
        occupied = torch.bincount(a, minlength=R)
        diagnostics.append(dict(graph=k, n=n, start=start, ll_starts=lls, ll_used=loglik(A, cells(u), log_on, log_off),
                                ll_fiedler=loglik(A, cells(fied), log_on, log_off),
                                ll_const=p * np.log(p) + (1 - p) * np.log1p(-p) if 0 < p < 1 else 0.0,
                                map_cells_used=int((occupied > 0).sum()), map_max_cell_share=float(occupied.max() / n),
                                used_cells=int(torch.unique(cells(u)).numel())))
        placed[id(g)] = u
    log(f"[final_h3] {ARM}: placed {len(train)} training graphs in {time.time() - t0:.1f}s; starts "
        f"{ {s: sum(d['start'] == s for d in diagnostics) for s in ('fiedler', 'degree', 'angular')} }; mean ll/pair used "
        f"{np.mean([d['ll_used'] for d in diagnostics]):.5f} fiedler {np.mean([d['ll_fiedler'] for d in diagnostics]):.5f} "
        f"constant {np.mean([d['ll_const'] for d in diagnostics]):.5f}; MAP cells used {np.mean([d['map_cells_used'] for d in diagnostics]):.1f}/{cfg.R}", flush=True)
    return _train_denoiser(train, prior, cfg, device, lambda g, R, dev: placed[id(g)], log=log)


_train_denoiser = sampler.train_denoiser
sampler.train_denoiser = patched_train_denoiser     # run_experiment.py imports it by name after this

MODE = os.environ.get("MODE", "global"); assert MODE in ("global", "off"), MODE
sys.argv = [str(PARAS / "scripts/run_experiment.py"), dataset, "graphon", "2", os.environ.get("STEPS", "6000"), MODE]
ns = runpy.run_path(str(PARAS / "scripts/run_experiment.py"), run_name="__main__")
OUT.mkdir(parents=True, exist_ok=True)
tag = ns["tag"]
shutil.copy(ns["OUT"], OUT / f"{tag}.json")
json.dump(dict(arm=ARM, dataset=dataset, seed=SEED, tag=tag, split=str(split), graphs=diagnostics),
          open(OUT / f"{tag}_positions.json", "w"), indent=1)
print(f"[final_h3] wrote {OUT / tag}.json and _positions.json", flush=True)
