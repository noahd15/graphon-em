"""Final report, item 4 (H3 confirmatory): the per-seed data splits PARAS reads (PROTOCOL_final.md, fixed before the run).
Every graph is relabelled by its own random permutation, because the stored splits keep node i at its true position
(synthetic) or chain index (DD), and PARAS's degree_rank breaks ties by label (the 11-01 leak, here on the PARAS side).
  dd          a fresh split per seed: the 1,178 graphs of graphdiff's dd_split3.pkl (train + val + test) shuffled by the seed,
              then cut 824 / 118 / 236 as the original
  synthetic   fresh draws per seed (the default, SYNTH=fresh, as the protocol fixes): 64 / 8 / 16 new graphs of n 300 at
              average degree 10 from confirm.py's sampler (graphdiff's split sampler), the sizes of graphdiff's split
              (SYNTH=relabel instead keeps graphdiff's split graphs, relabelled; not used)
Writes results/final_h3/splits/<dataset>_split3_s<seed>.pkl (gitignored, rebuilt exactly by this script) and the generator
seeds of every split to results/final_h3/splits_manifest.json.
  ./run.sh final_h3_splits.py            (seeds 5-9, all five datasets)
"""
import json, os, pickle, zlib
from pathlib import Path
import networkx as nx
import numpy as np

SRC = Path(__file__).resolve().parent            # src/: the scripts
ROOT = SRC.parent                                  # the repo: results/, writeup/, data/
SPLITS = Path(os.environ.get("SPLITS", Path.home() / "repos/graphdiff/results"))
OUT = ROOT / os.environ.get("H3_DIR", "results/final_h3") / "splits"   # H3_DIR: results/final_h3_more for the 20-seed rerun
DATASETS = ["gph_sbm5_n300", "gph_ring_n300", "gph_smooth_decay_n300", "gph_powerlaw_n300", "dd"]
SEEDS = [int(s) for s in os.environ.get("SEEDS_H3", "5,6,7,8,9").split(",")]
SYNTH = os.environ.get("SYNTH", "fresh"); assert SYNTH in ("relabel", "fresh"), SYNTH


def relabel(g, rng):
    """Node v (in g's node order) becomes pi[v]; structure only, nodes 0..n-1 inserted in order."""
    g = nx.convert_node_labels_to_integers(g)
    n = g.number_of_nodes(); pi = rng.permutation(n)
    h = nx.Graph(); h.add_nodes_from(range(n))
    h.add_edges_from((int(pi[u]), int(pi[v])) for u, v in g.edges() if u != v)
    return h


def fresh_synthetic(family, seed, sizes):
    """64 / 8 / 16 new graphs from confirm.py's sampler (graphdiff's split sampler, average degree 10 at n 300)."""
    import torch  # noqa: F401  (confirm.py's sampler needs it)
    from graphdiff import synthetic as sg
    src = (SRC / "confirm.py").read_text()
    ns = {"__name__": "confirm_sampler"}
    exec(compile("import networkx as nx\nimport numpy as np\nimport torch\nimport torch.nn.functional as F\n"
                 + src[src.index("def sample_graph"):src.index("def onehot")], "confirm.py", "exec"), ns)
    ns["relabel"] = lambda g, rng: g            # relabelled below, like every other graph
    rng = np.random.default_rng((seed, zlib.crc32(family.encode())))
    w = sg.graphon(family)
    return {part: [ns["sample_graph"](w, 300, 10.0, rng) for _ in range(k)] for part, k in sizes.items()}


OUT.mkdir(parents=True, exist_ok=True)
manifest_path = OUT.parent / "splits_manifest.json"
manifest = json.load(open(manifest_path)) if manifest_path.exists() else {}
for ds in DATASETS:
    base = pickle.load(open(SPLITS / f"{ds}_split3.pkl", "rb"))
    sizes = {part: len(base[part]) for part in ("train", "val", "test")}
    for seed in SEEDS:
        rng = np.random.default_rng((seed, zlib.crc32(ds.encode())))
        if ds == "dd":
            pool = base["train"] + base["val"] + base["test"]
            order = rng.permutation(len(pool))
            parts, at = {}, 0
            for part in ("train", "val", "test"):
                parts[part] = [pool[k] for k in order[at:at + sizes[part]]]; at += sizes[part]
        elif SYNTH == "fresh":
            parts = fresh_synthetic(ds.split("_", 1)[1].rsplit("_n", 1)[0], seed, sizes)
        else:
            parts = {part: list(base[part]) for part in ("train", "val", "test")}
        split = {part: [relabel(g, rng) for g in gs] for part, gs in parts.items()}
        pickle.dump(split, open(OUT / f"{ds}_split3_s{seed}.pkl", "wb"))
        crc_ds = zlib.crc32(ds.encode())
        manifest[f"{ds}_s{seed}"] = dict(
            dataset=ds, seed=seed, sizes={p: len(v) for p, v in split.items()},
            source="dd_split3.pkl pooled (train + val + test), shuffled and cut" if ds == "dd" else
                   ("fresh draws, confirm.py's sampler (graphdiff's split sampler), n 300, average degree 10" if SYNTH == "fresh" else "graphdiff split, relabelled"),
            draw_generator=None if ds == "dd" or SYNTH != "fresh" else f"np.random.default_rng(({seed}, zlib.crc32({ds.split('_', 1)[1].rsplit('_n', 1)[0]!r}))) = ({seed}, {zlib.crc32(ds.split('_', 1)[1].rsplit('_n', 1)[0].encode())})",
            shuffle_and_relabel_generator=f"np.random.default_rng(({seed}, zlib.crc32({ds!r}))) = ({seed}, {crc_ds})",
            mean_nodes=float(sum(g.number_of_nodes() for g in split["train"]) / len(split["train"])),
            mean_degree=float(sum(2 * g.number_of_edges() / g.number_of_nodes() for g in split["train"]) / len(split["train"])))
        json.dump(manifest, open(manifest_path, "w"), indent=1)
        print(f"{ds} seed {seed}: " + " / ".join(f"{p} {len(v)}" for p, v in split.items()) + f" ({SYNTH if ds != 'dd' else 'fresh'})", flush=True)
