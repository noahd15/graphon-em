"""Checks of the node-order fix (amendment 2026-11-01): synthetic graphs are relabelled by a random pi before any method
sees them, and scoring reads the truth from the graph (em_positions.py's relabel). Plain asserts, per family:
  draws     confirm.py's sampler gives the same graph as before the fix once pi is undone, and leaves rng where it was
  mask      the hold-out mask hides the same pairs as before the fix
  splits    em_positions.py's split graphs are the graphdiff split's graphs once pi is undone
  truth     the true positions score e = 0 and pair error 0, rank correlation 1
  labels    positions read off the node labels, (i + 0.5) / n, score at chance: inside the 1-99% range of random
            permutations, far from the truth; before the fix the same readout scores e = 0 (so the test can fail)
  ./run.sh test_relabel.py                 (all four families; or name datasets)
"""
import sys
from pathlib import Path
import networkx as nx
import numpy as np
import torch

SRC = Path(__file__).resolve().parent.parent / "src"   # src/: the scripts
ROOT = SRC.parent                                  # the repo: results/, writeup/, data/
DATASETS = sys.argv[1:] or ["gph_sbm5_n300", "gph_ring_n300", "gph_smooth_decay_n300", "gph_powerlaw_n300"]
PERMS = 200


def load(dataset):
    lib = (SRC / "confirm.py").read_text().split("\nt0 = time.time()")[0]
    sys.argv = [str(SRC / "confirm.py"), dataset]
    cs = {"__name__": "confirm_lib", "__file__": str(SRC / "confirm.py")}
    exec(compile(lib, str(SRC / "confirm.py"), "exec"), cs)
    return cs


def edges(g):
    return sorted(tuple(sorted(e)) for e in g.edges())


for dataset in DATASETS:
    cs = load(dataset)
    E = cs["ns"]["ns"]
    n, family, W_true, sg = cs["n"], cs["family"], cs["W_true"], cs["sg"]
    sample_graph, prepare, sq_errors, onehot, p_true, score = tuple(cs[k] for k in "sample_graph prepare sq_errors onehot p_true".split()) + (E["score"],)
    w = sg.graphon(family)
    seed = (0, sg.names().index(family))

    # draws: the same graph as the unrelabelled sampler, and the same rng stream after it
    rng_new, rng_old = np.random.default_rng(seed), np.random.default_rng(seed)
    h = sample_graph(w, n, 10.0, rng_new)
    relabel = cs["relabel"]; cs["relabel"] = lambda g, rng: g
    g = sample_graph(w, n, 10.0, rng_old)
    cs["relabel"] = relabel
    pi = h.graph["perm"]; inv = np.argsort(pi)
    assert not np.array_equal(pi, np.arange(n))
    assert edges(nx.relabel_nodes(h, dict(enumerate(inv)))) == edges(g), "draw differs from the old sampler"
    assert rng_new.random() == rng_old.random(), "relabelling moved the sampler's stream"
    assert np.allclose(h.graph["t"][pi], (np.arange(n) + 0.5) / n)

    # mask: the same hidden pairs, carried through pi
    _, _, x_new = prepare(h, torch.Generator().manual_seed(0), True)
    _, _, x_old = prepare(g, torch.Generator().manual_seed(0), True)
    hid_new = x_new["hidden"] | x_new["hidden"].T; hid_old = x_old["hidden"] | x_old["hidden"].T
    assert torch.equal(hid_new, hid_old[torch.as_tensor(inv)][:, torch.as_tensor(inv)]), "mask differs"

    # splits: em_positions.py's graphs are the split's, relabelled
    split = E["load_split"](dataset)[1]
    for s, r in zip(split, E["test"]):
        assert edges(nx.relabel_nodes(r, dict(enumerate(np.argsort(r.graph["perm"]))))) == edges(s), "split graph differs"

    # truth and labels on a relabelled draw
    A, obs, extra = prepare(h, torch.Generator().manual_seed(0), True)
    t = dict(A=A, obs=obs, **extra)
    P = p_true(t)
    e = lambda u: np.sqrt(np.divide(*sq_errors(onehot(u), P)))
    e_truth, (pe_truth, rho_truth, _) = e(t["tru"]), score(t, t["tru"], W_true)
    assert e_truth < 1e-6 and pe_truth < 1e-6 and rho_truth > 1 - 1e-6, (e_truth, pe_truth, rho_truth)

    labels = (torch.arange(n) + 0.5) / n
    e_lab, (pe_lab, rho_lab, _) = e(labels), score(t, labels, W_true)
    g_perm = torch.Generator().manual_seed(1)
    null = np.array([(e(labels[p]), *score(t, labels[p], W_true)[:2]) for p in (torch.randperm(n, generator=g_perm) for _ in range(PERMS))])
    lo, hi = np.quantile(null, [0.01, 0.99], axis=0)
    for name, v, j in (("e", e_lab, 0), ("pair error", pe_lab, 1), ("|rho|", rho_lab, 2)):
        assert lo[j] <= v <= hi[j], f"{dataset}: label order {name} {v:.3f} outside the permutation range [{lo[j]:.3f}, {hi[j]:.3f}]"
    assert e_lab > 0.2, e_lab

    # before the fix the label readout is the truth (scored against the unrelabelled graph's truth, by label)
    assert np.sqrt(np.divide(*sq_errors(onehot(labels), p_true(dict(tru=labels))))) < 1e-6

    print(f"{dataset}: ok   truth e {e_truth:.1e}, pair error {pe_truth:.1e}, |rho| {rho_truth:.3f};   label order e {e_lab:.3f}, "
          f"pair error {pe_lab:.3f}, |rho| {rho_lab:.3f}   (random perms: e {null[:, 0].mean():.3f} [{lo[0]:.3f}, {hi[0]:.3f}], "
          f"|rho| {null[:, 2].mean():.3f} [{lo[2]:.3f}, {hi[2]:.3f}])", flush=True)
print("all ok")
