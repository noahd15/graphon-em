"""The DD node order is the answer key (dd_data.py), so no method may see it. Plain asserts on the graphs exactly as
confirm_dd.py hands them to the methods (confirm_dd.split: shuffled, prepared, every bucketed graph, seeds 0-2):
  relabel   the prepared graph is the DD graph relabelled: undoing the permutation (read off the truth) gives its edges back,
            and the truth is (ID rank + 0.5) / n
  labels    positions read off the labels the methods see, (label + 0.5) / n, are at chance: |Spearman| with the truth and
            the fraction of edges joining labels within 4 are distributed as under a fresh random permutation (mean within
            4 standard errors, two-sample KS p > 0.001); before the shuffle the same readout is the truth (|Spearman| 1,
            band fraction ~0.46), so the test can fail
  ties      degree_rank breaks ties by label (DD degrees are small integers, so ties are many): its |Spearman| with the truth
            on the methods' graph matches a fresh shuffle, not the unshuffled graph's (where ties hand over the chain order)
  record    confirm_dd.split reproduces the train graphs results/confirm_dd.json records, so this tests the run's inputs
  ./run.sh test_dd_shuffle.py
"""
import json, sys
from pathlib import Path
import networkx as nx
import numpy as np
from scipy import stats

SRC = Path(__file__).resolve().parent.parent / "src"   # src/: the scripts
ROOT = SRC.parent                                  # the repo: results/, writeup/, data/
sys.path.insert(0, str(SRC))
import confirm_dd as cd
from dd_data import BUCKETS, BAND, band_fraction, bucket_of, load_dd, shuffle

SEEDS = (0, 1, 2)
rec = json.load(open(ROOT / "results/confirm_dd.json")) if (ROOT / "results/confirm_dd.json").exists() else None
dd = load_dd()


def rho(a, b):
    return abs(float(stats.spearmanr(a, b)[0]))


def same_law(x, y, name):
    """x (the methods' graphs) against y (a fresh random permutation of the same graphs): means within 4 SE, KS p > 0.001."""
    x, y = np.asarray(x), np.asarray(y)
    se = np.sqrt(x.var(ddof=1) / len(x) + y.var(ddof=1) / len(y))
    ks = stats.ks_2samp(x, y).pvalue
    assert abs(x.mean() - y.mean()) < 4 * se and ks > 1e-3, f"{name}: {x.mean():.4f} vs null {y.mean():.4f} (se {se:.4f}, KS p {ks:.2g})"
    return f"{x.mean():.3f} (null {y.mean():.3f}, KS p {ks:.2f})"


for b, (lo, hi) in enumerate(BUCKETS):
    graphs = [g for g in dd if bucket_of(g.number_of_nodes()) == b]
    for seed in SEEDS:
        idx, n_train, train, tests = cd.split(b, graphs, seed)
        if rec is not None:
            meta = rec["buckets"][f"{lo}-{hi - 1}"]["meta"][seed]
            assert meta["train_graphs"] == [int(k) for k in idx[:n_train]], "split differs from the recorded run"
        prepared = [(int(k), t) for k, t in zip(idx[:n_train], train)] + tests
        null_rng = np.random.default_rng((seed, b, 99))
        lab_rho, lab_band, null_rho, null_band, deg_rho, deg_rho_null, deg_rho_raw = [], [], [], [], [], [], []
        for k, t in prepared:
            g, n, tru = graphs[k], t["n"], np.asarray(t["tru"], dtype=np.float64)
            ids = np.rint(tru * n - 0.5).astype(int)                     # the node's DD ID rank, read off the truth
            # relabel: a pure relabelling of the DD graph, truth = (ID rank + 0.5) / n
            assert sorted(ids.tolist()) == list(range(n)) and np.allclose(tru, (ids + 0.5) / n)
            A = t["A_full"].numpy()
            back = {(min(ids[i], ids[j]), max(ids[i], ids[j])) for i, j in zip(*np.nonzero(np.triu(A, 1)))}
            assert back == {(min(u, v), max(u, v)) for u, v in g.edges()}, "prepared graph is not the DD graph relabelled"
            assert not np.array_equal(ids, np.arange(n)), "identity permutation"
            # labels: the methods' label order against the truth, and a fresh random permutation as the null
            labels = np.arange(n)
            lab_rho.append(rho(labels, tru))
            h = nx.Graph(); h.add_nodes_from(range(n)); h.add_edges_from(zip(*np.nonzero(np.triu(A, 1))))
            lab_band.append(band_fraction(h))
            p = null_rng.permutation(n)
            null_rho.append(rho(p, ids)); null_band.append(band_fraction(g, p))
            # ties: degree_rank on the methods' observed graph, on a fresh shuffle of the same observed graph, unshuffled
            go = t["g_obs"]
            deg_rho.append(rho(cd.E["degree_rank"](go), tru))
            unshuf = nx.relabel_nodes(go, dict(enumerate(ids)))
            raw = nx.Graph(); raw.add_nodes_from(range(n)); raw.add_edges_from(unshuf.edges())
            deg_rho_raw.append(rho(cd.E["degree_rank"](raw), np.arange(n)))
            fresh = shuffle(raw, null_rng)
            deg_rho_null.append(rho(cd.E["degree_rank"](fresh), fresh.graph["t"]))
        # before the shuffle the label readout is the truth, so the checks below can fail
        before_band = np.mean([band_fraction(graphs[k]) for k, _ in prepared])
        assert before_band > 0.3, before_band
        s1 = same_law(lab_rho, null_rho, f"bucket {b} seed {seed} label |rho|")
        s2 = same_law(lab_band, null_band, f"bucket {b} seed {seed} label band fraction")
        s3 = same_law(deg_rho, deg_rho_null, f"bucket {b} seed {seed} degree-rank |rho|")
        leak = np.mean(deg_rho_raw)
        assert leak > np.mean(deg_rho_null) + 0.05, f"degree-rank ties do not leak on the unshuffled graph ({leak:.3f}); the tie check cannot fail"
        print(f"bucket {lo}-{hi - 1} seed {seed} ({len(prepared)} graphs): ok   label |rho| {s1};  band fraction |i-j|<={BAND} {s2} "
              f"(before shuffle {before_band:.3f});  degree-rank |rho| {s3} (unshuffled, ties by ID: {leak:.3f})", flush=True)
print("all ok" + ("" if rec is not None else "  (no results/confirm_dd.json yet: the record check was skipped)"))
