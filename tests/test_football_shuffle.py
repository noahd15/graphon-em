"""No method may see the conferences (football_data.py). Plain asserts on the seasons exactly as confirm_football.py hands
them to the methods (confirm_football.split: shuffled, prepared, train and test, seeds 0-4):
  relabel   the prepared season is the season graph relabelled by its permutation: undoing it gives the season's edges
            and conference blocks back; not the identity
  labels    conferences read off the labels the methods see (1-D k-means, k = 10, on (label + 0.5) / n; and the fraction of
            edges joining labels within BAND) are at chance: pooled over seasons and seeds, distributed as under fresh random
            permutations (means within 4 standard errors, two-sample KS p > 0.001). Positive control: the same readouts on
            the season relabelled in conference order are near the truth (ARI > 0.7: k-means on evenly
            spaced labels cuts near-equal chunks, conferences have 10-14 teams), so the test can fail
  ties      degree_rank breaks ties by label (degrees are integers 9-13, so ties are many): its conference ARI on the
            methods' graph matches a fresh shuffle; on the conference-ordered graph ties hand over the conference order
  record    confirm_football.split reproduces the train seasons results/confirm_football.json records
  ./run.sh test_football_shuffle.py
"""
import json, sys
from pathlib import Path
import networkx as nx
import numpy as np
from scipy import stats
from sklearn.metrics import adjusted_rand_score

SRC = Path(__file__).resolve().parent.parent / "src"   # src/: the scripts
ROOT = SRC.parent                                  # the repo: results/, writeup/, data/
sys.path.insert(0, str(SRC))
sys.argv = [str(Path(__file__).resolve())]
import confirm_football as cf
from football_data import SEASONS, season_graph, set_truth, shuffle

SEEDS, NULL, BAND = range(5), 20, 6
rec = json.load(open(ROOT / "results/confirm_football.json")) if (ROOT / "results/confirm_football.json").exists() else None
graphs = {y: season_graph(y) for y in SEASONS}


def conf_ari(pos, block, ok):
    y = block[ok]
    return float(adjusted_rand_score(y, cf.kmeans_1d(np.asarray(pos, dtype=np.float64)[ok], len(np.unique(y)))))


def band(edges, labels):
    return float(np.mean([abs(labels[u] - labels[v]) <= BAND for u, v in edges]))


def same_law(x, y, name):
    x, y = np.asarray(x), np.asarray(y)
    se = np.sqrt(x.var(ddof=1) / len(x) + y.var(ddof=1) / len(y))
    ks = stats.ks_2samp(x, y).pvalue
    assert abs(x.mean() - y.mean()) < 4 * se and ks > 1e-3, f"{name}: {x.mean():.4f} vs null {y.mean():.4f} (se {se:.4f}, KS p {ks:.2g})"
    return f"{x.mean():.3f} (null {y.mean():.3f}, KS p {ks:.2f})"


lab_ari, lab_band, null_ari, null_band, deg_ari, deg_null, ctrl_ari, ctrl_band, ctrl_deg = ([] for _ in range(9))
for seed in SEEDS:
    lay, train, tests = cf.split(seed, graphs)
    if rec is not None:
        assert rec["meta"][seed]["train"] == [t["year"] for t in train], "split differs from the recorded run"
    null_rng = np.random.default_rng((seed, 99))
    for t in train + tests:
        y, n = t["year"], t["n"]
        g = set_truth(graphs[y], lay)
        pi = np.random.default_rng((seed, y)).permutation(n)          # football_data.shuffle's first draw
        A = t["A_full"].numpy()
        assert A.sum() / 2 == g.number_of_edges() and all(A[pi[u], pi[v]] == 1 for u, v in g.edges()), "not the season relabelled"
        assert (t["block"][pi] == g.graph["block"]).all(), "conference blocks not carried through the permutation"
        assert not np.array_equal(pi, np.arange(n)), "identity permutation"
        h = nx.Graph(); h.add_nodes_from(range(n)); h.add_edges_from(zip(*np.nonzero(np.triu(A, 1))))
        ok, block = t["ok"], t["block"]
        lab_ari.append(conf_ari((np.arange(n) + 0.5) / n, block, ok)); lab_band.append(band(h.edges(), np.arange(n)))
        deg_ari.append(conf_ari(cf.E["degree_rank"](t["g_obs"]).astype(np.float64), block, ok))
        for _ in range(NULL):
            f = shuffle(g, null_rng)
            null_ari.append(conf_ari((np.arange(n) + 0.5) / n, f.graph["block"], ~f.graph["indep"]))
            null_band.append(band(f.edges(), np.arange(n)))
            deg_null.append(conf_ari(cf.E["degree_rank"](f).astype(np.float64), f.graph["block"], ~f.graph["indep"]))
        # positive control: the same season relabelled in conference order (by the truth t)
        order = np.argsort(g.graph["t"], kind="stable"); new = np.empty(n, dtype=np.int64); new[order] = np.arange(n)
        c = nx.Graph(); c.add_nodes_from(range(n)); c.add_edges_from((new[u], new[v]) for u, v in g.edges())
        cb, cok = g.graph["block"][order], ~g.graph["indep"][order]
        ctrl_ari.append(conf_ari((np.arange(n) + 0.5) / n, cb, cok)); ctrl_band.append(band(c.edges(), np.arange(n)))
        ctrl_deg.append(conf_ari(cf.E["degree_rank"](c).astype(np.float64), cb, cok))
assert np.mean(ctrl_ari) > 0.7, f"positive control: conference-order labels give ARI {np.mean(ctrl_ari):.3f}; the label check cannot fail"
s1 = same_law(lab_ari, null_ari, "label ARI")
s2 = same_law(lab_band, null_band, "label band fraction")
s3 = same_law(deg_ari, deg_null, "degree-rank ARI")
assert np.mean(ctrl_deg) > np.mean(deg_null) + 0.05, f"degree-rank ties do not leak on the conference-ordered graph ({np.mean(ctrl_deg):.3f}); the tie check cannot fail"
print(f"{len(lab_ari)} prepared seasons (seeds {list(SEEDS)}): relabel ok;  label ARI {s1} (conference order {np.mean(ctrl_ari):.3f});  "
      f"band fraction |i-j|<={BAND} {s2} (conference order {np.mean(ctrl_band):.3f});  degree-rank ARI {s3} (conference order, ties by label: {np.mean(ctrl_deg):.3f})")
print("all ok" + ("" if rec is not None else "  (no results/confirm_football.json yet: the record check was skipped)"))
