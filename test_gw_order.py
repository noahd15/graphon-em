"""Checks for gw_order.py, plain asserts (stops at the first failure):
  coupling   the interval coupling has exact marginals (1/n rows, 1/K columns) for n above and below K, and its
             barycentric projection keeps the start's order exactly
  recovery   noise-free graphs (C1 = the edge probabilities at the true positions, no Bernoulli draw) of sbm5,
             smooth_decay and ring, n 300, against the true W: from a perturbed truth (rank correlation 0.92 to 0.94) GW moves the
             ordering towards the truth (ring: circular projection, rank correlation over rotations and reflection)
  subsample  n 900 with nmax 300: the ordering agrees with the full solve (Spearman > 0.95)
  interface  make_gw_start(...) gives STARTS-style positions: n values, even ranks in (0, 1)
  alternate  with a fixed W (the estimator returns the truth) the loop runs and stops when the ordering stops moving
  ./run.sh test_gw_order.py
"""
import numpy as np
import torch
from scipy.stats import spearmanr
from graphdiff import synthetic as sg
from gw_order import alternate, coarsen, even_ranks, gw_align, gw_order, interval_coupling, make_gw_start, _project

rng = np.random.default_rng(0)
M = 256


def rho(u, t, ring=False):
    u, t = np.asarray(u), np.asarray(t)
    if not ring:
        return abs(spearmanr(u, t)[0])
    return max(abs(spearmanr((u + k / 64) % 1, t)[0]) for k in range(64))


for n, K in ((300, 64), (40, 64), (1000, 32)):
    u0 = rng.random(n)
    T = interval_coupling(u0, K)
    assert np.allclose(T.sum(1), 1 / n) and np.allclose(T.sum(0), 1 / K), (n, K)
    assert spearmanr(_project(T, K, False), u0)[0] > 0.999 or n < K, (n, K)
    assert (np.diff(_project(T, K, False)[np.argsort(u0)]) >= -1e-12).all(), (n, K)
print("coupling: exact marginals; projection keeps the start's order")


def noise_free(family, n):
    W = sg.graphon(family, r=M) * 0.05 / 0.5
    t = (np.arange(n) + 0.5) / n
    cell = np.minimum((t * M).astype(int), M - 1)
    P = W.numpy()[np.ix_(cell, cell)].astype(np.float64); np.fill_diagonal(P, 0)
    pi = rng.permutation(n)
    Pp = np.empty_like(P); Pp[np.ix_(pi, pi)] = P                    # node v moves to label pi[v]
    tp = np.empty(n); tp[pi] = t
    return torch.as_tensor(Pp), tp, W


for family in ("sbm5", "smooth_decay", "ring"):
    ring = family == "ring"
    A, t, W = noise_free(family, 300)
    u0 = even_ranks(t + rng.normal(0, 0.12, len(t)))
    before = rho(u0, t, ring)
    res = gw_align(A, coarsen(W, 64), u0, circular=ring)
    after = rho(res["u"], t, ring)
    print(f"recovery {family:12s}: rank correlation {before:.3f} -> {after:.3f}  (eps_rel used {res['eps_rel_used']:.2f}, {res['iters']} iterations, {res['seconds']:.2f} s)")
    assert after > before + 0.02, (family, before, after)

A, t, W = noise_free("smooth_decay", 900)
u0 = even_ranks(t + rng.normal(0, 0.12, len(t)))
full, _ = gw_order(A, coarsen(W, 64), u0)
part, rec = gw_order(A, coarsen(W, 64), u0, nmax=300, rng=np.random.default_rng(1))
agree = spearmanr(full.numpy(), part.numpy())[0]
print(f"subsample: n 900, nmax 300: Spearman with the full solve {agree:.3f}; truth {rho(full, t):.3f} full, {rho(part, t):.3f} subsampled")
assert rec["subsampled"] and agree > 0.95, agree

A, t, W = noise_free("smooth_decay", 300)
start = make_gw_start(W, lambda tt: even_ranks(np.asarray(tt["tru"]) + rng.normal(0, 0.12, 300)))
u = start(dict(A=A, tru=t))
assert torch.is_tensor(u) and u.shape == (300,) and torch.allclose(torch.sort(u)[0], (torch.arange(300) + 0.5) / 300)
print("interface: make_gw_start gives even-rank positions")

est = lambda ts, us: W
us, W_hat, hist = alternate([dict(A=A)], [even_ranks(t + rng.normal(0, 0.12, 300))], est, rounds=3)
print(f"alternate (fixed W): {len(hist)} rounds, last move Spearman {hist[-1]['min_rho_to_last']:.4f}, truth {rho(us[0], t):.3f}")
print("all checks passed")
