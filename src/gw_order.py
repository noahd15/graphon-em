"""Gromov-Wasserstein (GW) node ordering against a graphon, a baseline beside the degree, Fiedler, angular and EM orderings.
Library only (no run); confirm_gw.py runs it. Positions follow the STARTS convention of em_explore.py (a function of the
prepared graph t returning positions in (0, 1), evenly spaced by rank), so make_gw_start(...) can be added to STARTS.
  coupling   entropic GW (POT, ot.gromov.entropic_gromov_wasserstein, square loss, projected gradient) between the graph
             (C1 = the observed adjacency, uniform node weights) and W on a K x K grid (C2, uniform cell weights). With
             both marginals fixed, the square loss differs from -2 sum A_ij W_kl T_ik T_jl only by constants, so this is a
             balanced quadratic assignment of nodes to cells; GW is local, so the start matters
  start      G0 = the start ordering's interval coupling: the node of rank i covers [i/n, (i+1)/n), cell k covers
             [k/K, (k+1)/K), T0_ik = their overlap (exact marginals). The product coupling p q^T is a stationary point for a
             symmetric W (the gradient is constant), so GW needs a start
  epsilon    eps_rel x (mean over nodes of the spread over cells of the gradient 2 A G0 C2 at G0), so the same eps_rel means
             the same sharpness at any density or K. POT runs plain (not log-domain) Sinkhorn, which underflows below about
             eps_rel 0.3 at n = 300; a failed plan (non-finite or mass off by > 1e-5) is retried at twice epsilon (recorded)
  stopping   POT stops when ||T - T_prev||_F < tol; T's entries are ~1/(n K), so an absolute tol means a looser test at
             larger n, and tol is tol_rel x ||G0||_F instead (about 1e-7 at n 300, K 64). Checked: at n 3000 the 30
             iterations it takes give the same ordering as 300 iterations at tol 0 (Spearman 1.0000)
  position   barycentric projection of the node's coupling row onto the cell centres (k + 0.5) / K; "circular" takes the
             angle of the row's mean on the circle instead (for the ring, where a linear mean of a row that straddles 0/1
             lands in the middle); the ordering is the sort of the positions, returned as even ranks
  large n    above nmax nodes the coupling is solved on a random nmax-node subsample and every other node gets the
             entropic row update against it (softmin over cells of its GW gradient, column marginals not enforced)
  alternate  W from the current orderings (the caller's estimator, e.g. em_positions.m_step pooled over graphs), coarsened
             to K, then GW realigns every graph from its current ordering; until no graph's ordering moves (Spearman with the
             last round > tol) or a fixed number of rounds
  select     hard_loss: the GW objective at the interval coupling of a final ordering (no epsilon), to keep one of
             several starts
  barycenter (population version) ot.gromov.gromov_barycenters over graphs of any sizes, K support points, started at a
             given W so its support keeps that W's order (the barycentric projection needs ordered cells); each graph is
             then aligned to the barycenter as above
"""
import time, warnings
import numpy as np
import ot
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

K_GRID, EPS_REL, MAX_ITER, TOL_REL, RETRIES = 64, 1.0, 500, 2e-6, 6


def even_ranks(u):
    """Positions (rank + 0.5) / n of the sort of u (ties by label), as torch float32."""
    u = np.asarray(u); n = len(u)
    rank = np.empty(n, dtype=np.int64); rank[np.argsort(u, kind="stable")] = np.arange(n)
    return torch.as_tensor((rank + 0.5) / n, dtype=torch.float32)


def interval_coupling(u0, K):
    """T0 (n, K) with node of rank i on [i/n, (i+1)/n) and cell k on [k/K, (k+1)/K); rows sum to 1/n, columns to 1/K."""
    u0 = np.asarray(u0); n = len(u0)
    rank = np.empty(n, dtype=np.int64); rank[np.argsort(u0, kind="stable")] = np.arange(n)
    lo, hi, e = rank / n, (rank + 1) / n, np.arange(K + 1) / K
    return np.clip(np.minimum(hi[:, None], e[None, 1:]) - np.maximum(lo[:, None], e[None, :-1]), 0.0, None)


def coarsen(W, K):
    """M x M graphon to K x K by cell averages (M a multiple of K)."""
    W = torch.as_tensor(W, dtype=torch.float32)
    return F.avg_pool2d(W[None, None], W.shape[0] // K)[0, 0].double().numpy()


def _project(T, K, circular):
    x = (np.arange(K) + 0.5) / K
    mass = T.sum(1).clip(1e-300)
    if circular:
        z = T @ np.exp(2j * np.pi * x)
        return (np.angle(z) / (2 * np.pi)) % 1.0
    return (T @ x) / mass


def gw_align(A, C2, u0, eps_rel=EPS_REL, circular=False, nmax=None, rng=None, max_iter=MAX_ITER, tol_rel=TOL_REL):
    """Entropic GW of graph A (n x n) to C2 (K x K) from the ordering u0. Returns dict(u (projected positions), T, loss,
    eps, retries, warnings, iters, seconds, subsampled)."""
    t0 = time.time()
    A = A.double().numpy() if torch.is_tensor(A) else np.asarray(A, dtype=np.float64)
    u0 = u0.numpy() if torch.is_tensor(u0) else np.asarray(u0)
    C2 = np.asarray(C2, dtype=np.float64); n, K = A.shape[0], C2.shape[0]
    sub = None
    if nmax is not None and n > nmax:
        sub = np.sort((rng or np.random.default_rng(0)).choice(n, nmax, replace=False))
        A_full, A = A, A[np.ix_(sub, sub)]; u0_full, u0 = u0, u0[sub]
    m = A.shape[0]
    p, q = ot.unif(m), ot.unif(K)
    G0 = interval_coupling(u0, K)
    g = 2 * A @ G0 @ C2
    spread = max(float(np.mean(g.std(1))), 1e-12)
    eps, nwarn = eps_rel * spread, 0
    tol = tol_rel * float(np.linalg.norm(G0))          # POT stops on ||T - T_prev||_F, which shrinks with n K
    for retry in range(RETRIES + 1):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            with np.errstate(all="ignore"):
                T, log = ot.gromov.entropic_gromov_wasserstein(A, C2, p, q, "square_loss", epsilon=eps, symmetric=True, G0=G0,
                                                               max_iter=max_iter, tol=tol, log=True)
        nwarn += len(w)
        if np.isfinite(T).all() and abs(T.sum() - 1) < 1e-5 and np.abs(T.sum(1) * m - 1).max() < 1e-3:
            break
        eps *= 2
    else:
        raise RuntimeError(f"GW failed at epsilon {eps / 2:.3g} after {RETRIES} retries")
    u = np.empty(n)
    if sub is None:
        u = _project(T, K, circular)
    else:
        rest = np.setdiff1d(np.arange(n), sub)
        cost = (C2 ** 2) @ q - 2 * A_full[np.ix_(rest, sub)] @ T @ C2          # the GW gradient's rows (up to row constants)
        Tr = np.exp(-(cost - cost.min(1, keepdims=True)) / eps); Tr /= Tr.sum(1, keepdims=True) * n
        u[sub] = _project(T, K, circular); u[rest] = _project(Tr, K, circular)
    return dict(u=u, T=T, loss=float(log["gw_dist"]), eps=eps, tol=tol, eps_rel_used=eps / spread, retries=retry, warnings=nwarn,
                iters=10 * len(log["err"]), seconds=time.time() - t0, subsampled=sub is not None)


def hard_loss(A, C2, u):
    """-sum_ijkl A_ij C2_kl T_ik T_jl at T = the interval coupling of the ordering u: the ordering's GW objective up to
    constants, free of epsilon (an entropic plan's loss depends on its epsilon, which differs by start), lower is better."""
    A = A.double().numpy() if torch.is_tensor(A) else np.asarray(A, dtype=np.float64)
    T = interval_coupling(u.numpy() if torch.is_tensor(u) else u, C2.shape[0])
    return -float(np.sum((T.T @ A @ T) * C2))


def gw_order(A, C2, u0, **kw):
    """Even-rank positions of GW's ordering, and gw_align's record."""
    res = gw_align(A, C2, u0, **kw)
    return even_ranks(res["u"]), res


def make_gw_start(W, base, K=K_GRID, **kw):
    """A STARTS entry: t -> GW ordering of t["A"] against W (M x M, coarsened to K), started from STARTS-style base(t)."""
    WK = coarsen(W, K)
    return lambda t: gw_order(t["A"], WK, base(t), **kw)[0]


def alternate(ts, u0s, estimate, K=K_GRID, rounds=8, tol_rho=0.999, **kw):
    """Alternating refinement: W = estimate(ts, us) (M x M), GW realigns each graph from its current ordering, repeat.
    Returns (orderings, final W from them, per-round record)."""
    us, hist = [even_ranks(u) for u in u0s], []
    for k in range(rounds):
        t0 = time.time()
        WK = coarsen(estimate(ts, us), K)
        out = [gw_order(t["A"], WK, u, **kw) for t, u in zip(ts, us)]
        new = [o[0] for o in out]
        rho = [float(spearmanr(a.numpy(), b.numpy())[0]) for a, b in zip(new, us)]
        us = new
        hist.append(dict(round=k, min_rho_to_last=min(rho), retries=sum(o[1]["retries"] for o in out), seconds=time.time() - t0))
        if min(rho) > tol_rho:
            break
    return us, estimate(ts, us), hist


def barycenter(As, init_C, K=K_GRID, max_iter=30, tol=1e-6):
    """GW barycenter (K points, uniform weights) of graphs of any sizes, started at init_C (K x K). Returns (C, seconds)."""
    t0 = time.time()
    Cs = [A.double().numpy() if torch.is_tensor(A) else np.asarray(A, dtype=np.float64) for A in As]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        C = ot.gromov.gromov_barycenters(K, Cs, ps=[ot.unif(len(c)) for c in Cs], p=ot.unif(K), lambdas=[1 / len(Cs)] * len(Cs),
                                         loss_fun="square_loss", symmetric=True, max_iter=max_iter, tol=tol,
                                         init_C=np.asarray(init_C, dtype=np.float64))
    return np.asarray(C), time.time() - t0
