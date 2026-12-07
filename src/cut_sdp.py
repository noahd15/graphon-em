"""Certified upper bound on the cut norm (Alon and Naor 2006), to bracket cutnorm.worst_cut's lower bound. Certification
only: nothing here is used inside an optimisation loop. numpy only.

cut(D) = max_{S, T} |sum_{S x T} D| (unnormalised; cutnorm.exact(D) * k^2, cutnorm.worst_cut(D)[2] <= cut(D)).
  augment        D' ((M+1) x (M+1)): D, a column of minus the row sums, a row of minus the column sums, the total in the
                 corner. Every row and column of D' sums to zero, cut(D') = cut(D), and for such a matrix
                 ||D'||_{inf->1} = max_{x, y in {-1,1}} x^T D' y = 4 cut(D') (x^T D' y = 4 sum_{S x T} D' with S = {x = 1}).
  SDP            max sum_kl D'_kl <u_k, v_l> over unit vectors u_k, v_l: >= ||D'||_{inf->1}, so SDP / 4 >= cut(D).
                 As a PSD program in X (2(M+1) square, unit diagonal): max <C, X>, C = [[0, D'], [D'^T, 0]] / 2.
  certificate    weak duality: for ANY y, Diag(y + lambda 1) - C is PSD when lambda = lambda_max(C - Diag(y)), so
                 sum(y) + N lambda_max(C - Diag(y)) >= SDP >= 4 cut(D). The bound is valid whatever y is; the solver only
                 makes it tight. y comes from a Burer-Monteiro solve (rank-k factors U, V, rank above the Barvinok-Pataki
                 threshold) by exact block coordinate ascent: the u's only see the v's, so u = normalise(D' v) for all k at
                 once, then v = normalise(D'^T u) (the vector version of cutnorm.worst_cut's S -> T -> S); at a fixed point
                 y_k = |D' v|_k / 2, y_l = |D'^T u|_l / 2. The primal value sum D' * (U V^T) is a feasible SDP point, so
                 (certificate - primal) bounds how far the certificate is above the SDP optimum.
  rounding       random hyperplanes on (U, V) give sign vectors x, y, hence sets for D', hence (complementing the set that
                 holds the extra index) sets for D with the same |sum|; then cutnorm.worst_cut's alternating cleanup. A lower bound.
Floating point: lambda_max from LAPACK (eigvalsh) has absolute error ~ N eps ||C||_2; the certificate adds N * 64 N eps ||C||_F.
"""
import time
import numpy as np
from cutnorm import _best_t

EPS = np.finfo(np.float64).eps


def augment(D):
    D = np.asarray(D, dtype=np.float64)
    r, c = D.sum(1), D.sum(0)
    return np.block([[D, -r[:, None]], [-c[None, :], np.array([[D.sum()]])]])


def _certificate(Dp, y):
    """sum(y) + N lambda_max(C - Diag(y)) (+ the floating-point margin), C = [[0, D'], [D'^T, 0]] / 2: >= the SDP value."""
    m = Dp.shape[0]
    C = np.zeros((2 * m, 2 * m)); C[:m, m:] = Dp / 2; C[m:, :m] = Dp.T / 2
    lam = np.linalg.eigvalsh(C - np.diag(y))[-1]
    N = 2 * m
    return float(y.sum() + N * lam + N * 64 * N * EPS * np.linalg.norm(C)), float(lam)


def sdp_solve(D, rank=None, iters=20000, tol=1e-6, check=100, seed=0):
    """Burer-Monteiro solve of the SDP for augment(D). Returns dict(upper = certified bound on cut(D) (unnormalised),
    primal = SDP primal value / 4 (a lower bound on SDP / 4, not on cut), gap = (upper - primal) / upper, iters, seconds,
    U, V). Stops when the relative gap is below tol."""
    t0 = time.time()
    Dp = augment(D); m = Dp.shape[0]
    k = rank or int(np.ceil(np.sqrt(2 * 2 * m))) + 2
    rng = np.random.default_rng(seed)
    V = rng.standard_normal((m, k)); V /= np.linalg.norm(V, axis=1, keepdims=True)
    best = np.inf
    for it in range(1, iters + 1):
        G = Dp @ V; gn = np.linalg.norm(G, axis=1); U = G / np.maximum(gn, 1e-300)[:, None]
        H = Dp.T @ U; hn = np.linalg.norm(H, axis=1); V = H / np.maximum(hn, 1e-300)[:, None]
        if it % check == 0 or it == iters:
            primal = float(hn.sum())                     # = sum_kl D'_kl <u_k, v_l> at the new V
            y = np.concatenate([np.linalg.norm(Dp @ V, axis=1), hn]) / 2
            cert, _ = _certificate(Dp, y)
            best = min(best, cert)
            if (best - primal) <= tol * max(best, 1e-300):
                break
    return dict(upper=best / 4, primal=primal / 4, gap=(best - primal) / max(best, 1e-300), iters=it,
                seconds=time.time() - t0, U=U, V=V)


def sdp_cut_upper(D, **kw):
    """Certified upper bound on cut(D) = max_{S,T} |sum_{S x T} D| (unnormalised, like cutnorm.worst_cut's value)."""
    return sdp_solve(D, **kw)["upper"]


def _cleanup(D, s, iters=50):
    """cutnorm.worst_cut's alternating best responses from the set s; returns (s, t, |sum_{S x T} D|)."""
    val = 0.0
    for _ in range(iters):
        t, _ = _best_t(D, s)
        s_new, val = _best_t(D.T, t)
        if (s_new == s).all():
            break
        s = s_new
    return s, t, float(val)


def round_sdp(D, U, V, hyperplanes=64, seed=0):
    """Random-hyperplane rounding of the SDP vectors, then cleanup: the best (S, T, |sum|) found, a lower bound on cut(D)."""
    D = np.asarray(D, dtype=np.float64); M = D.shape[0]
    rng = np.random.default_rng(seed)
    best = (None, None, 0.0)
    for _ in range(hyperplanes):
        g = rng.standard_normal(U.shape[1])
        x, y = U @ g > 0, V @ g > 0                       # S' = {x = +1}, T' = {y = +1} for D'
        if x[M]:
            x = ~x                                        # complement holds the same |sum| (zero row / column sums)
        if y[M]:
            y = ~y
        s = x[:M]
        cand = _cleanup(D, s)
        if cand[2] > best[2]:
            best = cand
    return best
