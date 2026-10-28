"""Cut norm of a grid function and cut distance between two grid graphons (class project, Noah 10-02). CPU, numpy.

||U||_cut = max_{S, T} |sum_{a in S, b in T} U_ab| / k^2 for U on a k x k equal-measure grid. Exact is a max over 2^k sets S
(the best T for a given S is the sign test on the column sums), so:
  exact(U)        exact on a grid of at most 20 cells
  coarse_bounds   coarsen U to k cells by block means: ||U_k||_cut <= ||U||_cut <= ||U_k||_cut + ||U - U_k||_1, both exact.
                  Coarse cuts are a subset of fine cuts (lower bound); the cut norm is at most the L1 norm (remainder).
  ascent(U)       alternating maximisation on the fine grid from random starts (S -> best T -> best S ...): a lower bound,
                  tight in practice; says whether the coarse exact value leaves anything on the table.
  cut_distance    delta_cut(W, W') = inf over measure-preserving maps of ||W - W' o phi||_cut; here phi is given (the EM
                  alignment: a permutation of the grid cells), so the value is an upper bound on delta_cut.
"""
import numpy as np


def _best_t(U, s):
    """For the set S (bool over rows): the T maximising |sum_{S x T} U| and that value, normalised."""
    col = U[s].sum(0)
    plus, minus = col[col > 0].sum(), -col[col < 0].sum()
    return (col > 0, plus) if plus >= minus else (col < 0, minus)


def exact(U):
    """Exact cut norm of a k x k grid function, k <= 20."""
    k = U.shape[0]
    assert k <= 20, k
    best = 0.0
    bits = (np.arange(1, 2 ** k)[:, None] >> np.arange(k)[None, :]) & 1       # all non-empty S
    for chunk in np.array_split(bits.astype(bool), max(1, bits.shape[0] // 4096)):
        col = chunk.astype(np.float64) @ U                                       # (chunk, k) column sums over S
        val = np.maximum(np.clip(col, 0, None).sum(1), np.clip(-col, 0, None).sum(1))
        best = max(best, float(val.max()))
    return best / k ** 2


def coarsen(U, k):
    n = U.shape[0]
    assert n % k == 0, (n, k)
    return U.reshape(k, n // k, k, n // k).mean((1, 3))


def coarse_bounds(U, k=16):
    """(lower, upper) on ||U||_cut from the exact cut norm of U coarsened to k cells."""
    Uk = coarsen(U, k)
    lower = exact(Uk)
    remainder = float(np.abs(U - np.kron(Uk, np.ones((U.shape[0] // k, U.shape[0] // k)))).mean())
    return lower, lower + remainder


def worst_cut(U, starts=64, iters=50, seed=0):
    """Alternating maximisation over S and T from random starts: the best (S, T) found as bool arrays and the
    unnormalised |sum_{S x T} U|, a lower bound on k^2 ||U||_cut."""
    rng = np.random.default_rng(seed)
    k, best = U.shape[0], (None, None, 0.0)
    for _ in range(starts):
        s = rng.random(k) < 0.5
        for _ in range(iters):
            t, _ = _best_t(U, s)
            s_new, val = _best_t(U.T, t)
            if (s_new == s).all():
                break
            s = s_new
        if val > best[2]:
            best = (s, t, val)
    return best


def ascent(U, starts=64, iters=50, seed=0):
    """Alternating maximisation over S and T from random starts: a lower bound on ||U||_cut."""
    return worst_cut(U, starts, iters, seed)[2] / U.shape[0] ** 2


def cut_distance(W, W_other, perm=None, k=16):
    """(coarse lower, coarse upper, fine ascent) for ||W - W_other[perm][:, perm]||_cut; perm aligns W_other's cells to W's."""
    U = np.asarray(W, dtype=np.float64) - (np.asarray(W_other, dtype=np.float64) if perm is None else np.asarray(W_other, dtype=np.float64)[perm][:, perm])
    lower, upper = coarse_bounds(U, k)
    return lower, upper, ascent(U)


if __name__ == "__main__":   # self-check: on a 16-grid, coarse exact == exact, ascent reaches it
    rng = np.random.default_rng(0)
    U = rng.standard_normal((256, 256)); U = (U + U.T) / 2
    lo, hi = coarse_bounds(U, 16)
    print(f"random U: coarse exact {lo:.4f} <= cut norm <= {hi:.4f}; fine ascent {ascent(U):.4f}")
    B = np.kron(np.array([[1.0, -1.0], [-1.0, 1.0]]), np.ones((128, 128)))     # a 2-block sign pattern: cut norm 1/4
    lo, hi = coarse_bounds(B, 16)
    print(f"two blocks: coarse exact {lo:.4f} <= cut norm <= {hi:.4f}; fine ascent {ascent(B):.4f} (truth 0.25)")
