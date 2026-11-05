"""Checks for cut_sdp.py, plain asserts (stops at the first failure):
  identity   ||D'||_{inf->1} (brute force over x in {-1,1}^{M+1}, best y by sign) == 4 cut(D) (brute force, cutnorm.exact)
  bracket    worst_cut (the search, em_positions.py's settings: 16 starts, 30 iterations) <= exact <= SDP / 4, and the
             hyperplane rounding <= exact, on random symmetric, non-symmetric, low-rank and 0/1-minus-p matrices, M 2..12
  coarse     cutnorm.py's self-check matrices (256 x 256, symmetric Gaussian; two blocks) coarsened to 16 x 16: the SDP
             bound sits at or above the exact value; on the fine 256 x 256 matrices the SDP bound against the coarse bracket
  ./run.sh test_cut_sdp.py
"""
import itertools, time
import numpy as np
from cutnorm import coarsen, coarse_bounds, exact, worst_cut
from cut_sdp import augment, round_sdp, sdp_solve

rng = np.random.default_rng(0)


def inf_to_one(A):
    m = A.shape[0]
    xs = np.array(list(itertools.product([-1.0, 1.0], repeat=m)))
    return float(np.abs(xs @ A).sum(1).max())


def kinds(M):
    G = rng.standard_normal((M, M))
    yield "symmetric", (G + G.T) / 2
    yield "non-symmetric", rng.standard_normal((M, M))
    yield "low-rank", np.outer(rng.standard_normal(M), rng.standard_normal(M)) + 0.1 * rng.standard_normal((M, M))
    p = rng.uniform(0.05, 0.5); B = (rng.random((M, M)) < p).astype(float); B = np.triu(B, 1); B = B + B.T
    yield "0/1 minus p", B - p * (1 - np.eye(M))
    yield "positive", rng.random((M, M))


worst = dict(ratio=0.0, search_gap=0.0, round_gap=0.0, sdp_gap=0.0)
n = 0
for M in range(2, 13):
    for rep in range(6 if M <= 10 else 3):
        for name, D in kinds(M):
            ex = exact(D) * M * M
            Dp = augment(D)
            assert np.allclose(Dp.sum(0), 0) and np.allclose(Dp.sum(1), 0)
            ident = inf_to_one(Dp)
            assert abs(ident - 4 * ex) <= 1e-9 * max(1.0, ident), f"identity fails: M {M} {name}: ||D'|| {ident} vs 4 cut {4 * ex}"
            lo = worst_cut(D, starts=16, iters=30, seed=rep)[2]
            r = sdp_solve(D)
            rd = round_sdp(D, r["U"], r["V"])[2]
            assert lo <= ex + 1e-9 * max(1, ex), (M, name, lo, ex)
            assert rd <= ex + 1e-9 * max(1, ex), (M, name, rd, ex)
            assert ex <= r["upper"] + 1e-9 * max(1, ex), f"SDP bound below exact: M {M} {name}: {r['upper']} < {ex}"
            worst["ratio"] = max(worst["ratio"], r["upper"] / ex)
            worst["search_gap"] = max(worst["search_gap"], 1 - lo / ex)
            worst["round_gap"] = max(worst["round_gap"], 1 - rd / ex)
            worst["sdp_gap"] = max(worst["sdp_gap"], r["gap"])
            n += 1
print(f"identity and bracket: ok on {n} matrices (M 2..12).  worst SDP/4 over exact {worst['ratio']:.3f} (Grothendieck: < 1.783);  "
      f"worst search shortfall {worst['search_gap']:.3%}, rounding {worst['round_gap']:.3%};  worst certificate-primal gap {worst['sdp_gap']:.1e}")

# cutnorm.py's self-check matrices
U = rng.standard_normal((256, 256)); U = (U + U.T) / 2
B = np.kron(np.array([[1.0, -1.0], [-1.0, 1.0]]), np.ones((128, 128)))
for name, X in (("random symmetric 256", U), ("two blocks 256", B)):
    Xk = coarsen(X, 16)
    ex16 = exact(Xk) * 256
    r16 = sdp_solve(Xk)
    assert ex16 <= r16["upper"] + 1e-9 * max(1, ex16), (name, ex16, r16["upper"])
    clo, chi = coarse_bounds(X, 16)
    t0 = time.time(); r = sdp_solve(X); dt = time.time() - t0
    lo = worst_cut(X, starts=64, iters=50)[2] / 256 ** 2
    rd = round_sdp(X, r["U"], r["V"])[2] / 256 ** 2
    print(f"{name}: 16 x 16 coarsening exact {exact(Xk):.5f} <= SDP bound {r16['upper'] / 256:.5f} ok;  fine 256 x 256: "
          f"search {lo:.5f}, rounding {rd:.5f}, SDP bound {r['upper'] / 256 ** 2:.5f} (coarse bracket [{clo:.5f}, {chi:.5f}]; "
          f"{r['iters']} iterations, gap {r['gap']:.1e}, {dt:.2f} s)")
print("all ok")
