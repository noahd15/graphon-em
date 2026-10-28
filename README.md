# graphon-em

Latent node positions under a graphon by EM. Noah Dahle's Advanced ML class project (started 2026-10-01). Separate from the
graphdiff paper repo on purpose: it uses graphdiff as a library (synthetic graphon families, dataset splits, degree and
Fiedler rankings, the sort-and-smooth estimator) and reads a few of its recorded fits, but nothing here changes the paper's
code, defaults, or queues, and it runs on CPU only.

## Setup

The graphdiff checkout is expected at `../graphdiff` (override with `GRAPHDIFF=/path`). Everything runs through the wrapper,
which puts both repos on `PYTHONPATH`, uses the digress conda interpreter, and nices the process:

    ./run.sh em_positions.py gph_sbm5_n300            # families: smooth_decay, powerlaw, sbm5, ring (n 300 splits)
    ./run.sh em_spacing.py gph_powerlaw_n300 sortsmooth
    ./run.sh em_order_probe.py facebook
    ./run.sh cutnorm.py                               # self-check

Environment knobs: `ROUNDS` (EM rounds for the learned-W arms, 4), `QUICK=k` (first k graphs), `CHAINS` and `START` for
em_spacing (see its docstring). Outputs go to `results/` as JSON plus a `_<name>.log` per run.

## The question

A graphon W is only identified up to a measure-preserving rearrangement of [0,1], so "the position of a node" is only
defined relative to a W. The synthetic splits put node i at position (i + 0.5)/n of a known W, so the truth is the node
label, and the main experiment holds W fixed to the truth and asks whether EM recovers the positions better than the
degree or Fiedler rankings the paper uses (`em_positions.py`). A second block learns W from the training graphs by EM
and scores the learned W against the truth; cut distance (`cutnorm.py`) is the recovery metric, with the EM responsibilities
supplying the alignment map.

## Scripts

- `em_positions.py`: mean-field (soft) EM over 256 candidate positions, damped, 40 passes; hard EM for comparison; scores
  are the pairwise edge-probability error against the truth (invariant to the symmetries of W), rank correlation, and bits
  per hidden edge (10% of each test graph's pairs are hidden from the E step). Learned-W arms run EM rounds from the
  Fiedler positions with W in absolute edge-probability units (no per-graph density scale: that leaves a gauge freedom).
- `cutnorm.py`: cut norm of a grid function. Exact on a grid of at most 20 cells (max over 2^k sets S, the best T is a
  sign test); coarsening gives an exact lower bound and, with the L1 remainder, an upper bound; alternating ascent from
  random starts on the fine grid gives a lower bound that is tight in practice. `cut_distance` applies a given alignment
  (so it is an upper bound on δ□).
- `em_spacing.py`: the earlier question, learning the position density π instead of even spacing (Facebook and the
  synthetic families). Finding: learned spacing repairs a misfit W rather than recovering position structure; π collapses
  to a few atoms (TV to uniform 0.78 to 0.98), which is the block-model rearrangement of W, not new information.
- `em_order_probe.py`: the 2026-10-01 probe that started the project (Facebook, n ≤ 6000): EM under even spacing does not
  beat the Fiedler rank on held-out edges (top-4E recall flat at 0.244), free positions do (about 0.40).

## Confirmatory protocol for H1 and H2 (fixed 2026-10-28, committed before the run)

`confirm.py`, W fixed to the truth, four families. Where it departs from `writeup/proposal.tex`, the departure and its reason:

- **Seeds.** Seed s ∈ {0, 1, 2} draws K = 10 fresh graphs of n = 300 from the true W with graphdiff's split sampler
  (average degree 10) and the 10% hold-out mask. All arms see the same graphs and masks. (em_explore.py's seeds only
  re-drew the mask on the fixed split, which made them near-identical.)
- **Score.** e(R) = ‖P̂ − P‖_F / ‖P‖_F as in the proposal: over i ≠ j, pooled over the seed's 10 graphs, with
  P̂ᵢⱼ = rᵢᵀ W rⱼ. Point positions (rank orderings) enter as bilinear weights on their two bracketing cells, so that
  P̂ = W(uᵢ, uⱼ) and the true positions score exactly 0. The old pair error is reported next to it.
- **Likelihood solution ("soft EM").** Damped mean field, 40 passes, run from the Fiedler, degree, and angular (2nd/3rd
  eigenvector angle) starts. Each graph keeps the run with the highest objective (1) on its observed pairs, so the truth
  is never used. Hard EM uses the same rule. *Departure:* the proposal fixed a single initialization. em_explore.py then
  showed that the start decides ring (soft EM from Fiedler 0.55 vs. from the truth 0.24), so a fixed start would test the
  start, not the objective. The literal Fiedler-start comparison is reported as `H1_fiedler_start`.
- **Baselines for H1.** Degree rank, Fiedler rank, angular rank, and hard EM. The angular rank is an added spectral
  ordering: em_explore.py found it at 0.29 on ring, ahead of Fiedler-start soft EM.
- **H1** (sbm5, ring): d = e(soft EM) − e(best competitor), where the best competitor has the lowest mean e over the 3
  seeds. Paired t interval with 2 dof. H1 holds on a family iff the 95% interval lies below zero, and it must hold on both.
- **H2** (all four): d = e(cut-norm E step warm-started from soft EM) − e(soft EM), with the cut-norm step as in
  em_positions.py (60 steps, full grid) and its soft R scored. H2 is refuted if the interval lies below zero on any family.
  Sanity check: the worst cut falls. The argmax of the cut-norm R is reported as `H2_argmax`.
- Nothing is tuned after the run. Results go to `results/confirm_<dataset>.json`.

### Confirmatory results (2026-10-28)

e is the mean over 3 seeds; the paired 95% intervals are on per-seed differences (t, 2 dof).

| Family | Soft EM | Best competitor | H1: soft − best | Cut-norm E step | H2: cut − soft | Worst cut, soft → cut (truth) |
|---|---|---|---|---|---|---|
| sbm5 | 0.229 | hard EM 0.375 | **−0.146 [−0.206, −0.086]** | 0.391 | +0.163 [+0.160, +0.165] | 0.033 → 0.018 (0.143) |
| ring | 0.435 | angular rank 0.550 | **−0.115 [−0.124, −0.106]** | 0.470 | +0.035 [+0.029, +0.041] | 0.046 → 0.012 (0.144) |
| smooth_decay | 0.406 | hard EM 0.503 | (−0.097 [−0.101, −0.092]) | 0.423 | +0.017 [+0.013, +0.021] | 0.031 → 0.007 (0.145) |
| powerlaw | 0.312 | degree rank 0.300 | (+0.012 [+0.006, +0.019]) | 0.319 | +0.007 [+0.002, +0.013] | 0.016 → 0.007 (0.144) |

- **H1 holds** on sbm5 and ring. It holds only with the start chosen by the objective. With the literal Fiedler start it
  fails on both families: on sbm5 soft − hard EM is −0.131 [−0.356, +0.094], and on ring soft − angular rank is
  +0.135 [+0.072, +0.198]. The start rule picks angular on all 30 ring graphs and Fiedler on all 30 smooth_decay graphs,
  and mixes starts on sbm5. On sbm5 the mix (0.229) beats every single start (≥ 0.302).
- **H2 is not refuted.** The cut-norm E step raises e on every family, and every interval lies above zero, while the
  worst cut falls on every family to well below its value at the true positions. The argmax variant is worse still.
- Caveat on powerlaw: under the old pair error (MAP cell, L1), the cut-norm step *improves* powerlaw (0.318 → 0.294, as
  in the 10-02 single-seed run), whereas under e it worsens it. The H2 verdict on powerlaw therefore depends on the metric.

### H2 with W learned (fixed 2026-10-28, committed before the run)

`confirm_learned.py`, run on sbm5 and smooth_decay, the two families where learned-W EM works.

- **Data.** Seed s ∈ {0, 1, 2} draws K = 10 fresh training graphs and 10 fresh test graphs, n = 300, with the same
  sampler as above (the proposal's default K).
- **Start.** Each of the three starts gives a round-0 W. Training keeps the start with the highest objective (1) summed
  over the training graphs, and both arms start from it.
- **Arms.** Each arm runs 8 rounds with PSEUDO 5 and uniform π.
  - *Likelihood:* soft E step, then M step.
  - *Cut-norm:* soft E step, then the per-graph cut-norm E step warm-started from it, then M step.
  - The cut norm is used in its per-graph form because the pooled form of (2) is exactly zero after an unshrunk M step
    (Ŵ(R) *is* that M step), and with shrinkage nearly zero, so it cannot move R. For the same reason, a cut-norm M step
    or penalty reduces to the likelihood M step and is not run.
- **Test.** Under each arm's own W, positions come from soft EM with the start chosen as in `confirm.py`; the cut arm then
  takes the cut-norm E step. e uses P̂ = R W Rᵀ under the arm's W.
- **Test of H2.** d = e(cut) − e(likelihood), paired t interval over the seeds. H2 is refuted if the interval lies below
  zero on either family.
- **Inconclusive rule.** If the likelihood arm's W is not below the constant graphon in cut distance (EM alignment), the
  family is reported as inconclusive for learned W.

**Results (2026-10-28).** H2 is not refuted with W learned, and the gap is wider than at the true W. The cut-norm loop
pulls W almost back to the constant graphon. Both families are conclusive: the likelihood arm's W sits well below the
constant graphon. The start rule picked angular on every sbm5 seed and Fiedler on every smooth_decay seed.

| Family | e, likelihood | e, cut-norm | e, cut − likelihood | Cut distance of W to truth (likelihood, cut-norm; constant graphon) |
|---|---|---|---|---|
| sbm5 | 0.262 | 0.677 | +0.415 [+0.368, +0.463] | 0.052, 0.151; 0.160 |
| smooth_decay | 0.415 | 0.530 | +0.114 [+0.110, +0.118] | 0.074, 0.158; 0.171 |
| ring (amendment) | 0.450 | 0.595 | +0.145 [+0.127, +0.163] | 0.043, 0.088; 0.152 |
| powerlaw (amendment) | 0.314 | 0.412 | +0.097 [+0.095, +0.100] | 0.107, 0.163; 0.319 |

Reading: each graph's cut-norm E step fits that graph's sampling noise, and the M step then averages those
noise-fitted positions into a flatter W. The next round has less structure to place nodes by, so the error compounds,
as expected from the true-W result.

**Amendment results (ring, powerlaw).** With the start rule, learned-W EM no longer fails on either family, which was
the proposal's main expected failure. The likelihood arm reaches e 0.450 on ring and 0.314 on powerlaw, against 0.435
and 0.312 for soft EM at the true W. The start rule picked angular on every ring seed and degree on every powerlaw seed.
Both families are conclusive, and H2 is again not refuted. On powerlaw, the EM alignment overstates the cut distance:
it is 0.107, while the identity alignment gives 0.018 for the likelihood arm.

### Sischka–Kauermann E step as a baseline (fixed 2026-10-28, committed before the run)

`confirm_gibbs.py`, true W, all four families. It runs on `confirm.py`'s graphs (same seeds and draws, and its arms
reproduce exactly), so every comparison is paired.

- **Scope.** The S–K E step and readout only. Their B-spline M step is out of scope because H1 is at the true W, where
  there is no M step.
- **Sampler.** Single-site Gibbs, random scan over the 256 cells. Each chain runs 1000 sweeps; the first 500 are
  discarded and every 5th sweep after that is kept (100 samples). There is one chain per start (Fiedler, degree,
  angular). One chain takes about 14.5 s at n = 300; the incremental conditional was checked against brute force.
- **Readouts** from the same chains:
  - *Predictive:* P̂ᵢⱼ = the mean of W(zᵢ, zⱼ) over the samples. This is the primary readout, because it survives a
    chain drifting along a symmetry.
  - *Marginals:* P̂ = R W Rᵀ, with R the visit frequencies.
  - *S–K:* the rank of the posterior mean position, spread evenly.
- **Starts.** Gibbs from Fiedler, and Gibbs with the start kept per graph by the chain's mean log-likelihood per
  observed pair (no truth used).
- **Matched compute.** Soft EM from Fiedler with 25,000 passes, about one chain's wall-clock at 0.58 ms per pass.
- **Comparisons** (paired t intervals over 3 seeds; descriptive, H1 keeps its competitor list):
  - Gibbs vs. mean field, both from Fiedler, at 40 passes and at matched compute. This asks whether the ring failure
    comes from mean field or from multimodality.
  - Selected Gibbs vs. soft EM.
  - S–K readout vs. predictive on the same chains. This asks whether their readout loses information under symmetry.
  - Soft EM vs. the S–K baseline, i.e. selected-start Gibbs with the S–K readout.

**Results (2026-10-28).** Values are e, the mean over 3 seeds, with paired 95% intervals. The `confirm.py` arms
reproduced exactly.

| Family | Soft EM, Fiedler start (40 / 25k passes) | Gibbs, Fiedler start | Soft EM, selected | Gibbs, selected | Gibbs with S–K readout | Soft EM − S–K baseline |
|---|---|---|---|---|---|---|
| sbm5 | 0.332 / 0.285 | 0.228 | 0.229 | 0.229 | 0.336 | −0.107 [−0.109, −0.106] |
| ring | 0.685 / 0.574 | 0.436 | 0.435 | 0.422 | 0.703 | −0.268 [−0.291, −0.245] |
| smooth_decay | 0.406 / 0.406 | 0.407 | 0.406 | 0.406 | 0.468 | −0.062 [−0.066, −0.057] |
| powerlaw | 0.312 / 0.312 | 0.314 | 0.312 | 0.314 | 0.326 | −0.014 [−0.022, −0.006] |

- **The ring failure is mean field's local optimum, not multimodality of the posterior.** Gibbs from the Fiedler start
  reaches 0.436, against 0.685 for mean field from the same start (−0.249 [−0.331, −0.166]). With 25,000 passes, about
  the same wall-clock, mean field is still stuck at 0.574 (−0.138 [−0.174, −0.102]). The sampler is insensitive to the
  start: chains from all three starts reach the same likelihood, and the pick splits about evenly. On sbm5 the effect has
  the same sign but the interval includes zero, because mean field from Fiedler varies a lot between seeds. On smooth_decay
  and powerlaw the two methods agree.
- **Mean field plus start selection matches Gibbs** to within ±0.015 on every family, at roughly 1/600 of the compute
  (3 × 40 passes against 3 chains of 14.5 s). Ring is the one family where Gibbs is ahead by a small margin:
  −0.013 [−0.020, −0.005].
- **The S–K readout, not the sampler, is what loses.** Ranking posterior means and spreading them evenly costs +0.281
  on ring, +0.107 on sbm5, +0.061 on smooth_decay, and +0.012 on powerlaw, all with intervals above zero. On
  symmetric graphons a posterior mean averages across equivalent positions. Soft EM beats the S–K baseline on all four
  families.
- The predictive and marginal readouts agree to within 0.003, so the samples carry no useful dependence beyond the
  marginals at this n.

### Amendments (2026-10-28, committed before these runs)

- **Learned W on ring and powerlaw.** `confirm_learned.py` is run unchanged on the two remaining families. The same
  inconclusive rule applies. This tests whether the start rule fixes the learned-W failures that em_explore.py found
  on these families (proposal, main risk).
- **Convergence of the Gibbs chains on ring.** `confirm_gibbs.py` with chains 5× longer (5000 sweeps, burn-in 2500,
  thin 25, so 100 samples), seed 0 only, reporting each start's chain on its own. The chains count as converged if the
  three long chains' predictive e agree to within 0.01, and agree to within 0.01 with the 1000-sweep selected chain on
  seed 0 (0.423). If they converge, the claim that "soft EM matches the posterior predictive" can be stated as
  "near the Bayes-optimal e" (squared loss on P, under the model). The data's even spacing departs from the model's
  iid prior, so that claim is with respect to the model.

**Convergence check results (2026-10-28, ring, seed 0, 10 graphs, 5000 sweeps).** The chains do **not** count as
converged under the rule above, so the claim about Bayes-optimal e is not made.

| Chain (predictive e) | 1000 sweeps | 5000 sweeps |
|---|---|---|
| From degree | – | 0.423 |
| From angular | – | 0.423 |
| From Fiedler | 0.443 | 0.443 |
| Selected by log-likelihood | 0.423 | 0.423 |

- **The agreement test fails.** The degree and angular chains agree, and the selected chain matches its 1000-sweep
  value. But the Fiedler chain stays 0.020 behind, the same as at 1000 sweeps, so the spread across the three chains
  exceeds 0.01. On some graphs the Fiedler chain sits in a separate mode it does not leave in 5000 sweeps. Ring's
  posterior is therefore not fully explored by single-site Gibbs either.
- **The earlier reading needs one qualification.** The ring failure of mean field from Fiedler (0.701) is still mostly
  a mean-field local optimum: Gibbs from the same start reaches 0.443, and mean field with 25,000 passes reaches 0.573.
  But a small residual (0.020) is multimodality that the sampler shares.
- **Soft EM with start selection is within 0.016 of the best chain found** (0.439 against 0.423).
- **The longer chains drift along the ring's rotation symmetry**, so the marginal readout degrades while the predictive
  readout does not: marginals 0.444 against predictive 0.423 (at 1000 sweeps they agreed to 0.003). This is why the
  predictive readout was fixed as primary.

### Facebook: leave-one-ego-net-out AUC (fixed 2026-10-28, committed before the run)

`confirm_facebook.py`, the proposal's real-data test (week 3). The data are SNAP ego-Facebook, with the per-ego files
from graphdiff's `third_party/SaGess/data/ego-facebook/raw/facebook`.

- **Nets.** The 10 ego nets, each the nodes in `<ego>.edges` (52 to 1,034 nodes). The ego is dropped: it is adjacent
  to every node by construction of the sample, so any method would predict its pairs. The proposal's table counted the
  ego (53 to 1,035). Without it, net 0 is the anchor's 333-actor net.
- **Fit.** For each held-out net, W is learned on the other 9 nets with all their pairs, by `confirm_learned.py`'s
  likelihood arm: the start is kept by objective (1) summed over the nets, then 8 rounds. This gives one W per
  held-out net, the same for every seed.
- **Inference.** On the held-out net, the 10% mask from seed s (s = 0, 1, 2) is hidden. W is frozen up to a scalar: it
  is rescaled so that its mean equals the net's observed density. The nets' densities differ 4× (0.036 to 0.15), and
  the model has one shape and a density per net.
- **Arms.** As in `confirm.py`: degree, Fiedler and angular rank; soft and hard EM from each, kept per net by objective
  (1); and the cut-norm E step from soft EM.
- **Score.** P̂ = R W Rᵀ on the hidden pairs, then the AUC of hidden edges against hidden non-edges.
- **References.** The degree product dᵢdⱼ of the observed graph (no W), and soft EM under the unscaled W.
- **Tests.** Per net, the AUC is averaged over the 3 masks. Differences are paired over the 10 nets, with a t interval
  on 9 dof; each net counts once, so the small nets (about 15 to 20 hidden edges) make the interval noisy.
  - *H1 (Facebook):* soft EM minus the best of degree, Fiedler and angular rank and hard EM (best = highest mean AUC).
    It holds if the interval is above zero.
  - *H2 (Facebook):* the cut-norm E step minus soft EM. It is refuted if the interval is above zero.
- **Smoke test.** One smoke test (net 3980, seed 100, 1 round) checked only that the script runs; nothing was tuned.

**Results (2026-10-28).** AUC is the mean over the 10 held-out nets, with paired 95% intervals over nets.

| Arm | AUC |
|---|---|
| Soft EM (start kept by objective) | 0.929 |
| Cut-norm E step from soft EM | 0.926 |
| Hard EM | 0.917 |
| Degree / Fiedler / angular rank under W | 0.725 / 0.703 / 0.631 |
| Degree product dᵢdⱼ (no W) | 0.789 |
| Soft EM, W unscaled | 0.936 |

- **H2 (Facebook) is not refuted.** Cut-norm minus soft EM is −0.004 [−0.009, +0.001].
- **H1 (Facebook) does not hold.** Soft EM minus hard EM, the best competitor, is +0.013 [−0.001, +0.026]. The sign is
  positive on 9 of 10 nets, and the interval just includes zero.
- **The orderings alone lose by a wide margin.** Soft EM beats the best ordering by about 0.2 AUC, and it beats the
  degree product, which needs no W, by +0.140 [+0.095, +0.185]. The W fitted on the other 9 nets transfers.
- **Rescaling W to each net's density did not help.** It costs −0.007 [−0.019, +0.005] against the unscaled W. The
  protocol fixed the scaled version as primary, so that is what is reported.
- All 10 W fits kept the degree start.

### Is the cut-norm step's drop in the worst cut real? (fixed 2026-10-28, committed before the run)

`confirm_cutcheck.py`, true W, all four families, on `confirm.py`'s graphs (same seeds and draws, so its arms reproduce).
The cut-norm E step maximises its inner cut by ascent with a fixed seed and 16 starts. Its outer step could therefore
learn to move R where those particular starts miss the worst cut. The proposal named this failure: "the outer step
drifting to where the bound is loose".

- **Measures.** For soft EM, the cut-norm E step from it and the true positions, the worst cut of the graph against W
  at those positions (relative to observed pairs × density), measured three ways:
  - *Optimizer:* the ascent the E step maximises against (16 starts, seed 0).
  - *Fresh:* ascent with 256 starts from seed 1, which the E step never saw.
  - *Coarse:* exact, by enumeration, over the cuts that are unions of 16 blocks of 16 cells. This is a lower bound on
    the cut norm that involves no search.
- **Test.** For each measure, the cut-norm step minus soft EM, paired over 3 seeds with a t interval.
  - The drop is *real* under a measure if the interval lies below zero.
  - If it is real under the optimizer's measure but not under the fresh one, the step drifted.
  - If the fresh drop holds but the coarse one does not, the drop comes only from cuts finer than 16 blocks.
- **Also reported:** the true positions against soft EM under each measure.
- **Smoke test.** One smoke test (ring, seed 100, 1 graph) checked only that the script runs.

**Results (2026-10-28).** All values are worst cuts relative to observed pairs × density, as the mean over 3 seeds.
"Drop" is the cut-norm step minus soft EM, with a 95% interval. The e values reproduce `confirm.py`.

| Family | Soft EM: optimizer / fresh / coarse | Cut-norm step: optimizer / fresh / coarse | Drop, coarse | True positions: fresh / coarse |
|---|---|---|---|---|
| sbm5 | 0.033 / 0.033 / 0.032 | 0.018 / 0.020 / 0.018 | −0.014 [−0.018, −0.010] | 0.143 / 0.051 |
| ring | 0.046 / 0.046 / 0.037 | 0.012 / 0.012 / 0.008 | −0.030 [−0.037, −0.022] | 0.145 / 0.053 |
| smooth_decay | 0.031 / 0.031 / 0.030 | 0.007 / 0.007 / 0.004 | −0.026 [−0.028, −0.025] | 0.145 / 0.051 |
| powerlaw | 0.016 / 0.016 / 0.014 | 0.007 / 0.007 / 0.004 | −0.010 [−0.012, −0.008] | 0.144 / 0.053 |

- **No drift.** The drop is real under all three measures on every family. The fresh ascent, with 16× the starts and
  a seed the optimizer never saw, finds essentially the same worst cut as the optimizer's own ascent. The exact coarse
  value falls by about as much. So the cut-norm E step really does minimise the cut norm, and H2's verdict rests on
  the objective, not on a weak optimizer.
- **The objective ranks positions the wrong way.** Even by exact enumeration at 16 blocks, the true positions have a
  *larger* worst cut than soft EM on every family: +0.016 to +0.038, all intervals above zero. That is about 3× soft
  EM's on ring and powerlaw. On the fine grid the gap is +0.10 to +0.13. At n = 300, the empirical cut norm against
  the true W is minimised away from the truth, so minimising it further moves positions away from the truth.
- **Caveat on the comparison.** The true positions are points (each node on two cells), while soft EM's R is spread
  out. Spreading a node over cells averages its edge noise across them, which lowers every cut. This plausibly
  explains why the truth's fine-grid cut (0.14) is so much larger than its coarse one (0.05). It is part of what the
  cut-norm step exploits.

### Scaling in n and K (fixed 2026-10-28, committed before the run)

The proposal's intervention axes, trimmed. K does not enter at the true W, because e only pools over more graphs, so K
is varied only with W learned. Every family is run, because compute is cheap: about 4 s per graph at n = 1000.

- **n at the true W.** `N=100` and `N=1000 ./run.sh confirm.py gph_<family>_n300`. The existing n = 300 runs are the
  middle point.
  - Graphs are drawn at the split's density, i.e. W is fixed while n grows, with average degree 3.3, 10 and 33. This
    is the regime of the theory. The split sampler's alternative, average degree 10 at every n, keeps the information
    per node constant, so it is not run.
  - Everything else is `confirm.py` unchanged: the same arms, and the H1 and H2 tests with the same rules at each n.
- **K with W learned.** `K_TRAIN=1, 5, 20 ./run.sh confirm_learned.py gph_<family>_n300`. Each seed always has 10 test
  graphs. The existing K = 10 runs are the fourth point. Everything else is `confirm_learned.py` unchanged, including
  the H2 and inconclusive rules at each K.
- **Expectations, stated before the run.**
  - Soft EM's e falls with n on every family.
  - The cut-norm step's excess over soft EM shrinks with n. The empirical cut against the true W at the true positions
    falls with n, so the cut objective should track the truth better.
  - The learned-W likelihood arm improves with K and fails, or is inconclusive, at K = 1.
- **Smoke tests.** These were run at seed 100 and checked only that the scripts run. Default outputs reproduce byte for
  byte.

**Results in n (2026-10-28).** e at the true W, mean over 3 seeds × 10 graphs, at n = 100 / 300 / 1000. The cut-norm
excess is the cut-norm step minus soft EM, with a 95% interval. The worst cut is the optimizer's measure, relative to
observed pairs × density.

| Family | Soft EM | Best competitor | Cut-norm excess, n = 100 | n = 300 | n = 1000 | Worst cut, soft EM / truth |
|---|---|---|---|---|---|---|
| sbm5 | 0.822 / 0.229 / 0.081 | hard EM 0.996 / 0.375 / 0.084 | +0.102 [+0.047, +0.156] | +0.163 [+0.160, +0.165] | +0.027 [+0.023, +0.031] | 0.092 / 0.354, 0.033 / 0.143, 0.011 / 0.044 |
| ring | 0.753 / 0.435 / 0.235 | hard EM 0.923, angular 0.550, hard EM 0.320 | +0.037 [+0.017, +0.057] | +0.035 [+0.029, +0.041] | +0.027 [+0.021, +0.033] | 0.101 / 0.345, 0.046 / 0.144, 0.025 / 0.044 |
| smooth_decay | 0.676 / 0.406 / 0.233 | hard EM 0.851 / 0.503 / 0.266 | +0.031 [+0.029, +0.034] | +0.017 [+0.013, +0.021] | +0.009 [+0.009, +0.010] | 0.079 / 0.348, 0.031 / 0.145, 0.013 / 0.046 |
| powerlaw | 0.483 / 0.312 / 0.184 | degree 0.461 / 0.300 / 0.179 | +0.007 [−0.004, +0.019] | +0.007 [+0.002, +0.013] | +0.004 [+0.004, +0.004] | 0.042 / 0.336, 0.016 / 0.144, 0.005 / 0.045 |

- **Soft EM's e falls with n on every family, as expected.** From n = 100 to 1000 it falls about 3× on ring, smooth
  and powerlaw (about √10) and 10× on sbm5, where the blocks become separable.
- **H1 holds at every n on sbm5 and ring**, by the same rule. Its margin shrinks on sbm5, where hard EM catches up as the
  posteriors concentrate (−0.003 at n = 1000). From the Fiedler start alone, H1 fails on ring at n = 1000 (+0.127)
  as at 300, but not at n = 100, where every method is poor.
- **Degree still beats soft EM on powerlaw** at every n, by 0.022, 0.012 and 0.005.
- **The cut-norm excess shrinks only partly, against the expectation.** From n = 300 to 1000 it shrinks on every
  family, but it stays above zero everywhere except powerlaw at n = 100. H2 is not refuted at any n. It is not
  monotone: on sbm5 it peaks at n = 300, and on ring it barely moves (0.037, 0.035, 0.027). Relative to soft EM's e,
  the ring excess *grows* (5%, 8%, 11%).
- **The truth's worst cut stays larger than soft EM's.** From n = 100 to 1000 the truth's drops about 8× and soft EM's
  4–8× (least on ring). At n = 1000 the true positions still have 2–9× soft EM's worst cut. So the
  objective's ranking of truth against soft EM has not flipped by n = 1000 at this density.

**Results in K (2026-10-28).** W learned, n = 300, 10 test graphs per seed; e is the mean over 3 seeds at
K = 1 / 5 / 10 / 20 training graphs. The cut distance of the likelihood arm's W to the truth uses the EM alignment.

| Family | e, likelihood | e, cut − likelihood | Cut distance of W (likelihood; constant graphon) | True-W soft EM |
|---|---|---|---|---|
| sbm5 | 0.662 / 0.279 / 0.262 / 0.241 | +0.119 [−0.142, +0.380] / +0.427 / +0.415 / +0.418 | 0.159 / 0.065 / 0.052 / 0.038; 0.160 | 0.229 |
| ring | 0.530 / 0.454 / 0.450 / 0.448 | +0.249 / +0.197 / +0.145 / +0.097 | 0.082 / 0.050 / 0.043 / 0.040; 0.152 | 0.435 |
| smooth_decay | 0.524 / 0.420 / 0.415 / 0.412 | +0.166 / +0.149 / +0.114 / +0.089 | 0.157 / 0.075 / 0.074 / 0.071; 0.171 | 0.406 |
| powerlaw | 0.331 / 0.317 / 0.314 / 0.314 | +0.364 / +0.134 / +0.097 / +0.069 | 0.218 / 0.128 / 0.107 / 0.115; 0.319 | 0.312 |

Every e difference not shown with an interval has its interval above zero.

- **The likelihood arm improves with K and saturates by K = 5.** At K = 20 it is within 0.012 of soft EM at the true W
  on every family.
- **K = 1 fails on sbm5, as expected.** The learned W is at the constant graphon (0.159 against 0.160; one of three
  seeds lies above it), so the family is inconclusive there, and H2's interval includes zero. On smooth_decay, K = 1
  is borderline: 0.157 against 0.171, with one seed above. Ring and powerlaw already work at K = 1, where the start
  rule picks angular or degree on every seed.
- **H2 is not refuted at any K.** The cut-norm loop's excess shrinks with K on ring, smooth_decay and powerlaw
  (ring: +0.249 to +0.097), because with more graphs the M step averages out more of each graph's noise-fitted
  positions. On sbm5 it stays at about +0.42, and the cut-norm loop's W stays at the constant graphon (0.150 at K = 20).

### Does the cut norm rank point positions correctly? (fixed 2026-10-28, committed before the run)

`confirm_pointcut.py`, true W, all four families, on `confirm.py`'s graphs (same seeds and draws, so its arms reproduce).
The drift check found that the true positions have a larger worst cut than soft EM. One explanation is the soft R:
spreading a node over cells averages its edge noise and lowers every cut, which no point assignment can do. The cut
distance of graph limits only relabels nodes, so this test compares point positions only.

- **Point arms.** Each node sits at one position, on its two bracketing cells (`onehot`):
  - true positions;
  - hard EM (start kept by objective (1));
  - soft EM, argmax: soft EM's cell per node, made a point;
  - the cut-norm E step, argmax;
  - the degree, Fiedler and angular ranks.
  - Soft EM itself is reported as the soft reference.
- **Measures.** The worst cut relative to observed pairs × density, measured three ways as in the drift check:
  optimizer (16 starts, seed 0), fresh (256 starts, seed 1) and coarse (exact over unions of 16 blocks).
- **Test.** For each point arm, the true positions minus that arm, paired over 3 seeds with a t interval, under each
  measure.
  - **The cut norm ranks points correctly on a family** if, under both the fresh and the coarse measures, the truth's
    interval lies below zero against every other point arm.
  - **The objective itself fails** on a family if the truth's interval lies above zero against hard EM or soft EM,
    argmax under either measure.
  - Otherwise the family is mixed.
- **Consequence fixed now.** If the cut norm ranks points correctly on sbm5 and ring, a cut-norm E step over point
  assignments (node moves between cells) is worth building. If the objective fails, it is not, and the report says that
  the per-graph cut norm cannot place nodes at n = 300 even without the soft relaxation.
- **Also reported:** e of each arm, and the Spearman correlation between worst cut and e across the point arms on
  each seed. This is descriptive.

**Results (2026-10-28).** All cuts are worst cuts relative to observed pairs × density, as the mean over 3 seeds. Each
interval is the true positions minus the arm (95%). The e values of the shared arms reproduce `confirm.py`.

| Family | True positions: fresh / coarse | Hard EM: fresh / coarse | Soft EM, argmax: fresh / coarse | Truth − hard EM, fresh | Truth − soft EM argmax, fresh | Verdict |
|---|---|---|---|---|---|---|
| sbm5 | 0.143 / 0.051 | 0.040 / 0.040 | 0.075 / 0.056 | +0.103 [+0.096, +0.111] | +0.069 [+0.050, +0.088] | objective fails |
| ring | 0.145 / 0.053 | 0.141 / 0.090 | 0.146 / 0.055 | +0.004 [−0.005, +0.012] | −0.002 [−0.004, +0.001] | mixed |
| smooth_decay | 0.145 / 0.051 | 0.155 / 0.087 | 0.145 / 0.066 | −0.010 [−0.016, −0.005] | +0.000 [−0.003, +0.003] | mixed |
| powerlaw | 0.144 / 0.053 | 0.094 / 0.045 | 0.100 / 0.055 | +0.050 [+0.040, +0.060] | +0.044 [+0.033, +0.054] | objective fails |

- **The soft relaxation is not the whole story.** Among point positions only, the truth's worst cut is still above hard
  EM's on sbm5 (under both measures; coarse +0.011 [+0.009, +0.013]) and on powerlaw (fresh), and above soft EM,
  argmax under the fresh measure on both. It is also above the cut-norm E step's argmax on ring under both measures
  (+0.030 fresh, +0.020 coarse) and on smooth_decay (fresh), and above the degree rank on powerlaw (fresh). On ring and
  smooth_decay the truth ties the likelihood arms rather than beating them. No family meets "ranks points correctly".
- **The truth sits at a noise floor.** Its fresh worst cut is 0.143 to 0.145 on every family, and its coarse one 0.051
  to 0.053: the same number whatever W is, which is what the sampling noise of A around the true P gives. Fitted
  positions can go below that floor (hard EM reaches 0.040 on sbm5) because they are chosen on the same edges and
  absorb part of the noise. Point assignments overfit the cut, not only soft ones. *Correction (the interval test below):* the larger cause is
  that the cut is taken over cells, and fitted arms put their nodes in far fewer cells (hard EM on sbm5 uses 5), so
  their worst cut ranges over far fewer sets.
- **The cut norm does separate bad orderings from good ones.** The truth is far below the degree, Fiedler and angular
  ranks wherever they are poor (−0.13 to −0.27 fresh), and the Spearman correlation between worst cut and e across the
  point arms is positive on every seed (sbm5 +0.68, ring +0.36 to +0.39, smooth_decay +0.71 to +0.82, powerlaw +0.32 to
  +0.46). It fails only among positions already close to the truth, where the differences fall below the noise floor.
- **Consequence (as fixed).** The cut norm does not rank points correctly on sbm5 or ring, so a cut-norm E step over
  point assignments is not built. At n = 300 the per-graph cut norm cannot place nodes, even without the soft
  relaxation.

### Using the cut norm to choose, not to fit (fixed 2026-10-28, committed before the run)

The same script and graphs. Fitting positions to the cut norm failed, but cut distance is the right yardstick for a
fitted graphon. This test uses it only to *select* among the outputs of likelihood EM.

- **Rule.** For each graph, from the three runs of soft EM (one per start: Fiedler, degree, angular), keep the run
  with the smallest fresh worst cut. Do the same for hard EM. The truth is never used.
- **Comparison.** `confirm.py`'s rule keeps the run with the highest objective (1).
- **Test.** d = e(cut-selected) − e(likelihood-selected), paired over 3 seeds with a t interval, for soft and for hard EM.
  - Cut selection is *better* if the interval lies below zero.
  - It is *worse* if the interval lies above zero.
  - Otherwise the two rules *tie*.
- **Also reported:** how often the two rules pick the same start. The best start per seed (the lowest e, which uses
  the truth) is reported as a ceiling, descriptive only.
- **Smoke test (both tests).** sbm5, seed 100, 1 graph; checks only that the script runs. The smoke JSON is deleted.

**Results (2026-10-28).** d = e(cut-selected) − e(likelihood-selected), mean over 3 seeds with a 95% interval;
"agree" counts graphs where both rules keep the same start, out of 30. The ceiling is the lowest e of any single
start on each seed (it uses the truth); per-graph selection can beat it, as soft EM does on sbm5.

| Family | Soft EM: d | Agree | Soft EM e (likelihood) / ceiling | Hard EM: d | Agree | Hard EM e (likelihood) / ceiling |
|---|---|---|---|---|---|---|
| sbm5 | +0.025 [−0.078, +0.128], tie | 17 | 0.229 / 0.274 | +0.004 [−0.019, +0.027], tie | 27 | 0.375 / 0.463 |
| ring | +0.020 [−0.053, +0.092], tie | 26 | 0.435 / 0.435 | +0.285 [+0.227, +0.344], **worse** | 6 | 0.568 / 0.568 |
| smooth_decay | +0.005 [−0.008, +0.017], tie | 24 | 0.406 / 0.406 | +0.126 [+0.103, +0.148], **worse** | 11 | 0.503 / 0.503 |
| powerlaw | −0.000 [−0.000, +0.000], tie | 11 | 0.312 / 0.312 | −0.000 [−0.001, +0.001], tie | 9 | 0.349 / 0.348 |

- **Cut-norm selection never helps.** It ties the likelihood rule for soft EM on all four families, and is worse for
  hard EM on ring (+0.285) and smooth_decay (+0.126). On powerlaw every start reaches the same answer, so neither rule
  can matter (the low agreement there is choice among identical runs).
- **The likelihood rule is already at the ceiling.** For soft EM it matches the best single start on ring,
  smooth_decay and powerlaw, and beats it on sbm5 by choosing per graph. There is little room for any selection rule.
- **Why hard EM goes wrong.** On ring and smooth_decay, hard EM's worst cut is at or above the noise floor from every
  start (0.135 to 0.19 fresh, against the truth's 0.145), so the cut picks among starts largely by noise. It often keeps
  a start whose e is 0.19 to 0.35 worse; the likelihood separates them.
- **For the report.** The cut norm is a usable yardstick for gross failures (it ranks the rank orderings correctly),
  but at n = 300 it is too noisy to choose among reasonable fits, let alone to fit them.

### A cut norm with less noise to absorb: intervals and held-out pairs (fixed 2026-10-28, committed before the run)

`confirm_intervalcut.py`, true W, all four families, on `confirm.py`'s graphs (same seeds and draws). The two tests
above failed for one reason: the worst cut is a maximum over every pair of cell sets. Over that many sets, edge noise
alone sets a floor (about 0.14), and positions fitted to the same edges go below it by absorbing noise. Two measures
remove one or both parts of that.

- **Interval cut.** The maximum is restricted to interval × interval sets of cells (linear intervals on every
  family, ring included). Positions live on a line, so the misplacements that matter are runs of positions. There
  are about 10^9 such pairs of sets, against 2^512, so the noise floor should be far lower. The value is exact (for
  each pair of row bounds, the best column interval is the spread of the column prefix sums), so there is no
  optimizer and no start; it is checked against brute force on small matrices. It is computed on the observed pairs,
  relative to observed pairs × density.
- **Held-out interval cut.** The same, on the 10% of pairs that every E step hides (`prepare`'s hidden pairs),
  relative to hidden pairs × density. The noise there is independent of the fit, so fitted positions cannot absorb
  it. There are only about 150 hidden edges per graph, so this measure is noisy, and it cannot be fitted to (fitting
  would use the hidden pairs). Its use is selection.
- **Descriptive only:** the any-subset worst cut on the hidden pairs (fresh ascent, 256 starts, seed 1), which
  separates the effect of fewer sets from the effect of independent noise.
- **Arms.** As in the point test: the true positions; hard EM; soft EM, argmax; the cut-norm E step, argmax; the
  degree, Fiedler and angular ranks. Soft EM and the cut-norm E step (soft R) are also reported against the truth
  (truth minus arm, with an interval) but do not enter the verdict.
- **Test 1, per measure (interval, held-out).** The truth minus each point arm, paired over 3 seeds with a t interval.
  - **Ranks points correctly** on a family if the truth's interval lies below zero against every other point arm.
  - **Objective fails** if it lies above zero against hard EM or soft EM, argmax.
  - Otherwise **mixed**.
- **Test 2, per measure (interval, held-out).** Per graph, among each kind of EM's three starts, keep the smallest cut.
  d = e(cut-selected) − e(likelihood-selected), paired over 3 seeds: *better* if the interval lies below zero, *worse*
  if above, else *tie*. How often the two rules agree is also reported.
- **Consequences fixed now.**
  - If the interval cut ranks points correctly on sbm5 and ring, build an interval-cut E step and rerun H2 with it on
    all four families. If it does so on some families only, build it and rerun H2 on those families only, reported as
    exploratory and outside this protocol.
  - If the interval cut fails or is mixed on every family, the report concludes that at n = 300 the per-graph cut
    norm cannot place nodes, whether as a loss, an interval-restricted loss or a selection rule.
  - The held-out measure has no fitting consequence. If it is *better* at selection on any family, the report
    recommends it as a selection rule there.
- **Also reported:** e of each arm, and the Spearman correlation between each measure and e across the point arms on
  each seed (descriptive).
- **Smoke test.** sbm5, seed 100, 1 graph; checks only that the script runs. The smoke JSON is deleted.

**Results (2026-10-28).** Mean over 3 seeds; intervals are the truth minus the arm (95%). Interval cut relative to
observed pairs × density; held-out cut relative to hidden pairs × density.

| Family | Truth: interval / held-out | Truth − hard EM: interval | Truth − soft EM argmax: interval | Truth − hard EM: held-out | Truth − soft EM argmax: held-out | Verdict: interval / held-out |
|---|---|---|---|---|---|---|
| sbm5 | 0.039 / 0.107 | +0.003 [−0.000, +0.006] | −0.002 [−0.004, +0.001] | +0.013 [+0.006, +0.020] | +0.012 [+0.010, +0.015] | mixed / fails |
| ring | 0.040 / 0.128 | −0.046 [−0.071, −0.021] | −0.003 [−0.009, +0.003] | −0.012 [−0.050, +0.027] | +0.004 [−0.020, +0.029] | mixed / mixed |
| smooth_decay | 0.039 / 0.122 | −0.034 [−0.049, −0.019] | −0.014 [−0.025, −0.002] | −0.006 [−0.022, +0.010] | −0.011 [−0.023, +0.002] | **correct** / mixed |
| powerlaw | 0.040 / 0.113 | +0.003 [−0.006, +0.013] | −0.015 [−0.025, −0.005] | −0.028 [−0.045, −0.011] | −0.039 [−0.057, −0.020] | mixed / mixed |

- **Intervals lower the floor and fix most of the ranking, but not all of it.** The truth's worst cut falls from 0.144
  (any subset) to 0.039 to 0.040 (intervals), and the truth is no longer above hard EM or soft EM, argmax on any
  family. It ranks points correctly on smooth_decay. Elsewhere it only ties hard EM (sbm5, powerlaw) or soft EM,
  argmax (sbm5, ring), and it stays above the cut-norm E step's argmax on sbm5 (+0.010) and ring (+0.015).
- **Soft R still beats the truth.** Under the interval cut the truth is above soft EM (+0.008 to +0.027) and the
  cut-norm E step (+0.021 to +0.036) on every family, all intervals above zero.
- **Held-out pairs alone do not fix it.** On sbm5 the truth is above hard EM and soft EM, argmax even on the pairs no
  fit has seen. Elsewhere the held-out measure is mixed (about 150 hidden edges per graph, so intervals are wide). It
  does track e best across point arms: Spearman +0.57 to +1.00 per seed, against +0.57 to +0.96 for the interval cut.
- **Selection.** No rule is better on any family. The interval pick and the held-out pick tie the likelihood pick
  everywhere except hard EM on ring, where both are worse (+0.289 and +0.138).
- **Consequence (as fixed).** The interval cut ranks points correctly on smooth_decay only, so an interval-cut E step
  over point assignments is built and H2 rerun on smooth_decay only, as exploratory. The held-out measure is not
  better at selection on any family, so it is not recommended.
- **What the descriptive measure shows: the cut is over cells, not nodes.** On the hidden pairs, which no fit has
  seen, the any-subset worst cut is 0.42 to 0.43 for the truth and 0.11 to 0.39 for hard EM (0.11 on sbm5). Absorbing
  noise cannot explain that. A post-hoc check on one graph per family (seed 0, graph 0;
  descriptive) counts the cells each arm occupies:

  | Family | True positions | Hard EM | Cut-norm E step, argmax | Fiedler rank |
  |---|---|---|---|---|
  | sbm5 | 256 | 5 | 37 | 256 |
  | ring | 256 | 107 | 94 | 256 |
  | smooth_decay | 256 | 112 | 133 | 256 |
  | powerlaw | 256 | 131 | 137 | 256 |

  `cut_matrix` sums the graph into cells before taking the maximum, so it ranges over sets of *cells*. An arm that
  puts its nodes in few cells is measured over few sets: on sbm5, hard EM's worst cut is a maximum over a 5 × 5
  matrix. The true positions put about one node per cell and face the full noise. So the cell-level cut is not
  comparable across point arms that occupy different numbers of cells. This confounds the point test above and this
  one; a soft R spread over every cell is affected differently (by averaging, as noted earlier).

### The cut norm over node sets (fixed 2026-10-28, committed before the run)

`confirm_nodecut.py`, true W, all four families, on `confirm.py`'s graphs (same seeds and draws). The interval run
showed that `cut_matrix` sums the graph into cells before the maximum, so an arm with few occupied cells is measured
over few sets. Here the worst cut is taken over sets of *nodes*, of the n × n matrix obs ∘ (A − R W Rᵀ): the cut
distance between the graph and W at fixed labels. The noise term obs ∘ (A − P) is then identical for every arm. Arms
differ only by their bias P − R W Rᵀ, so soft and point arms are comparable, and all of them enter the test.

- **Measures.**
  - *node*: on the observed pairs, alternating ascent with 256 starts, seed 1, relative to observed pairs × density.
  - *node held-out*: the same on the 10% hidden pairs, relative to hidden pairs × density.
  - *node check* (descriptive): the observed-pair cut by a second ascent, 16 starts, seed 0. Agreement with *node*
    shows the ascent has converged; there is no exact value at n = 300.
- **Arms.** True positions; hard EM; soft EM, argmax; the cut-norm E step, argmax; the degree, Fiedler and angular
  ranks; soft EM; the cut-norm E step.
- **Expectation for the held-out measure.** The hidden noise is independent of every fit, so for symmetric noise the
  expected worst cut of noise minus any fixed bias is at least that of the noise alone. The truth should therefore be
  at or below every arm on the hidden pairs, up to the asymmetry of Bernoulli noise. A clear failure there would point
  at the ascent, not the objective.
- **Test 1, per measure (node, node held-out).** The truth minus each arm, paired over 3 seeds with a t interval.
  - **Ranks all arms correctly** on a family if the interval lies below zero against every other arm.
  - **Ranks points correctly** if it does so against every point arm but not every soft arm.
  - **Objective fails** if it lies above zero against hard EM, soft EM, argmax or soft EM.
  - Otherwise **mixed**.
- **Test 2, per measure.** Per graph, among each kind of EM's three starts, keep the smallest cut;
  d = e(cut-selected) − e(likelihood-selected), paired over 3 seeds: *better* if the interval lies below zero, *worse*
  if above, else *tie*. Agreement counts are reported.
- **Consequences fixed now.**
  - If the node cut on observed pairs ranks all arms correctly on sbm5 and ring, build a node-level cut-norm E step
    (the existing E step's gradient scheme, on obs ∘ (A − R W Rᵀ), warm-started from soft EM) and rerun H2 with it on
    all four families. If it does so on some families only, build it and rerun H2 on those, as exploratory.
  - If it ranks only points correctly, or is mixed or fails everywhere, no E step is built. The report concludes
    that at n = 300 the cut norm, even at the node level, cannot place nodes.
  - If the held-out node cut is *better* at selection on any family, the report recommends it as a selection rule
    there.
- **Amendment to the interval protocol above.** Its consequence (an interval-cut E step and an H2 rerun on
  smooth_decay) is dropped, not deferred. After that run, the interval cut was found to share the cell-occupancy
  confound: an arm with few occupied cells has fewer distinct intervals of nodes. Its pass on smooth_decay cannot be
  told apart from that effect. This test replaces it.
- **Also reported:** e of each arm, and the Spearman correlation between each measure and e across all arms on each
  seed (descriptive).
- **Smoke test.** sbm5, seed 100, 1 graph; checks only that the script runs. The smoke JSON is deleted.

**Results (2026-10-28).** Mean over 3 seeds; intervals are the truth minus the arm (95%). The second ascent (node
check, 16 starts) is 0.001 to 0.003 below the first on every arm and family, with the same ordering, so the ascent has
converged to within the differences that matter. The e values reproduce `confirm.py`.

| Family | Truth: node / held-out | Truth − hard EM: node | Truth − soft EM: node | Truth − hard EM: held-out | Truth − soft EM: held-out | Held-out: arms below zero | Verdict: node / held-out |
|---|---|---|---|---|---|---|---|
| sbm5 | 0.195 / 0.562 | −0.002 [−0.004, +0.001] | +0.000 [−0.001, +0.001] | −0.004 [−0.009, +0.000] | −0.003 [−0.005, −0.001] | 7 of 8 | mixed / mixed |
| ring | 0.196 / 0.574 | −0.021 [−0.035, −0.007] | +0.001 [+0.001, +0.002] | −0.019 [−0.023, −0.015] | −0.005 [−0.011, +0.002] | 5 of 8 | fails / mixed |
| smooth_decay | 0.197 / 0.568 | −0.008 [−0.013, −0.003] | +0.007 [+0.003, +0.010] | −0.015 [−0.026, −0.005] | −0.005 [−0.008, −0.003] | 6 of 8 | fails / mixed |
| powerlaw | 0.193 / 0.558 | +0.070 [+0.062, +0.079] | +0.057 [+0.050, +0.063] | −0.014 [−0.028, −0.000] | −0.020 [−0.024, −0.017] | 7 of 8 | fails / mixed |

- **On the pairs the fit used, fitted positions absorb noise.** With every arm facing the same noise, the truth is
  still above soft EM on ring and smooth_decay, and above the cut-norm E step (soft and argmax) on all four families.
  On powerlaw it is above every fitted arm by +0.06 to +0.07: the fits match each node's realised degree, and a node's
  degree noise is the direction the worst cut finds. So the node-level cut fails on ring, smooth_decay and powerlaw,
  and is mixed on sbm5.
- **On the hidden pairs, the truth is lowest, as expected, but only barely.** The truth's held-out cut is below every
  arm's on every family: all 32 mean differences are negative, and 25 of the 32 intervals lie below zero. None lies
  above. That confirms the expectation fixed in the protocol. But the noise floor is about 0.56 and the differences are
  0.002 to 0.02 (about 150 hidden edges per graph), so it is far too noisy to be decisive. The held-out cut tracks e
  well across arms: Spearman +0.53 to +0.98 per seed.
- **Selection.** No rule is better on any family. The node pick is worse on sbm5 and ring (both kinds) and on
  smooth_decay (hard EM). The held-out pick is worse for hard EM on sbm5, ring and smooth_decay and for soft EM on
  ring; everything else ties.
- **Consequence (as fixed).** The node cut on observed pairs ranks no family correctly, so no E step is built, and the
  held-out node cut is not better at selection anywhere. At n = 300 the cut norm, even at the node level, cannot place
  nodes.
- **The three cut norm tests together.**
  1. Over cells, the cut is confounded by how many cells an arm occupies.
  2. Over nodes, on the pairs the fit used, fitted positions absorb noise and score below the truth.
  3. Over nodes, on independent pairs, the truth scores lowest, as the cut norm's theory says it should. But with 10%
     of pairs the signal is about 1% of the noise floor.

  So the cut norm is the right criterion in expectation only on data the fit has not seen. A cross-fitted version
  (fit on half the pairs, measure on the other half, and swap) would raise its signal. That is left as future work.

## Results so far (2026-10-02)

Pairwise error against the truth, relative to density, lower is better; W fixed to the truth unless noted.

| Family | Degree rank | Fiedler rank | Hard EM | Soft EM | Soft EM, learned W |
|---|---|---|---|---|---|
| smooth_decay | 1.024 | 0.525 | 0.448 | 0.426 | 0.449 |
| powerlaw | 0.254 | 0.856 | 0.303 | 0.310 | 0.599 |
| sbm5 | 1.015 | 0.648 | 0.157 | 0.093 | 0.108 |
| ring | 1.159 | 0.799 | 0.688 | 0.522 | 0.817 |

Pass rule (fixed before the run: soft EM at the true W beats the Fiedler rank on every family) holds on all four. Soft EM
beats hard EM where the posterior is multimodal (sbm5, ring) and π stays within 0.2 bits of uniform. EM recovers from a
bad start (powerlaw from Fiedler: rank correlation 0.08 to 0.77) but does not beat a good one (degree rank 0.82 there).
Learning W works on sbm5 and smooth_decay and not yet on powerlaw and ring. Cut distance of the learned W (uniform π,
4 rounds) to the truth, relative to density, fine-grid ascent with the certified coarse interval in brackets:

| Family | EM alignment | Identity | Degree sorted | Constant graphon |
|---|---|---|---|---|
| smooth_decay | 0.070 [0.059, 0.346] | 0.057 [0.055, 0.119] | 0.165 [0.047, 0.814] | 0.171 |
| powerlaw | 0.253 [0.230, 0.533] | 0.274 [0.272, 0.336] | 0.226 [0.225, 0.354] | 0.319 |
| sbm5 | 0.051 [0.040, 0.297] | 0.057 [0.045, 0.234] | 0.181 [0.154, 1.178] | 0.160 |
| ring | 0.145 [0.145, 0.516] | 0.100 [0.099, 0.291] | 0.161 [0.156, 0.936] | 0.152 |

Cut-norm E step (`CUT=1` default, `CUT_STEPS` 60, `CUT_K` cells seen by the objective, 256): minimises the cut norm of
RᵀAR − W∘(Rᵀ obs R) by alternation (inner worst cut, outer Adam step on softmax logits), warm-started from soft EM at the
true W. Negative result at n 300: the worst cut falls on every family (soft R 0.037 → 0.018 on sbm5) but pair error gets
worse on three of four (sbm5 0.093 → 0.184, ring 0.522 → 0.567, smooth_decay 0.426 → 0.454; powerlaw 0.310 → 0.288) and
grows with the step count. The true positions sit at a worst cut of ~0.18 (sampling noise) while any fitted assignment
reaches 0.02 to 0.08, so the minimiser is not the truth; posterior entropy is unchanged, so softness is not the leak.
`CUT_K=16` does not help. Numbers under `cut-norm EM` in the JSONs. Next, if picked up again: cut norm as a penalty on
the likelihood or as the M-step objective, not an E-step replacement.

The EM alignment is the per-graph matching (pooling the coupling over graphs is flat under W's symmetries); it matches
identity on sbm5 and smooth_decay and beats degree sorting on all four. Learned π moves these by under 0.01 except
powerlaw (0.299). Full records in `results/em_positions_*.json` under `W_recovery_*`. Write-up: `writeup/method.tex`
(method and the comparison with Sischka & Kauermann 2022, arXiv 1903.06936, the closest prior work).
