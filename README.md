# graphon-em

Latent node positions under a graphon by EM. Noah Dahle's Advanced ML class project (started 2026-10-01). Separate from the
graphdiff paper repo on purpose: it uses graphdiff as a library (synthetic graphon families, dataset splits, degree and
Fiedler rankings, the sort-and-smooth estimator) and reads a few of its recorded fits, but nothing here changes the paper's
code, defaults, or queues, and it runs on CPU only.

## Layout

    src/               every script (experiments, figures, reports); they find each other through src/ and write to
                       results/ and writeup/figures/ at the repo root
    tests/             checks of the data shuffles, the node-order fix, the GW ordering and the SDP cut bound
    results/           results JSON and report files (results/final_summary.md: the final report's tables)
    writeup/           the midway report (midway_neurips.tex, .pdf), its bib, style and LLM-prompt appendix, and figures/
    data/              football data (raw API pulls are gitignored)
    run.sh             the CPU wrapper (below)
    final_run.sh       the final-report runs: cpu (items 1-3), gpu (item 4), report
    PROTOCOL_final.md  the final-report protocol, committed before the runs

## Setup

The graphdiff checkout is expected at `../graphdiff` (override with `GRAPHDIFF=/path`). Everything runs through the wrapper,
which puts graphdiff and `src/` on `PYTHONPATH`, uses the digress conda interpreter, and nices the process. A bare
script name is looked up in `src/`:

    ./run.sh em_positions.py gph_sbm5_n300            # families: smooth_decay, powerlaw, sbm5, ring (n 300 splits)
    ./run.sh confirm.py gph_sbm5_n300                 # H1/H2 confirmatory run
    ./run.sh cutnorm.py                               # self-check
    ./run.sh tests/test_relabel.py                    # a test, by its path from the repo root
    python3 src/final_summary.py                      # the final report's tables -> results/final_summary.md

Environment knobs: `ROUNDS` (EM rounds for the learned-W arms, 4), `QUICK=k` (first k graphs). Outputs go to `results/`
as JSON. The runs' console logs are not part of the submission: every result cited here is in a JSON or report file.

**Archived for the submission (2026-12-07).** Scripts and results that neither the midway report nor the final items
use were moved out of the repo, along with the run logs, the proposal and its figures, and LaTeX build files. The
committed ones are in git history, last at commit 9c8ca54. These are `e_prelim.py`, `compare_prefix.py`, `em_spacing.py`,
`em_order_probe.py`, `figure_key.py`, `figure_scaling.py`, `results/prefix_4d8069c/`, their results, `writeup/proposal.tex`
and `writeup/method.tex`. The item 4 data splits (`results/final_h3/splits/`) are rebuilt exactly by `final_h3_splits.py`.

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
- Archived (git history, last at commit 9c8ca54):
  - `e_prelim.py`: e for `em_positions.py`'s true-W arms, before and after the node-order fix; the numbers the proposal
    quotes.
  - `compare_prefix.py`: old against new for the node-order amendment (2026-11-01); its table is kept below.
  - `em_spacing.py`: the earlier question, learning the position density π instead of even spacing. Finding: learned
    spacing repairs a misfit W rather than recovering position structure; π collapses to a few atoms (TV to uniform
    0.78 to 0.98), which is the block-model rearrangement of W, not new information.
  - `em_order_probe.py`: the 2026-10-01 probe that started the project (Facebook, n ≤ 6000): EM under even spacing does
    not beat the Fiedler rank on held-out edges (top-4E recall flat at 0.244), free positions do (about 0.40).
- `dd_data.py`, `confirm_dd.py`, `figure_dd.py`, `test_dd_shuffle.py`: TU DD protein graphs as an H1 test; dropped,
  because the truth is not a fixed point of soft EM under its own W (exploratory section below).
- `football_data.py`, `football_valid.py`, `confirm_football.py`, `figure_football.py`, `test_football_shuffle.py`:
  college football seasons 2014–2019 (CFBD API, key from the environment), the step-3 stability check, then H1 with
  seeded splits and leave-one-season-out (exploratory section below).
- `cut_sdp.py`, `test_cut_sdp.py`, `cut_bracket.py`, `cut_degree.py`: a certified upper bound on the cut norm
  (Alon–Naor SDP, dual certificate) to bracket `cutnorm.py`'s lower bound, at n 300 and over a grid of n and degree.
  Certification only, used in no objective.
- `gw_order.py`, `test_gw_order.py`, `confirm_gw.py`: Gromov–Wasserstein ordering baseline (true W, alternating with
  learned W, barycenter) beside degree, Fiedler, angular and soft EM.
- `downstream_paras.py`, `downstream_report.py`: the downstream test, EM positions in place of the Fiedler rank in the
  graphon-prior generator (PARAS, unchanged, run on GPU) and its report.

## Confirmatory protocol for H1 and H2 (fixed 2026-10-28, committed before the run)

`confirm.py`, W fixed to the truth, four families. Where it departs from the proposal, the departure and its reason:

- **Seeds.** Seed s ∈ {0, 1, 2} draws K = 10 fresh graphs of n = 300 from the true W with graphdiff's split sampler
  (average degree 10) and the 10% hold-out mask. All arms see the same graphs and masks. (em_explore.py's seeds only
  re-drew the mask on the fixed split, which made them near-identical.)
- **Score.** e(R) = ‖P̂ − P‖_F / ‖P‖_F as in the proposal: over i ≠ j, pooled over the seed's 10 graphs, with
  P̂ᵢⱼ = rᵢᵀ W rⱼ. Point positions (rank orderings) enter as bilinear weights on their two bracketing cells, so that
  P̂ = W(uᵢ, uⱼ) and the true positions score exactly 0. The old pair error is reported next to it.
- **Likelihood solution ("soft EM").** Damped mean field, 40 passes, run from the Fiedler, degree, and angular starts.
  Both spectral starts use the normalised adjacency N = D^-1/2 A D^-1/2, not the Laplacian D − A: Fiedler sorts by
  eigenvector 2 of N (eigenvalues descending, per connected component), and angular sorts by the angle of eigenvectors
  2 and 3 of N. Each graph keeps the run with the highest objective (1) on its observed pairs, so the truth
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

### Confirmatory results (rerun 2026-11-01 under the node-order fix)

e is the mean over 3 seeds; the paired 95% intervals are on per-seed differences (t, 2 dof). Pre-fix values are in
the old-against-new section after the amendment.

| Family | Soft EM | Best competitor | H1: soft − best | Cut-norm E step | H2: cut − soft | Worst cut, soft → cut (truth) |
|---|---|---|---|---|---|---|
| sbm5 | 0.229 | hard EM 0.362 | **−0.133 [−0.171, −0.095]** | 0.388 | +0.159 [+0.150, +0.169] | 0.033 → 0.017 (0.143) |
| ring | 0.435 | angular rank 0.550 | **−0.115 [−0.122, −0.108]** | 0.470 | +0.035 [+0.029, +0.042] | 0.046 → 0.012 (0.144) |
| smooth_decay | 0.406 | hard EM 0.502 | (−0.096 [−0.104, −0.088]) | 0.423 | +0.017 [+0.013, +0.021] | 0.031 → 0.007 (0.145) |
| powerlaw | 0.312 | degree rank 0.326 | (−0.014 [−0.027, −0.002]) | 0.319 | +0.007 [+0.002, +0.013] | 0.016 → 0.007 (0.144) |

- **H1 holds** on sbm5 and ring. It holds only with the start chosen by the objective. With the literal Fiedler start it
  fails on both families: on sbm5 soft − hard EM is −0.138 [−0.319, +0.043], and on ring soft − angular rank is
  +0.135 [+0.072, +0.197]. The start rule picks angular on all 30 ring graphs and Fiedler on all 30 smooth_decay graphs,
  and mixes starts on sbm5. On sbm5 the mix (0.229) beats every single start (≥ 0.322).
- **H2 is not refuted.** The cut-norm E step raises e on every family, and every interval lies above zero, while the
  worst cut falls on every family to well below its value at the true positions. The argmax variant is worse still.
- **Powerlaw, descriptive (no H1 verdict).** Soft EM is now below the degree rank, −0.014 [−0.027, −0.002]; before
  the fix it was above, +0.012 [+0.006, +0.019]. The degree rank's e rose from 0.300 to 0.326 (paired new − old
  +0.027 [+0.021, +0.033]); soft EM's did not move (+0.000).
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

**Results (rerun 2026-11-01 under the node-order fix).** H2 is not refuted with W learned, and the gap is wider than at
the true W. The cut-norm loop pulls W almost back to the constant graphon. Both families are conclusive: the likelihood
arm's W sits well below the constant graphon. The start rule picked angular on every sbm5 seed and Fiedler on every
smooth_decay seed, as before the fix.

| Family | e, likelihood | e, cut-norm | e, cut − likelihood | Cut distance of W to truth (likelihood, cut-norm; constant graphon) |
|---|---|---|---|---|
| sbm5 | 0.282 | 0.662 | +0.380 [+0.306, +0.454] | 0.053, 0.151; 0.160 |
| smooth_decay | 0.415 | 0.530 | +0.114 [+0.111, +0.118] | 0.074, 0.159; 0.171 |
| ring (amendment) | 0.448 | 0.594 | +0.146 [+0.128, +0.163] | 0.041, 0.087; 0.152 |
| powerlaw (amendment) | 0.314 | 0.412 | +0.098 [+0.095, +0.100] | 0.107, 0.164; 0.319 |

On sbm5 the likelihood arm's e moved from 0.262 to 0.282 (paired new − old +0.020 [−0.030, +0.070]) with the same
start on every seed.

Reading: each graph's cut-norm E step fits that graph's sampling noise, and the M step then averages those
noise-fitted positions into a flatter W. The next round has less structure to place nodes by, so the error compounds,
as expected from the true-W result.

**Amendment results (ring, powerlaw).** With the start rule, learned-W EM no longer fails on either family, which was
the proposal's main expected failure. The likelihood arm reaches e 0.448 on ring and 0.314 on powerlaw, against 0.435
and 0.312 for soft EM at the true W. The start rule picked angular on every ring seed and degree on every powerlaw seed.
Both families are conclusive, and H2 is again not refuted. On powerlaw, the EM alignment overstates the cut distance:
it is 0.107, while the identity alignment gives 0.017 for the likelihood arm.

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

**Results (rerun 2026-11-01 under the node-order fix).** Values are e, the mean over 3 seeds, with paired 95%
intervals. The `confirm.py` arms reproduced exactly.

| Family | Soft EM, Fiedler start (40 / 25k passes) | Gibbs, Fiedler start | Soft EM, selected | Gibbs, selected | Gibbs with S–K readout | Soft EM − S–K baseline |
|---|---|---|---|---|---|---|
| sbm5 | 0.332 / 0.285 | 0.229 | 0.229 | 0.226 | 0.336 | −0.107 [−0.112, −0.101] |
| ring | 0.685 / 0.574 | 0.450 | 0.435 | 0.422 | 0.709 | −0.275 [−0.291, −0.259] |
| smooth_decay | 0.406 / 0.406 | 0.406 | 0.406 | 0.406 | 0.466 | −0.060 [−0.063, −0.057] |
| powerlaw | 0.312 / 0.312 | 0.314 | 0.312 | 0.314 | 0.326 | −0.014 [−0.023, −0.005] |

- **The ring failure is mean field's local optimum, not multimodality of the posterior.** Gibbs from the Fiedler start
  reaches 0.450, against 0.685 for mean field from the same start (−0.234 [−0.294, −0.174]). With 25,000 passes, about
  the same wall-clock, mean field is still stuck at 0.574 (−0.123 [−0.183, −0.064]). The sampler depends less on the
  start than mean field does, though not fully: on ring the chains from degree and angular reach 0.421 and 0.422, the
  Fiedler chain 0.450. The likelihood pick spreads over all three starts (ring 8 / 10 / 12 of 30 angular / Fiedler
  / degree; sbm5 16 / 5 / 9). On sbm5 the effect has the same sign but the interval includes zero, because mean field
  from Fiedler varies a lot between seeds. On smooth_decay and powerlaw the two methods agree.
- **Mean field plus start selection matches Gibbs** to within ±0.015 on every family, at roughly 1/600 of the compute
  (3 × 40 passes against 3 chains of 14.5 s). Ring is the one family where Gibbs is ahead with an interval below zero:
  −0.013 [−0.019, −0.006]. On powerlaw selected Gibbs minus soft EM is +0.002 [−0.000, +0.004]; before the fix its
  interval lay above zero (+0.001 [+0.000, +0.003]).
- **The S–K readout, not the sampler, is what loses.** Ranking posterior means and spreading them evenly costs +0.287
  on ring, +0.110 on sbm5, +0.061 on smooth_decay, and +0.012 on powerlaw, all with intervals above zero. On
  symmetric graphons a posterior mean averages across equivalent positions. Soft EM beats the S–K baseline on all four
  families.
- The predictive and marginal readouts agree to within 0.005 (largest on ring from Fiedler, 0.450 / 0.455), so the
  samples carry no useful dependence beyond the marginals at this n.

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

**Convergence check results (rerun 2026-11-01 under the node-order fix; ring, seed 0, 10 graphs, 5000 sweeps).** The
chains do **not** count as converged under the rule above, so the claim about Bayes-optimal e is not made.

| Chain (predictive e) | 1000 sweeps | 5000 sweeps |
|---|---|---|
| From degree | 0.421 | 0.423 |
| From angular | 0.423 | 0.423 |
| From Fiedler | 0.463 | 0.443 |
| Selected by log-likelihood | 0.423 | 0.422 |

(The 1000-sweep column is seed 0 of the main Gibbs run. The rerun records every start's chain there; the pre-fix run
recorded only the Fiedler and selected chains, 0.443 and 0.423.)

- **The agreement test fails.** The degree and angular chains agree, and the selected chain matches its 1000-sweep
  value. But the Fiedler chain is 0.020 behind at 5000 sweeps (0.040 at 1000), so the spread across the three chains
  exceeds 0.01. On some graphs the Fiedler chain sits in a separate mode it does not leave in 5000 sweeps. Ring's
  posterior is therefore not fully explored by single-site Gibbs either.
- **The earlier reading needs one qualification.** The ring failure of mean field from Fiedler (0.701) is still mostly
  a mean-field local optimum: Gibbs from the same start reaches 0.443, and mean field with 25,000 passes reaches 0.573.
  But a small residual (0.020) is multimodality that the sampler shares.
- **Soft EM with start selection is within 0.016 of the best chain found** (0.438 against 0.422).
- **The longer chains drift along the ring's rotation symmetry**, so the marginal readout degrades while the predictive
  readout does not: marginals 0.434 against predictive 0.422 (at 1000 sweeps they agreed to 0.002). This is why the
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

**Results (rerun 2026-11-01 under the node-order fix).** All values are worst cuts relative to observed pairs ×
density, as the mean over 3 seeds. "Drop" is the cut-norm step minus soft EM, with a 95% interval. The e values
reproduce `confirm.py`.

| Family | Soft EM: optimizer / fresh / coarse | Cut-norm step: optimizer / fresh / coarse | Drop, coarse | True positions: fresh / coarse |
|---|---|---|---|---|
| sbm5 | 0.033 / 0.033 / 0.032 | 0.017 / 0.020 / 0.018 | −0.014 [−0.018, −0.010] | 0.143 / 0.051 |
| ring | 0.046 / 0.046 / 0.038 | 0.012 / 0.013 / 0.008 | −0.030 [−0.039, −0.021] | 0.145 / 0.053 |
| smooth_decay | 0.031 / 0.031 / 0.030 | 0.007 / 0.007 / 0.004 | −0.026 [−0.028, −0.024] | 0.145 / 0.051 |
| powerlaw | 0.016 / 0.016 / 0.014 | 0.007 / 0.007 / 0.004 | −0.010 [−0.012, −0.008] | 0.144 / 0.053 |

- **No drift.** The drop is real under all three measures on every family. The fresh ascent, with 16× the starts and
  a seed the optimizer never saw, finds essentially the same worst cut as the optimizer's own ascent. The exact coarse
  value falls by about as much. So the cut-norm E step really does minimise the cut norm, and H2's verdict rests on
  the objective, not on a weak optimizer.
- **The objective ranks positions the wrong way.** Even by exact enumeration at 16 blocks, the true positions have a
  *larger* worst cut than soft EM on every family: +0.015 to +0.038, all intervals above zero. On powerlaw the gap is
  about 3× soft EM's own coarse worst cut. On the fine grid the gap is +0.10 to +0.13. At n = 300, the empirical cut norm against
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

**Results in n (rerun 2026-11-01 under the node-order fix).** e at the true W, mean over 3 seeds × 10 graphs, at
n = 100 / 300 / 1000. The cut-norm excess is the cut-norm step minus soft EM, with a 95% interval. The worst cut is
the optimizer's measure, relative to observed pairs × density.

| Family | Soft EM | Best competitor | Cut-norm excess, n = 100 | n = 300 | n = 1000 | Worst cut, soft EM / truth |
|---|---|---|---|---|---|---|
| sbm5 | 0.827 / 0.229 / 0.081 | hard EM 0.991 / 0.362 / 0.084 | +0.102 [+0.026, +0.178] | +0.159 [+0.150, +0.169] | +0.027 [+0.023, +0.032] | 0.092 / 0.354, 0.033 / 0.143, 0.011 / 0.044 |
| ring | 0.758 / 0.435 / 0.235 | hard EM 0.925, angular 0.550, hard EM 0.318 | +0.036 [+0.019, +0.053] | +0.035 [+0.029, +0.042] | +0.026 [+0.022, +0.030] | 0.101 / 0.345, 0.046 / 0.144, 0.025 / 0.044 |
| smooth_decay | 0.672 / 0.406 / 0.233 | Fiedler rank 0.856, hard EM 0.502, hard EM 0.266 | +0.032 [+0.025, +0.039] | +0.017 [+0.013, +0.021] | +0.009 [+0.009, +0.010] | 0.078 / 0.348, 0.031 / 0.145, 0.013 / 0.046 |
| powerlaw | 0.483 / 0.312 / 0.184 | degree 0.531 / 0.326 / 0.188 | +0.007 [−0.004, +0.019] | +0.007 [+0.002, +0.013] | +0.004 [+0.004, +0.004] | 0.042 / 0.336, 0.016 / 0.144, 0.005 / 0.045 |

- **Soft EM's e falls with n on every family, as expected.** From n = 100 to 1000 it falls about 3× on ring, smooth
  and powerlaw (about √10) and 10× on sbm5, where the blocks become separable.
- **H1 holds at every n on sbm5 and ring**, by the same rule. Its margin shrinks on sbm5, where hard EM catches up as the
  posteriors concentrate (−0.003 [−0.005, −0.001] at n = 1000). From the Fiedler start alone, H1 fails on ring at
  n = 1000 (+0.127) as at 300, but not at n = 100, where every method is poor. On sbm5 at n = 1000 the Fiedler-start
  comparison is now below zero, −0.0025 [−0.0031, −0.0019], where before the fix it spanned zero
  (+0.028 [−0.104, +0.161]). Its competitor, hard EM from Fiedler, moved on one seed (0.102 → 0.194; paired new − old
  +0.031 [−0.101, +0.163]); soft EM from Fiedler did not move.
- **Powerlaw, descriptive (no H1 verdict).** Soft EM is now below the degree rank at every n: −0.048 [−0.058, −0.037],
  −0.014 [−0.027, −0.002] and −0.004 [−0.006, −0.002]. Before the fix degree was ahead at every n, by 0.022, 0.012 and
  0.005. The degree rank's paired new − old e is +0.070 [+0.068, +0.072], +0.027 [+0.021, +0.033] and
  +0.009 [+0.009, +0.009]; soft EM's is +0.000 at every n.
- **The cut-norm excess shrinks only partly, against the expectation.** From n = 300 to 1000 it shrinks on every
  family, but it stays above zero everywhere except powerlaw at n = 100. H2 is not refuted at any n. It is not
  monotone: on sbm5 it peaks at n = 300, and on ring it barely moves (0.036, 0.035, 0.026). Relative to soft EM's e,
  the ring excess *grows* (5%, 8%, 11%).
- **The truth's worst cut stays larger than soft EM's.** From n = 100 to 1000 the truth's drops about 8× and soft EM's
  4–8× (least on ring). At n = 1000 the true positions still have 2–9× soft EM's worst cut. So the
  objective's ranking of truth against soft EM has not flipped by n = 1000 at this density.

**Results in K (rerun 2026-11-01 under the node-order fix).** W learned, n = 300, 10 test graphs per seed; e is the
mean over 3 seeds at K = 1 / 5 / 10 / 20 training graphs. The cut distance of the likelihood arm's W to the truth uses
the EM alignment.

| Family | e, likelihood | e, cut − likelihood | Cut distance of W (likelihood; constant graphon) | True-W soft EM |
|---|---|---|---|---|
| sbm5 | 0.663 / 0.355 / 0.282 / 0.253 | +0.118 [−0.142, +0.377] / +0.340 [+0.049, +0.631] / +0.380 / +0.405 | 0.159 / 0.083 / 0.053 / 0.040; 0.160 | 0.229 |
| ring | 0.529 / 0.452 / 0.448 / 0.446 | +0.250 / +0.196 / +0.146 / +0.100 | 0.081 / 0.046 / 0.041 / 0.040; 0.152 | 0.435 |
| smooth_decay | 0.521 / 0.420 / 0.415 / 0.412 | +0.170 / +0.147 / +0.114 / +0.088 | 0.158 / 0.075 / 0.074 / 0.071; 0.171 | 0.406 |
| powerlaw | 0.331 / 0.317 / 0.314 / 0.314 | +0.364 / +0.135 / +0.098 / +0.068 | 0.218 / 0.128 / 0.107 / 0.115; 0.319 | 0.312 |

Every e difference not shown with an interval has its interval above zero.

- **The likelihood arm improves with K.** On ring, smooth_decay and powerlaw it saturates by K = 5 and is within
  0.011 of soft EM at the true W at K = 20. On sbm5 it does not saturate by K = 5 (0.355, then 0.282 and 0.253) and is
  0.024 above the true-W soft EM at K = 20. Before the fix sbm5 read 0.279 / 0.262 / 0.241 at K = 5 / 10 / 20, with
  the same start picks; the paired new − old of the likelihood arm's e is +0.076 [−0.198, +0.350],
  +0.020 [−0.030, +0.070] and +0.012 [−0.042, +0.066].
- **K = 1 fails on sbm5, as expected.** The learned W is at the constant graphon (0.159 against 0.160; one of three
  seeds lies above it), so the family is inconclusive there, and H2's interval includes zero. On smooth_decay, K = 1
  is borderline: 0.158 against 0.171, with one seed above. Ring and powerlaw already work at K = 1, where the start
  rule picks angular or degree on every seed. On smooth_decay at K = 1 the start pick changed on one seed: pre-fix
  angular, Fiedler, Fiedler; post-fix Fiedler on all three.
- **H2 is not refuted at any K.** The cut-norm loop's excess shrinks with K on ring, smooth_decay and powerlaw
  (ring: +0.250 to +0.100), because with more graphs the M step averages out more of each graph's noise-fitted
  positions. On sbm5 it is +0.34 to +0.41 from K = 5 on, and the cut-norm loop's W stays at the constant graphon
  (0.146 at K = 20).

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

**Results (rerun 2026-11-01 under the node-order fix).** All cuts are worst cuts relative to observed pairs × density,
as the mean over 3 seeds. Each interval is the true positions minus the arm (95%). The e values of the shared arms
reproduce `confirm.py`. The four verdicts are the same as before the fix.

| Family | True positions: fresh / coarse | Hard EM: fresh / coarse | Soft EM, argmax: fresh / coarse | Truth − hard EM, fresh | Truth − soft EM argmax, fresh | Verdict |
|---|---|---|---|---|---|---|
| sbm5 | 0.143 / 0.051 | 0.038 / 0.038 | 0.076 / 0.055 | +0.106 [+0.089, +0.123] | +0.068 [+0.048, +0.087] | objective fails |
| ring | 0.145 / 0.053 | 0.141 / 0.090 | 0.148 / 0.057 | +0.004 [−0.003, +0.010] | −0.004 [−0.008, +0.001] | mixed |
| smooth_decay | 0.145 / 0.051 | 0.155 / 0.087 | 0.145 / 0.066 | −0.010 [−0.023, +0.003] | +0.000 [−0.003, +0.003] | mixed |
| powerlaw | 0.144 / 0.053 | 0.094 / 0.046 | 0.101 / 0.055 | +0.050 [+0.040, +0.061] | +0.043 [+0.033, +0.054] | objective fails |

- **The soft relaxation is not the whole story.** Among point positions only, the truth's worst cut is still above hard
  EM's on sbm5 (under both measures; coarse +0.014 [+0.006, +0.021]) and on powerlaw (fresh), and above soft EM,
  argmax under the fresh measure on both. It is also above the cut-norm E step's argmax on ring under both measures
  (+0.030 fresh, +0.021 coarse), on smooth_decay (fresh, +0.012 [+0.004, +0.021]) and on sbm5 (coarse,
  +0.009 [+0.002, +0.015]; before the fix this interval spanned zero), and above the degree rank on powerlaw (fresh).
  On ring and smooth_decay the truth ties the likelihood arms rather than beating them. On smooth_decay the truth
  minus hard EM now spans zero under the fresh measure, −0.010 [−0.023, +0.003], and the optimizer's,
  −0.007 [−0.020, +0.006]; before the fix both lay below (−0.010 [−0.016, −0.005] and −0.008 [−0.015, −0.001]).
  No family meets "ranks points correctly".
- **The truth sits at a noise floor.** Its fresh worst cut is 0.143 to 0.145 on every family, and its coarse one 0.051
  to 0.053: the same number whatever W is, which is what the sampling noise of A around the true P gives. Fitted
  positions can go below that floor (hard EM reaches 0.038 on sbm5) because they are chosen on the same edges and
  absorb part of the noise. Point assignments overfit the cut, not only soft ones. *Correction (the interval test below):* the larger cause is
  that the cut is taken over cells, and fitted arms put their nodes in far fewer cells (hard EM on sbm5 uses 5), so
  their worst cut ranges over far fewer sets.
- **The cut norm does separate bad orderings from good ones.** The truth is far below the degree, Fiedler and angular
  ranks wherever they are poor (−0.13 to −0.27 fresh), and the Spearman correlation between worst cut and e across the
  point arms is positive on every seed (sbm5 +0.64 to +0.68, ring +0.36 to +0.43, smooth_decay +0.71 to +0.86,
  powerlaw +0.32 to +0.39). It fails only among positions already close to the truth, where the differences fall below the noise floor.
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

**Results (rerun 2026-11-01 under the node-order fix).** d = e(cut-selected) − e(likelihood-selected), mean over 3
seeds with a 95% interval; "agree" counts graphs where both rules keep the same start, out of 30. The ceiling is the
lowest e of any single start on each seed (it uses the truth); per-graph selection can beat it, as soft EM does on
sbm5. The verdicts are the same as before the fix.

| Family | Soft EM: d | Agree | Soft EM e (likelihood) / ceiling | Hard EM: d | Agree | Hard EM e (likelihood) / ceiling |
|---|---|---|---|---|---|---|
| sbm5 | +0.002 [−0.002, +0.006], tie | 16 | 0.229 / 0.283 | +0.029 [−0.078, +0.137], tie | 26 | 0.362 / 0.470 |
| ring | +0.022 [−0.066, +0.110], tie | 23 | 0.435 / 0.435 | +0.332 [+0.208, +0.455], **worse** | 2 | 0.567 / 0.567 |
| smooth_decay | +0.002 [−0.000, +0.004], tie | 27 | 0.406 / 0.406 | +0.108 [+0.069, +0.147], **worse** | 13 | 0.502 / 0.502 |
| powerlaw | +0.000 [−0.000, +0.000], tie | 9 | 0.312 / 0.312 | −0.000 [−0.001, +0.000], tie | 11 | 0.349 / 0.348 |

- **Cut-norm selection never helps.** It ties the likelihood rule for soft EM on all four families, and is worse for
  hard EM on ring (+0.332) and smooth_decay (+0.108). On powerlaw every start reaches the same answer, so neither rule
  can matter (the low agreement there is choice among identical runs).
- **The likelihood rule is already at the ceiling.** For soft EM it matches the best single start on ring,
  smooth_decay and powerlaw, and beats it on sbm5 by choosing per graph. There is little room for any selection rule.
- **Why hard EM goes wrong.** On ring and smooth_decay, hard EM's worst cut is near or above the noise floor from every
  start (0.127 to 0.20 fresh, against the truth's 0.145), so the cut picks among starts largely by noise. It often keeps
  a start whose e is 0.18 to 0.37 worse; the likelihood separates them.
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

**Results (rerun 2026-11-01 under the node-order fix).** Mean over 3 seeds; intervals are the truth minus the arm
(95%). Interval cut relative to observed pairs × density; held-out cut relative to hidden pairs × density.

| Family | Truth: interval / held-out | Truth − hard EM: interval | Truth − soft EM argmax: interval | Truth − hard EM: held-out | Truth − soft EM argmax: held-out | Verdict: interval / held-out |
|---|---|---|---|---|---|---|
| sbm5 | 0.039 / 0.107 | +0.006 [+0.003, +0.009] | −0.001 [−0.003, +0.001] | +0.013 [−0.009, +0.034] | +0.013 [+0.009, +0.017] | **fails** / fails |
| ring | 0.040 / 0.128 | −0.046 [−0.067, −0.024] | −0.003 [−0.010, +0.005] | −0.006 [−0.036, +0.023] | +0.004 [−0.007, +0.014] | mixed / mixed |
| smooth_decay | 0.039 / 0.122 | −0.034 [−0.051, −0.018] | −0.014 [−0.025, −0.002] | −0.008 [−0.024, +0.007] | −0.011 [−0.023, +0.002] | **mixed** / mixed |
| powerlaw | 0.040 / 0.113 | +0.003 [−0.006, +0.013] | −0.015 [−0.025, −0.005] | −0.028 [−0.045, −0.011] | −0.039 [−0.057, −0.020] | mixed / mixed |

- **Two verdicts changed under the fix (bold above).**
  - *sbm5, interval cut: mixed → objective fails.* Truth − hard EM went from +0.0029 [−0.0004, +0.0062] to
    +0.0058 [+0.0031, +0.0086]. The truth's interval cut is unchanged (0.0389). Hard EM's interval cut, new − old,
    is −0.0029 [−0.0086, +0.0027] (per seed −0.0019, −0.0014, −0.0056).
  - *smooth_decay, interval cut: ranks points correctly → mixed.* Truth − cut-norm E step, argmax went from
    −0.0065 [−0.0091, −0.0038] to −0.0062 [−0.0133, +0.0009]. That arm's interval cut, new − old, is
    −0.0003 [−0.0047, +0.0041] (per seed +0.0010, −0.0023, +0.0004).
  - The pre-fix claim (commit 3df1003) that intervals rank points correctly on smooth_decay only no longer holds.
    Post-fix the interval cut ranks points correctly on no family.
  - *Limitation.* Both changed verdicts were boundary cases at 3 seeds: in each, one endpoint is within 0.001 of zero
    (sbm5 before the fix, −0.0004; smooth_decay after, +0.0009). So this decision rule is sensitive at this seed
    count. The rule is left as preregistered.
- **Intervals lower the floor but do not fix the ranking.** The truth's worst cut falls from 0.144 (any subset) to
  0.039 to 0.040 (intervals). The truth is still above hard EM on sbm5, and above the cut-norm E step's argmax on
  sbm5 (+0.011 [+0.007, +0.014]) and ring (+0.015 [+0.005, +0.025]). Elsewhere it ties hard EM (powerlaw), ties soft
  EM, argmax (sbm5, ring), or ties the cut-norm E step's argmax (smooth_decay). Other changed sub-intervals: on ring,
  truth − angular rank went from below zero to −0.0015 [−0.0080, +0.0049].
- **Soft R still beats the truth.** Under the interval cut the truth is above soft EM (+0.009 to +0.027) and the
  cut-norm E step (+0.021 to +0.036) on every family, all intervals above zero.
- **Held-out pairs alone do not fix it.** On sbm5 the truth is above soft EM, argmax even on the pairs no fit has
  seen (truth − hard EM now spans zero: +0.013 [−0.009, +0.034], was above). The truth is also above soft EM (soft R)
  on the hidden pairs on all four families (+0.010 to +0.024), and above the cut-norm E step on ring
  (+0.023 [+0.005, +0.042]). Before the fix both ring intervals spanned zero; neither arm enters the verdict.
  Elsewhere the held-out measure is mixed (about 150 hidden edges per graph, so intervals are wide). It tracks e
  across point arms: Spearman +0.54 to +1.00 per seed, against +0.57 to +0.96 for the interval cut.
- **Selection.** d = e(cut pick) − e(likelihood pick), 95% interval; agreement over 30 graphs.

  | Family | soft EM: interval | hard EM: interval | soft EM: held-out | hard EM: held-out |
  |---|---|---|---|---|
  | sbm5 | tie | tie | tie | tie |
  | ring | tie | worse +0.286 [+0.163, +0.408], agree 2 | tie | worse +0.132 [+0.021, +0.244] |
  | smooth_decay | tie | tie | tie | **worse** +0.021 [+0.015, +0.027], agree 27 |
  | powerlaw | tie | tie | **better** −4.6×10⁻⁹ [−7.2×10⁻⁹, −2.0×10⁻⁹], agree 10 | tie |

  Two selection results changed (bold). Smooth_decay, hard EM, held-out: tie +0.015 [−0.018, +0.047] → worse.
  Powerlaw, soft EM, held-out: tie +8.7×10⁻¹⁰ [−2.1×10⁻⁹, +3.9×10⁻⁹] → better (per seed −5.8×10⁻⁹, −4.0×10⁻⁹,
  −4.0×10⁻⁹).
- **Consequences (as fixed).**
  - The interval cut fails or is mixed on every family. So the report concludes that at n = 300 the per-graph cut
    norm cannot place nodes, whether as a loss, an interval-restricted loss or a selection rule.
  - The held-out measure is better at selection for soft EM on powerlaw. So the report recommends it as a
    selection rule for soft EM on powerlaw.
  - Both consequences apply as preregistered. The recommendation is triggered but has no practical effect: the
    held-out pick's advantage is d = −4.6×10⁻⁹ in e, against e ≈ 0.31 for soft EM on powerlaw. There every start
    converges to the same solution (the three starts' e agree to within 1.0×10⁻⁸ on every seed), so the picks differ
    only at numerical precision. The cut norm's failure as a placement objective stands.
  - The pre-fix consequence (an interval-cut E step and an H2 rerun on smooth_decay) was dropped by the amendment
    below, before this rerun. Post-fix its condition is not met either.
- **What the descriptive measure shows: the cut is over cells, not nodes.** On the hidden pairs, which no fit has
  seen, the any-subset worst cut is 0.42 to 0.43 for the truth and 0.11 to 0.38 for hard EM (0.11 on sbm5). Absorbing
  noise cannot explain that. (On smooth_decay, truth − angular rank on this measure went from below zero to
  −0.016 [−0.039, +0.007].) A post-hoc check on one graph per family (seed 0, graph 0; descriptive; pre-fix, not
  rerun) counts the cells each arm occupies:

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
  told apart from that effect. This test replaces it. (Note, 2026-11-01: under the node-order fix the interval cut no
  longer passes on smooth_decay; see the interval results. The amendment stands as written.)
- **Also reported:** e of each arm, and the Spearman correlation between each measure and e across all arms on each
  seed (descriptive).
- **Smoke test.** sbm5, seed 100, 1 graph; checks only that the script runs. The smoke JSON is deleted.

**Results (rerun 2026-11-01 under the node-order fix).** Mean over 3 seeds; intervals are the truth minus the arm
(95%). The second ascent (node check, 16 starts) is 0.000 to 0.007 below the first on every arm and family (up to
0.002 on sbm5, 0.007 on ring). On sbm5 that gap is larger than the truth's differences from hard EM and soft EM, so
those two comparisons are within the ascent's precision. The e values reproduce `confirm.py`. The four verdicts are
the same as before the fix.

| Family | Truth: node / held-out | Truth − hard EM: node | Truth − soft EM: node | Truth − hard EM: held-out | Truth − soft EM: held-out | Held-out: arms below zero | Verdict: node / held-out |
|---|---|---|---|---|---|---|---|
| sbm5 | 0.195 / 0.563 | −0.000 [−0.000, +0.000] | +0.000 [−0.001, +0.001] | −0.002 [−0.002, −0.001] | −0.003 [−0.004, −0.001] | 7 of 8 | mixed / mixed |
| ring | 0.196 / 0.575 | −0.021 [−0.035, −0.007] | +0.001 [+0.001, +0.001] | −0.018 [−0.027, −0.009] | −0.004 [−0.013, +0.004] | 4 of 8 | fails / mixed |
| smooth_decay | 0.197 / 0.568 | −0.008 [−0.015, −0.001] | +0.007 [+0.003, +0.010] | −0.016 [−0.019, −0.012] | −0.005 [−0.006, −0.004] | 6 of 8 | fails / mixed |
| powerlaw | 0.193 / 0.558 | +0.070 [+0.062, +0.079] | +0.057 [+0.050, +0.063] | −0.014 [−0.029, −0.000] | −0.021 [−0.025, −0.017] | 7 of 8 | fails / mixed |

- **On the pairs the fit used, fitted positions absorb noise.** With every arm facing the same noise, the truth is
  still above soft EM on ring and smooth_decay, and above the cut-norm E step (soft and argmax) on all four families
  (+0.002 on sbm5 to +0.06 on powerlaw). On powerlaw it is above every fitted arm by +0.06 to +0.07: the fits match
  each node's realised degree, and a node's degree noise is the direction the worst cut finds. So the node-level cut
  fails on ring, smooth_decay and powerlaw, and is mixed on sbm5.
- **On the hidden pairs, the truth is lowest, as expected, but only barely.** The truth's held-out cut is below every
  arm's on every family: all 32 mean differences are negative, and 24 of the 32 intervals lie below zero (25 before
  the fix). None lies above. That confirms the expectation fixed in the protocol. But the noise floor is about 0.56
  and the differences for the fitted arms are 0.0015 to 0.023 (about 150 hidden edges per graph), so it is far too
  noisy to be decisive. The held-out cut tracks e well across arms: Spearman +0.42 to +0.98 per seed, against +0.08
  to +0.70 for the node cut (+0.08 to +0.17 on powerlaw).
- **Changed sub-intervals** (none enters a verdict that changed). sbm5: truth − hard EM, held-out, spans → below;
  truth − soft EM, argmax, held-out, below → spans; truth − hard EM, node check, below → spans. ring: truth −
  cut-norm E step, held-out, below → spans; truth − cut-norm E step, argmax, node check, above → spans.
- **Selection.** d = e(cut pick) − e(likelihood pick), 95% interval; agreement over 30 graphs. Bold: changed by the
  fix.

  | Family | soft EM: node | hard EM: node | soft EM: held-out | hard EM: held-out |
  |---|---|---|---|---|
  | sbm5 | worse +0.116 [+0.069, +0.163] | worse +0.264 [+0.083, +0.445] | **worse** +0.118 [+0.024, +0.211] (was tie) | **tie** +0.082 [−0.078, +0.243] (was worse) |
  | ring | worse +0.148 [+0.067, +0.229] | worse +0.348 [+0.222, +0.475], agree 0 | **tie** +0.119 [−0.005, +0.244] (was worse) | worse +0.181 [+0.142, +0.219] |
  | smooth_decay | tie | **tie** +0.019 [−0.028, +0.066] (was worse) | **worse** +0.104 [+0.044, +0.163] (was tie) | **tie** +0.132 [−0.001, +0.264] (was worse) |
  | powerlaw | **better** −3.7×10⁻⁹ [−6.7×10⁻⁹, −6.7×10⁻¹⁰], agree 9 (was tie) | tie | tie | tie |

  The held-out node pick is better nowhere. The observed-pair node pick is better for soft EM on powerlaw, by
  −3.7×10⁻⁹ in e (per seed −4.9×10⁻⁹, −3.6×10⁻⁹, −2.5×10⁻⁹); the protocol fixed no consequence for that measure.
  As in the interval run, soft EM's three starts on powerlaw reach the same e to within 1.0×10⁻⁸, so the picks differ
  only at numerical precision.
- **Consequence (as fixed), unchanged.** The node cut on observed pairs ranks no family correctly, so no E step is
  built, and the held-out node cut is not better at selection anywhere. At n = 300 the cut norm, even at the node
  level, cannot place nodes.
- **The three cut norm tests together.**
  1. Over cells, the cut is confounded by how many cells an arm occupies.
  2. Over nodes, on the pairs the fit used, fitted positions absorb noise and score below the truth.
  3. Over nodes, on independent pairs, the truth scores lowest, as the cut norm's theory says it should. But with 10%
     of pairs the signal is about 1% of the noise floor.

  So the cut norm is the right criterion in expectation only on data the fit has not seen. A cross-fitted version
  (fit on half the pairs, measure on the other half, and swap) would raise its signal. That is left as future work.

### Amendment: node order leaked the truth (2026-11-01, before the confirmatory reruns)

- **Status of the numbers.** The post-fix runs are the confirmatory result. Pre-fix numbers are shown only for
  comparison and support no claim.
  - The decision rules (paired intervals, seeds, comparisons) are unchanged, and no analysis is added or dropped after
    seeing the new numbers.
  - If a verdict flips, report both, with the paired old-vs-new difference for the arm the leak touched.
  - Scope is as preregistered: H1 is decided on sbm5 and ring only. Power law appears in the H1 table descriptively
    (in parentheses) and carries no H1 verdict, before or after the fix. H2 is decided on all four families.

- **What leaked.** Both synthetic samplers put node i at t_i = (i + 0.5) / n: the graphdiff splits, and
  `confirm.py`'s `sample_graph`, which every `confirm_*.py` script on the synthetic families uses. Methods saw those
  labels. graphdiff's `degree_rank` (`graphdiff/positions.py:14-16`) breaks degree ties by label
  (`np.lexsort((np.arange(n), -degree))`). Degrees take few distinct values at average degree 10, so tied nodes came
  out in true order.
  - On one graph per family (n = 300, seed 0), degree rank's |ρ| with the truth was 0.250 / 0.230 / 0.125 / 0.802
    (sbm5 / ring / smooth_decay / powerlaw), against 0.148 / 0.151 / 0.035 / 0.760 with the labels shuffled.
  - `fiedler_rank` also breaks ties by label, but its eigenvector values are distinct. Its |ρ| is unchanged under
    shuffling to three decimals. The angular rank has no tie-break.
- **Arms affected.**
  - The degree-rank arm everywhere: `em_positions.py`, `em_explore.py`, and `confirm.py`, where it is one of H1's
    competitors.
  - Every arm whose start can be the degree rank, when that start was kept:
    - soft and hard EM in `confirm.py`. At n = 300, degree was kept on 4 / 2 / 0 / 0 of 30 graphs (soft) and
      10 / 1 / 0 / 0 (hard) on powerlaw / sbm5 / ring / smooth_decay. At n = 1000 it was kept on 16 of 30 graphs
      (soft, sbm5) and 13 of 30 (hard, powerlaw).
    - the Gibbs chains (`confirm_gibbs.py`), where degree was kept on 9 to 11 of 30 graphs per family.
    - learned-W EM (`confirm_learned.py`), which kept the degree start on every powerlaw seed at every K_TRAIN.
    - the arms of `confirm_cutcheck.py`, `confirm_pointcut.py`, `confirm_intervalcut.py` and `confirm_nodecut.py`
      that are warm-started from these.
  - `em_explore.py`'s "from degree" arms, and its learned-W start pick.
  - `em_positions.py`'s EM arms start from Fiedler and are not affected.
  - Facebook (`confirm_facebook.py`) has no truth to leak and is not affected. Its degree ties are broken by sorted
    SNAP ID, which is arbitrary but carries no position information that the AUC scores. A random tie-break would
    match the synthetic families; it is left as a known limitation and the Facebook protocol is not changed.
- **The fix, at the sampler boundary (graphdiff unchanged).**
  - `em_positions.py`'s `relabel` renames node v to π(v), with π a random permutation. It stores the truth by new
    label in `g.graph["t"]` and π in `g.graph["perm"]`.
  - Every graph gets its own π. For the split graphs, one generator, `default_rng(0)`, draws a fresh π for each graph
    in turn (train graphs, then test graphs, in split order). For `confirm.py`'s draws, each graph's π comes from a
    fresh child of that draw's seed sequence, so the sampler's random stream, and every graph, is the same as before
    the fix.
  - `prepare` passes the truth as `t["tru"]`, and every score reads it from there, with P computed per graph.
  - The hold-out mask is drawn on the draw's labels and carried through π, so it hides the same pairs as before.
  - Old and new runs therefore see the same graphs and masks and are paired. The only differences are the node order
    a method sees and label-dependent numerics: degree ties, eigsh's fixed start vector, and hard EM's random visiting
    order.
- **Checks (`test_relabel.py`, all four families).**
  - Draws and masks equal the old ones once π is undone.
  - The true positions score e = 0 and pair error 0.
  - Positions read off the labels, (i + 0.5) / n, score inside the 1–99% range of random permutations. Before the fix
    the same readout scores e = 0, so the test can fail.
  - Rerunning the |ρ| check on the fixed sampler gives 0.152 / 0.160 / 0.032 / 0.757 with label tie-breaks against
    0.149 / 0.152 / 0.036 / 0.761 shuffled.
- **Consequence fixed now.**
  - Every confirmatory run on the synthetic families above is redone under the fix, with the same protocols, seeds
    and file names: `confirm.py` (n = 100, 300, 1000), `confirm_gibbs.py` (including the long ring chains),
    `confirm_learned.py` (every K_TRAIN), `confirm_cutcheck.py`, `confirm_pointcut.py`, `confirm_intervalcut.py`,
    `confirm_nodecut.py`.
  - Also rerun: `em_explore.py`'s learned-W run on powerlaw (`LEARN=1`, 3 seeds), for its start pick. Before the
    fix the round-0 likelihood picked degree and the final likelihood picked angular. If the round-0 pick is the
    same after the fix, that is noted. If it changes, the round-0 rule stays as preregistered (above, "Start") for the
    confirmatory runs and the disagreement is reported as a limitation. The other `em_explore.py` runs are
    exploratory, stay pre-fix, and support no claim.
  - The pre-fix results were frozen in `results/prefix_4d8069c/` (every file under `results/` at commit 4d8069c,
    plus `e_prelim_prefix.*`); archived for the submission, in git history, last at commit 9c8ca54. The reruns write
    to the original file names.
  - The results sections above are replaced by the new numbers. Old against new is reported side by side, from
    `results/prefix_4d8069c/`, for every H1 interval and every H2 interval, on every family each is decided on.
  - A verdict that changes is reported as changed, not re-explained.
  - Already rerun under the fix: `em_positions.py` on all four families (`results/em_positions_*.json`), and e for its
    true-W arms before and after (`e_prelim.py`, archived), which the proposal now quotes.
    Only degree rank moves beyond seed noise (powerlaw e 0.292 → 0.320). The pair-error table below is kept as the
    dated pre-fix record.

### Old against new (amendment 2026-11-01)

`compare_prefix.py` read `results/prefix_4d8069c/` (pre-fix) and `results/` (post-fix) and wrote
`results/compare_prefix.json` and `results/_compare_prefix.log` (all archived, in git history, last at commit
9c8ca54). Same graphs, masks and seeds, so old and new are paired. Mean [95% interval] over 3 seeds. H1 is decided on
sbm5 and ring; smooth_decay and powerlaw are descriptive (in parentheses). H2 is decided on all four.

| Family | n | H1 old | H1 new | H2 old | H2 new |
|---|---|---|---|---|---|
| sbm5 | 100 | −0.174 [−0.200, −0.148] | −0.164 [−0.173, −0.154] | +0.102 [+0.047, +0.156] | +0.102 [+0.026, +0.178] |
| sbm5 | 300 | −0.146 [−0.206, −0.086] | −0.133 [−0.171, −0.095] | +0.163 [+0.160, +0.165] | +0.159 [+0.150, +0.169] |
| sbm5 | 1000 | −0.0026 [−0.0027, −0.0025] | −0.0031 [−0.0050, −0.0011] | +0.027 [+0.023, +0.031] | +0.027 [+0.023, +0.032] |
| ring | 100 | −0.170 [−0.214, −0.126] | −0.167 [−0.187, −0.148] | +0.037 [+0.017, +0.057] | +0.036 [+0.019, +0.053] |
| ring | 300 | −0.115 [−0.124, −0.106] | −0.115 [−0.122, −0.108] | +0.035 [+0.029, +0.041] | +0.035 [+0.028, +0.042] |
| ring | 1000 | −0.085 [−0.090, −0.080] | −0.084 [−0.086, −0.081] | +0.027 [+0.021, +0.033] | +0.026 [+0.022, +0.030] |
| smooth_decay | 100 | (−0.175 [−0.231, −0.120]) | (−0.184 [−0.256, −0.112]) | +0.031 [+0.029, +0.034] | +0.032 [+0.025, +0.039] |
| smooth_decay | 300 | (−0.096 [−0.101, −0.092]) | (−0.096 [−0.104, −0.088]) | +0.017 [+0.013, +0.021] | +0.017 [+0.013, +0.021] |
| smooth_decay | 1000 | (−0.033 [−0.034, −0.031]) | (−0.033 [−0.033, −0.032]) | +0.009 [+0.008, +0.010] | +0.009 [+0.009, +0.010] |
| powerlaw | 100 | (+0.022 [+0.011, +0.034]) | (−0.048 [−0.058, −0.037]) | +0.007 [−0.004, +0.018] | +0.007 [−0.004, +0.019] |
| powerlaw | 300 | (+0.012 [+0.006, +0.019]) | (−0.014 [−0.027, −0.002]) | +0.007 [+0.001, +0.013] | +0.007 [+0.002, +0.013] |
| powerlaw | 1000 | (+0.005 [+0.003, +0.007]) | (−0.004 [−0.006, −0.002]) | +0.004 [+0.004, +0.004] | +0.004 [+0.004, +0.004] |

H2 with learned W (`confirm_learned.py`), old → new:

| Family | K = 1 | K = 5 | K = 10 | K = 20 |
|---|---|---|---|---|
| sbm5 | +0.119 [−0.142, +0.380] → +0.118 [−0.142, +0.377] | +0.427 [+0.339, +0.514] → +0.340 [+0.049, +0.631] | +0.415 [+0.368, +0.463] → +0.380 [+0.306, +0.454] | +0.418 [+0.401, +0.434] → +0.405 [+0.354, +0.456] |
| ring | +0.249 [+0.178, +0.320] → +0.250 [+0.180, +0.319] | +0.197 [+0.186, +0.208] → +0.196 [+0.171, +0.222] | +0.145 [+0.127, +0.163] → +0.146 [+0.128, +0.163] | +0.097 [+0.084, +0.110] → +0.100 [+0.092, +0.109] |
| smooth_decay | +0.166 [+0.124, +0.209] → +0.170 [+0.119, +0.220] | +0.149 [+0.132, +0.167] → +0.147 [+0.137, +0.157] | +0.114 [+0.110, +0.118] → +0.114 [+0.111, +0.118] | +0.089 [+0.080, +0.097] → +0.088 [+0.081, +0.095] |
| powerlaw | +0.364 [+0.360, +0.368] → +0.364 [+0.355, +0.374] | +0.134 [+0.125, +0.144] → +0.135 [+0.117, +0.153] | +0.097 [+0.094, +0.100] → +0.098 [+0.095, +0.100] | +0.069 [+0.068, +0.071] → +0.068 [+0.061, +0.076] |

- **Decided verdicts.** H1 holds on sbm5 and ring at every n, before and after. H2 is not refuted on any family, n
  or K, before or after. No H1 or H2 interval changes side of zero on a family it is decided on.
- **Descriptive powerlaw H1.** At every n it went from above zero to below zero (soft EM was behind degree rank; now it
  is ahead). These are 6 of the 34 lines `compare_prefix.py` flags (H1 and the identical Fiedler-start comparison, at
  n = 100, 300 and 1000).
- **Verdicts of the cut-norm scripts.** Two changed, both in `confirm_intervalcut.py` (sbm5 interval: mixed →
  objective fails; smooth_decay interval: ranks points correctly → mixed); see the interval results above. The
  point-cut and node-cut verdicts are unchanged.
- **The other 26 flags.** Sub-tests whose interval changed side of zero, none of them a decided H1/H2 verdict:
  1 Fiedler-start comparison (sbm5, n = 1000), 1 descriptive Gibbs comparison (powerlaw, selected Gibbs − soft EM),
  15 truth − arm cut sub-intervals (3 point cut, 7 interval cut, 5 node cut, 2 of those 5 on the descriptive node
  check), and 9 selection tests (2 interval cut, 7 node cut). Each is reported in its section above; all 34 are
  listed in `results/_compare_prefix.log` (archived), with the paired new − old of every touched arm's measures.
- **Start picks.** Learned-W EM picked the same start on every seed, family and K_TRAIN except one: smooth_decay at
  K_TRAIN = 1, where the first seed's pick moved from angular to Fiedler (old angular, Fiedler, Fiedler; new Fiedler
  ×3). The per-graph counts of which start was kept changed in 8 of the 12 `confirm.py` runs (ring and smooth_decay at
  n = 300 and 1000 are unchanged) and in all five `confirm_gibbs.py` runs, by up to 7 of 30 graphs per start (hard EM
  on sbm5 at n = 1000; Gibbs on sbm5). The counts are in the log. `em_explore.py`'s learned-W run on powerlaw picks the same starts
  as before: degree at round 0, angular at the final likelihood.

## Exploratory runs after the confirmatory protocol (2026-11-04 to 2026-11-13; not fixed before the run)

These runs came after the confirmatory protocol. They were designed and run in the same session, and no protocol was
committed before them. Read them as exploratory: the rules each one states (what H1 means, which arm is the competitor)
were written into the script before its main run, but nothing here was pre-registered the way the sections above were.
No confirmatory result, synthetic result or writeup text was changed by any of them.

### DD protein graphs: dropped as an H1 test (2026-11-04, exploratory)

`dd_data.py`, `confirm_dd.py`, `test_dd_shuffle.py`, `figure_dd.py`; commit e52db01.

- **Data.** TU "DD" (1,178 protein graphs, amino acids as nodes, edges between residues within 6 Å). Node IDs follow
  the chain, so the truth would be tᵢ = (i + 0.5)/n by ID rank: a band graphon (46% of edges within the band in ID
  order against 4.5% after shuffling). Every graph is relabelled by its own permutation before any method sees it. The
  band is a fixed number of residues wide, so in [0, 1] it narrows like 1/n; there is one W per size bucket
  (100–149, 150–224, 225–337 and 338–506 nodes, 922 graphs), with M = 64/96/144/192 (×0.5 and ×2 as sensitivity runs).
- **Why it was dropped.** The truth is not a fixed point of the method under its own W. Soft EM started at the true
  positions, under the oracle W (one M step at the truth), ends at |ρ| 0.46–0.60 with the truth (learned W: 0.59–0.60). The
  protocol's start pick reaches a higher objective (1) than the run started at the truth on 98–100% of test graphs,
  in every bucket and at every M. Every EM arm also scores e above uniform r: oracle-W soft EM e 1.01–1.15 against
  0.83–0.95. So H1 on DD would compare methods against a truth that the likelihood itself does not prefer. The H1
  intervals are in `results/confirm_dd*.json` (`tests` in each bucket): they hold on e and AUC and fail on |ρ| in every bucket. They are not
  evidence for or against H1.
- **What it changed.** Football (below) runs this check first, as step 3, before any H1 comparison.

### College football: H1 on real data (2026-11-04, exploratory)

`football_data.py`, `football_valid.py`, `confirm_football.py`, `test_football_shuffle.py`, `figure_football.py`;
commits 2d9123f and 32b41a1.

- **Data.** CollegeFootballData API, FBS regular seasons 2014–2019 (2020 excluded), one graph per season. Nodes are
  that season's FBS teams; an edge means the two teams met. The truth is conference intervals: conferences in a fixed
  order, each an interval sized by its share of teams. The order within a conference is arbitrary and no score uses it.
  Degree is nearly flat (CV about 0.05), so unlike Facebook the degree carries almost none of the structure. The API
  key is read from the environment and never written to disk. Raw JSON is cached under the gitignored
  `data/football/raw/`.
- **Step 3 first (`football_valid.py`).** Under the oracle W, the conference assignment is a stable point of soft EM on
  9/9 test season × M (3 seasons × M 32/64/128). Only the independents move. The protocol's start pick (degree,
  Fiedler, angular, kept by objective (1)) reaches conference ARI 0.82–1.00 (exactly 1 on 3/9).
- **Protocol (`confirm_football.py`).**
  - Splits: 5 seeded 3/3 season splits, and leave-one-season-out (LOSO, 6 folds); every season is relabelled.
  - M: 64 (two teams per cell), plus 32 and 128.
  - W: learned on the train seasons (no truth), or the oracle (one M step at the block-uniform truth).
  - Scores: e against the oracle P, conference ARI (1-D k-means on the posterior mean), hidden-pair AUC.
  - H1 as the proposal states it: soft EM minus the best non-likelihood competitor (degree, Fiedler, angular rank).
    Soft minus hard EM is reported separately as an ablation.
  - Tests: paired t intervals and two-sided sign tests.
- **Result: H1 holds on e, ARI and AUC under both W at every M**, with every interval clear of zero. In LOSO all six
  folds go soft EM's way at every M (sign p = 0.031, the smallest possible with 6). In the seeded splits it is 5/5
  (p = 0.062), but those seeds share test seasons and are not independent. At M = 64, LOSO, versus the best
  competitor: e −0.54 (learned W) and −0.62 (oracle); ARI +0.51 and +0.58; AUC +0.15 and +0.18. Soft EM's ARI is 0.90
  (learned W) and 0.97 (oracle).
- **Soft against hard (same likelihood, not H1).** Mostly no difference. Soft is better on learned-W ARI at M = 64:
  +0.14 [+0.06, +0.21] in the seeded splits and +0.21 [+0.03, +0.39] in LOSO.
- **Caution.** The learned W overfits at M = 128. In the seeded splits uniform r beats every learned-W arm on e (0.64
  against 0.87 for soft EM), although H1 still holds there because the competitors are worse still.

### Certified cut-norm bracket (2026-11-04, exploratory)

`cut_sdp.py`, `test_cut_sdp.py`, `cut_bracket.py`; commit 4cc38c9. This is certification only: it is used in no
objective and changes no earlier result.

- **Method.** Alon–Naor: the M × M difference D is augmented to zero row and column sums, so that its ∞→1 norm is 4×
  its cut norm. The SDP relaxation is solved by Burer–Monteiro block-coordinate ascent. The upper bound is the weak
  dual certificate, sum(y) + N λ_max(C − Diag(y)), which is valid for any y. The solver only makes it tight; LAPACK
  error is padded. The lower bounds are hyperplane rounding plus the `worst_cut` cleanup, and the earlier 16-start
  search. Checked by brute force at M ≤ 12 (`test_cut_sdp.py`).
- **Result.** True W, M = 256, the 16 test graphs of each family:
  - The upper/lower ratio is 1.04–1.23 and the SDP takes 0.03 s per matrix (median).
  - Certified on every graph: soft EM's R has a smaller graph-vs-W cut norm than the true positions, in all four
    families. The EM one-hot argmax does too, except on ring, where it holds on 15/16 graphs and the last misses by
    1e-4.
  - The truth is certified below a random relabelling only on smooth_decay and powerlaw, not on sbm5 or ring.
- **What it settles.** The earlier negative cut-norm results (the cut-norm E step, the point, interval and node cuts)
  were not artefacts of a loose lower bound. At n = 300 and degree 10, fitted positions really do sit below the truth
  in cut norm.

### Cut norm against average degree (2026-11-13, exploratory)

`cut_degree.py`; commit 2678243. The question: is the cut norm uninformative at our sizes because of n or because of
the degree?

- **Grid.** The certified bracket above on sbm5 and ring:
  - n 300 at degree 10/20/40/80;
  - n 1200 at degree 10/40/160/320;
  - n 600 at degree 10.
  Each cell has 16 fresh Bernoulli graphs. W is scaled to the target density, so the block contrast is the same at
  every degree.
- **Result.**
  - The truth's noise floor does not scale like 1/√degree alone: floor × √d falls from 0.57 to 0.21–0.23 across the
    grid. It tracks edges per cell, √(M v)/(n p).
  - Truth < permuted is certified on every graph from degree 20 at n 300, or from n 600 at degree 10. At n 300,
    degree 10 (our splits) it holds on only 3–4 of 16.
  - On ring at degree ≥ 40 the truth is certifiably below soft EM: soft EM's lower bound is above the truth's upper
    bound. The Fiedler start's fold persists, and the likelihood does not undo it.
  - On sbm5 soft EM stays below the truth at every cell.
- **Reading.** At denser graphs the cut norm does separate the truth from a relabelling, so it is a weak criterion at
  our size and degree rather than a broken one. Even where it separates, it still prefers soft EM's fit to the truth
  on sbm5.

### Gromov–Wasserstein ordering baseline (2026-11-13, exploratory)

`gw_order.py`, `test_gw_order.py`, `confirm_gw.py`; commit d6d03c9. GW is added to `STARTS` at run time; confirm.py,
em_explore.py and their results are untouched.

- **Method.** Entropic GW (POT) of the graph to W on a 64 × 64 grid, started from the start ordering's interval
  coupling. With fixed marginals this is a local quadratic assignment, so the start matters. ε is relative to the
  gradient's spread, and the stopping tolerance is relative to ‖G0‖. The position is the barycentric projection (ring:
  also a circular projection), and the result is sorted to even ranks. Several starts are compared by the ε-free GW
  objective at each ordering's interval coupling. There is also an alternating version (W by `m_step`, GW realigns,
  repeat) and a GW barycenter version.
- **ε.** eps_rel 0.3, picked by `MODE=tune` on separate seeds (lowest e_W averaged over the families). No plan needed a
  retry at 0.3.
- **Protocol.** confirm.py's graphs: n 300, 5 seeds × 10 graphs. Scores:
  - rank correlation;
  - e_W, the proposal's e for W re-estimated from the ordering alone;
  - L2_W;
  - sbm5 only: block ARI. Its blocks are equal and interchangeable, so Spearman penalises a correct grouping in
    another order.

  Paired t intervals over seeds.
- **Result (e_W; sbm5 also ARI).**

  | Family | Fiedler | GW, true W, from Fiedler | GW, true W, best start | Soft EM, true W | GW alternating | Learned soft EM |
  |---|---|---|---|---|---|---|
  | sbm5 (e_W / ARI) | 0.752 / 0.38 | 0.535 / 0.92 | 0.535 / 0.93 | 0.498 / 0.92 | 0.711 / 0.46 | 0.627 / 0.69 |
  | ring | 0.741 | 0.685 (circular 0.649) | 0.635 | 0.585 | 0.775 | 0.703 |
  | smooth_decay | 0.623 | 0.641 | — | 0.605 | 0.727 | 0.587 |
  | powerlaw | 0.833 | 0.529 | — | 0.495 | 0.642 | 0.562 |

  - At the true W, GW improves on its Fiedler start, except on smooth_decay. It loses to soft EM on e_W in all four
    families: GW best start − soft EM is +0.034 to +0.050, with every interval above zero.
  - With W learned, alternating GW loses to learned soft EM in all four families (+0.07 to +0.14, every interval above
    zero). On smooth_decay and ring it ends worse than its Fiedler start: a blurred Ŵ makes GW smooth the ordering.
  - The barycenter version (3 seeds, mixed n 150/300/600) adds nothing over Fiedler: sbm5 e_W 0.695 against 0.699,
    and on smooth_decay it is worse.
  - Time: 1–13 s per graph at n 300 (often the 500-iteration cap) against 0.02 s for one soft EM start; at n 3000 GW
    converges in 20–30 iterations (about 1 s).

## Downstream test: EM positions in the graphon-prior generator (protocol fixed 2026-11-13, committed before the run)

`downstream_paras.py` (driver), `downstream_report.py` (analysis, written before the run). Proposal step: "use the
inferred positions in place of the Fiedler ordering in the generator and compare output quality". PARAS
(`~/repos/paras`) is used as a library and is not changed. The driver replaces one function in memory
(`paras.sampler.train_denoiser`, so that it places the training graphs first) and then runs PARAS's own
`scripts/run_experiment.py` unchanged. **This runs on GPU** (PARAS's denoiser training), unlike the rest of this
project.

- **What changes between arms.** PARAS fits W by moment matching, which never sees node positions. It then sorts W by
  its Fiedler vector and scales it to the training density. Generated graphs use evenly spaced positions. Node
  positions enter in one place: the denoiser's training graphs, so that its prior features read W at each node. With
  the same seed, the arms below share W (the report checks this), and only the training positions differ.
  - **fiedler** (control): PARAS's default, positions evenly spaced by Fiedler rank.
  - **em_map** (primary): soft EM under the fitted W:
    - R = 64 cells, 40 damped mean-field passes;
    - started from Fiedler, degree and angular rank, keeping the start with the highest log-likelihood under W;
    - each node at its MAP cell, u = a / (R − 1).

    No truth is used.
  - **em_rank** (secondary): EM's order (MAP cell, ties by posterior mean), placed evenly like the fiedler arm. It
    asks whether the order alone matters.
  - **degree** (reference only): PARAS's ORDER=degree ablation. W is sorted by degree, so it does not share W.
- **Data.** graphon-em's four families at n = 300 (sbm5, ring, smooth_decay, powerlaw; graphdiff's split pickles, 64
  train / 16 test graphs), and DD (PARAS's DD split). Facebook and MalNet are out: the dense E step is O(n²) memory
  per graph, and those graphs are too large for it.
- **Settings.** PARAS defaults for these rows: graphon arm, 2 layers, 6000 steps, T 30, R 64, κ 4, per-graph density
  draw, MomentNet. Seeds 0–4. 4 arms × 5 datasets × 5 seeds = 100 runs.
- **Score.** PARAS's four test-set MMDs: degree, clustering, orbit, spectral. Per dataset and seed,
  D = mean over the four of log(max(MMD_em, 10⁻³) / max(MMD_fiedler, 10⁻³)). Negative D favours EM.
- **Tests.** Paired t 95% intervals over the 5 seeds per dataset, and pooled over all 25 dataset × seed pairs, plus
  sign counts. Each seed refits W and retrains the denoiser, but all seeds share one split, so the pooled interval
  treats the 25 runs as independent, which is optimistic.
- **Pass rule (em_map against fiedler).**
  - **"EM positions help"** if the pooled interval is below 0 and no dataset's interval is above 0.
  - **"EM positions hurt"** if the pooled interval is above 0.
  - Otherwise **no detectable difference**.

  em_rank, per-statistic ratios, the degree arm and the placement log-likelihoods are reported but carry no verdict.
- **Prior looks at the data** (disclosed because they inform the expectation):
  - 2026-10-12, informal `ORDER=em` runs in the paper repository (graphdiff), with a different code version and an
    annealed E step at MAP cells, seeds 0–2. Against older Fiedler runs, EM looked worse on DD and MalNet on clustering
    and spectral, and level on Facebook. On the synthetic families: better on ring and smooth_decay degree MMD, worse
    on sbm5 (huge seed variance: degree MMD 0.06–1.10), mixed on powerlaw.
  - 2026-11-13, mechanics smoke runs of this driver (3 training steps, ring and DD; deleted, MMDs meaningless at 3
    steps). Only the placement diagnostic was read. On ring, under the fitted W, Fiedler-rank positions fit the
    training graphs worse than a constant graphon (−0.180 against −0.146 nats per pair), and EM's MAP cells fit better
    (−0.133, 64/64 graphs). EM's order spread evenly does not (−0.181). DD shows the same pattern: Fiedler −0.186,
    constant −0.119, EM MAP −0.076 (824 graphs, placed in 40 s).
- **Expectation.** EM placements fit the training graphs better under W, but only the denoiser sees them. The generated
  graphs come from W at even positions either way. So "no detectable difference" is the most likely outcome, and the
  2026-10-12 runs lean the same way.

- **Amendment (2026-11-13, committed before the re-run).** The first run did not use the paper's configuration. The
  driver called PARAS without its `mode` argument, and the script's own default is `off` (no rescale). PARAS's README
  gives `global` (the global rescale at every reverse step) for every paper row. The protocol promised "PARAS defaults
  for these rows", so the first run missed it. The symptom was generated degree below the test degree (ring 7.8 against
  10.2), with MMDs 2–7× above the old graphdiff rows on the same splits.
  - **Re-run.** All 100 runs again with `global` (the driver's `MODE`, now default `global`, tag `_global`). Arms, data,
    seeds, score, intervals and pass rule are unchanged, and the verdict is read from this re-run.
  - **The first run is kept as a recorded no-rescale result** (`MODE=off python3 src/downstream_report.py`; output in
    `results/downstream/report_off.txt`). Under no rescale, em_map against fiedler: pooled D −0.31 [−0.68, +0.06], 15/25,
    no detectable difference. em_rank: −0.86 [−1.33, −0.39], 21/25. The degree reference arm had the lowest MMDs on most
    datasets and statistics.
  - **Looked at before this amendment** (so it is not blind): the no-rescale results above. A post-hoc check found that
    reversing the Fiedler positions does not fix their poor fit to W (better on about half the graphs; on powerlaw the
    orientation was already right).

- **Result (re-run with `global`, 2026-11-13; `results/downstream/report_global.txt`).** 100/100 runs completed. Every
  pair of arms shares the same W (max |ΔW| = 0), and the placement log-likelihoods match the first run exactly. The
  Fiedler arm's MMDs are now in the range of the old graphdiff rows (ring degree MMD 0.375 against 0.27–0.59).
  - **Primary, em_map against fiedler: no detectable difference.** Pooled D −0.16 [−0.45, +0.12], 12/25 runs favour EM
    (sign p 1.0). Per dataset:
    - ring −0.91 [−1.98, +0.16], 5/5;
    - smooth_decay −0.33, 3/5;
    - powerlaw −0.10, 2/5;
    - sbm5 +0.25, 1/5;
    - DD +0.29, 1/5.

    No interval is clear of zero. This matches the expectation stated before the run. MAP cells help ring's degree and
    spectral MMD (0.375 → 0.062 and 0.800 → 0.146) but worsen clustering on sbm5 (0.071 → 0.183), powerlaw and DD.
  - **Secondary, em_rank against fiedler (no verdict attached): favours EM.** Pooled D −0.41 [−0.65, −0.17], 19/25
    (sign p 0.015). The intervals are clear of zero on ring (−0.98, 5/5) and powerlaw (−0.65, 5/5). DD is level (+0.13,
    2/5). The gain is mostly spectral MMD: ring 0.800 → 0.193, powerlaw 0.842 → 0.088. The same arm also favoured EM in
    the no-rescale run (−0.86, 21/25), so the effect holds in both modes. Caveats:
    - it was one of two EM arms and carried no verdict;
    - its no-rescale result was seen before the amendment.

    Read it as exploratory.
  - **Reading.** EM's order, placed evenly the way generated graphs are, improves the generator where the Fiedler rank
    misorders the training graphs (ring's fold, powerlaw), and does nothing on DD. EM's MAP cells do not help, even though
    they fit the training graphs best (the placement table above). One untested explanation: MAP placement crowds nodes
    into 44–62 of 64 cells, but generation uses even positions, so the denoiser trains on a position distribution it
    never sees at generation.

## Final-report experiments (protocol fixed 2026-12-06, committed before the runs)

The protocol is `PROTOCOL_final.md` (commit 9c8ca54), with the decision rules as Noah set them. Nothing above this
section changed.

- **Scripts.** `final_heldout.py` (item 1), `final_hardem.py` (item 2), `final_grid.py` (item 3), `final_h3_splits.py`,
  `final_h3_paras.py` and `final_h3_report.py` (item 4), and `figure_pipeline.py` (item 5).
- **Running.** `final_run.sh cpu|gpu|report` launches the runs, and `final_summary.py` writes every table and the
  decision table to `results/final_summary.md`.
- **Seeds and pairing.** Items 1–3 draw fresh graphs on seeds 5–9 (10 per seed). The intervals are paired 95% t
  intervals over the 5 seeds (4 dof).
- **Checks before the runs.** Each script executes `confirm.py`'s code rather than copying it. On `confirm.py`'s seed 0,
  the item 2 and item 3 scripts reproduce every arm's e to 1e-9.

### Item 1. Held-out refinement: the mechanism behind H2

`final_heldout.py`; results in `results/final_heldout_<family>_n<n>_df<DF>.json`.

- **Setup.** At the true W, 20% of each graph's pairs are held out. Soft EM keeps its start by objective (1) on the
  training pairs, and the cut-norm E step then runs from that solution on the training pairs only.
- **Grid.** 4 families × n 100 / 300 / 1000 × density factor 0.25 / 0.5 / 1, which makes 36 settings with average
  degree 0.83 to 33.4.
- **Conditions.**
  - (a) The training worst cut falls: on an independent 256-start ascent, the interval of after − before lies below zero.
  - (b) The held-out error rises: e over the held-out pairs, with its interval of after − before above zero.
  - Noise fitting is supported only if both hold.

**Result: noise fitting is supported in all 36 settings.** Both conditions hold everywhere, and no held-out error
interval lies below zero. The full table, with every interval and the held-out log-likelihood, is in
`results/final_summary.md`. Held-out error, after − before, at DF 0.25 / 0.5 / 1 (every interval above zero):

| Family | n 100 | n 300 | n 1000 |
|---|---|---|---|
| sbm5 | +0.098 / +0.104 / +0.108 | +0.064 / +0.091 / +0.151 | +0.077 / +0.106 / +0.036 |
| ring | +0.063 / +0.038 / +0.037 | +0.023 / +0.028 / +0.033 | +0.022 / +0.022 / +0.025 |
| smooth_decay | +0.049 / +0.057 / +0.033 | +0.020 / +0.016 / +0.016 | +0.012 / +0.010 / +0.009 |
| powerlaw | +0.015 / +0.013 / +0.015 | +0.008 / +0.011 / +0.009 | +0.008 / +0.006 / +0.004 |

- **The step lowers the training worst cut everywhere, and raises the error on pairs it never saw everywhere.** At n 300,
  DF 1 it takes the training worst cut from 0.034 to 0.018 on sbm5 and from 0.050 to 0.013 on ring. Over the same
  steps, the held-out error rises by +0.151 [+0.106, +0.195] and +0.033 [+0.028, +0.039].
- **Agreement with the midway H2 result.** These numbers match the midway H2 differences, which were over all pairs with a
  10% mask on seeds 0–2: sbm5 +0.159, ring +0.035, smooth_decay +0.017, powerlaw +0.007.
- **The held-out log-likelihood falls too,** in 33 of 36 settings with the interval below zero. In the other three its
  interval spans zero: powerlaw n 100, DF 0.5 and 1, and smooth_decay n 100, DF 0.25.
- **The excess shrinks with n on ring, smooth_decay and powerlaw, but not consistently with density.** On ring at n 300
  it rises from +0.023 to +0.033 as DF goes from 0.25 to 1. It stays positive at n 1000 with average degree 33. sbm5 is
  not monotone in either: its largest excess is at n 300, DF 1 (+0.151).

### Item 2. Hard EM protocol: H1 rerun on fresh seeds

`final_hardem.py`; results in `results/final_hardem_gph_{sbm5,ring}_n300.json`.

- **The protocol, stated explicitly.** `confirm.py` (2026-10-28) already gave hard EM the same three starts as soft EM
  (Fiedler, degree, angular). It kept one per graph by objective (1) at hard EM's one-hot R, which equals the
  complete-data log-likelihood minus a constant (n log M).
  - Before this run, on `confirm.py`'s seed 0 for sbm5 and ring, the complete-data rule and objective (1) picked the same
    start on 20/20 graphs.
  - In the run itself they agree on 50/50 graphs per family.
- **Scope.** This item is the H1 rerun on fresh seeds 5–9 with the same rule. It has no new decision rule.

| Family | Soft EM e, new / midway | Hard EM (selected), new / midway | Best competitor (new) | H1 new | H1 midway |
|---|---|---|---|---|---|
| sbm5 | 0.247 / 0.229 | 0.368 / 0.362 | hard EM 0.368 | **−0.121 [−0.175, −0.068]** | −0.133 [−0.171, −0.095] |
| ring | 0.442 / 0.435 | 0.571 / 0.567 | angular rank 0.551 | **−0.109 [−0.117, −0.101]** | −0.115 [−0.122, −0.108] |

- **H1 holds again on both families.** It replicates on new graphs with 5 seeds, and the new intervals overlap the
  midway ones.
- **Separating the soft-vs-hard gap from start search (new / midway):**
  - (a) Soft vs. hard EM, both with start selection: sbm5 −0.121 [−0.175, −0.068] / −0.133 [−0.171, −0.095];
    ring −0.129 [−0.136, −0.122] / −0.133 [−0.154, −0.112]. Soft beats hard even when both search over starts.
  - (b) Soft EM with selection vs. soft EM from Fiedler only: sbm5 −0.089 [−0.161, −0.018] / −0.103 [−0.260, +0.054];
    ring −0.241 [−0.267, −0.216] / −0.250 [−0.310, −0.190].

  Both parts matter. Start search is the larger one on ring, where the Fiedler start folds the ring. The soft-vs-hard
  part is the larger one on sbm5. On sbm5, interval (b) now lies below zero; with 3 seeds it spanned zero.
- **Start picks.** On ring, soft and hard EM keep the angular start on all 50 graphs. On sbm5, soft EM keeps angular 29,
  Fiedler 19 and degree 2; hard EM keeps angular 29 and Fiedler 21.

### Item 3. Grid sensitivity (descriptive)

`final_grid.py`; results in `results/final_grid_gph_<family>_n300_M<M>.json`.

- **Setup.** n 300, true W on an M-cell grid, M ∈ {16, 32, 64, 128, 256}.
- **Scores.** e is against the 256-cell P, so at small M it includes W_M's discretisation. The secondary e_M is against
  W_M at the true positions, which isolates placement.
- **Prediction (Noah).** The cut-norm excess shrinks as M decreases.

| Family | Soft EM e, M 256 → 16 | H1 (soft − best), M 256 → 16 | Cut − soft (H2), M 256 / 128 / 64 / 32 / 16 |
|---|---|---|---|
| sbm5 | 0.247 → 0.319 | −0.121 → −0.156 (all below 0) | +0.147 / +0.153 / +0.209 / +0.337 / +0.475 |
| ring | 0.442 → 0.502 | −0.109 → −0.033 (all below 0) | +0.033 / +0.036 / +0.042 / +0.076 / +0.107 |
| smooth_decay | 0.406 → 0.455 | (−0.093 → −0.142) | +0.017 / +0.020 / +0.031 / +0.073 / +0.144 |
| powerlaw | 0.311 → 0.319 | (−0.014 → −0.019) | +0.010 / +0.010 / +0.010 / +0.012 / +0.019 |

- **The prediction is not borne out: the excess grows as M decreases, on every family, under both e and e_M.** Under
  e_M, sbm5 goes from +0.147 to +0.273 and ring from +0.033 to +0.122. Every cut − soft interval lies above zero at
  every M.
- **The likely reason.** A coarser grid lowers the number of sets the cut ranges over, but each cell then pools more
  nodes. Moving mass between a few large cells shifts P̂ for many pairs at once, so the same drop in the worst cut costs
  more error. This was not tested.
- **H1 holds at every M on sbm5 and ring** (descriptively), though on ring its margin shrinks at small M (−0.033 at
  M 16). Soft EM's e is flat from M 256 to 64 on every family.
- **At M = 256 the numbers match the midway table** (seeds 0–2): soft EM sbm5 0.229, ring 0.435; H2 +0.159 and +0.035.

### Item 4. H3 confirmatory (GPU)

`final_h3_splits.py`, `final_h3_paras.py` and `final_h3_report.py` (via `./final_run.sh gpu` and `./final_run.sh report`).
PARAS is unchanged at e9b9eab. There are 4 arms × 5 datasets × seeds 5–9, so 100 runs, all completed. Every seed has its
own split: fresh synthetic draws and a fresh DD split, with the generator seeds in `results/final_h3/splits_manifest.json`.
Every graph is relabelled. Results are in `results/final_h3/report.json` and `report.txt`.

D is the mean log MMD ratio against fiedler over degree, clustering, orbit and spectral; negative favours the arm.
Each cell gives the paired 95% t interval over 5 seeds and the number of seeds that favour the arm.

| Arm vs fiedler | sbm5 | ring | smooth_decay | powerlaw | DD | Pooled (25) |
|---|---|---|---|---|---|---|
| **em_rank** (primary) | +0.04 [−0.33, +0.41], 1/5 | −0.54 [−1.87, +0.80], 4/5 | −0.45 [−1.76, +0.86], 4/5 | −0.78 [−1.86, +0.29], 4/5 | +0.37 [−0.07, +0.80], 1/5 | **−0.27 [−0.62, +0.08]**, 14/25 |
| em_map | +0.88 [+0.63, +1.13], 0/5 | +0.19 [−1.28, +1.67], 2/5 | −0.54 [−1.67, +0.58], 3/5 | −0.41 [−1.53, +0.71], 3/5 | +0.43 [−0.01, +0.88], 0/5 | +0.11 [−0.26, +0.49], 8/25 |
| em_jitter | +0.54 [+0.18, +0.89], 0/5 | −0.20 [−0.66, +0.27], 4/5 | +0.19 [−1.53, +1.91], 3/5 | −0.26 [−1.20, +0.68], 3/5 | +0.37 [−0.25, +0.98], 0/5 | +0.13 [−0.19, +0.44], 10/25 |

- **Primary: the even-spaced EM order does not win.** Its pooled interval, −0.27 [−0.62, +0.08], spans 0. No dataset's
  interval lies above 0, but DD comes close (+0.37 [−0.07, +0.80]).
  - em_rank favours EM on 4/5 seeds on ring, smooth_decay and powerlaw.
  - It goes against EM on sbm5 and DD (1/5 each).
- **Crowding is not supported.** Jittered MAP's pooled interval (+0.13 [−0.19, +0.44]) does not lie below 0.
  - On sbm5 both MAP arms are worse than fiedler, with intervals above 0: em_map +0.88 and em_jitter +0.54. There MAP
    places the training graphs on 37 of the 64 cells.
  - Spreading the nodes within their cells (jitter) recovers part of that loss but not all of it.
- **Against the midway run** (seeds 0–4, one shared split, unrelabelled, global rescale):
  - em_rank was −0.41 [−0.65, −0.17] (19/25); now it is −0.27 [−0.62, +0.08] (14/25).
  - em_map was −0.16 [−0.45, +0.12] (12/25); now it is +0.11 [−0.26, +0.49] (8/25).
  - The midway em_rank advantage, which had no verdict attached there, is not confirmed. The new run has an independent
    split per seed and is relabelled.
- **Training graphs placed from the degree start** (the start kept by objective (1)):

  | Dataset | Every arm, this run (relabelled) | Midway em_rank / em_map (unrelabelled) |
  |---|---|---|
  | sbm5 | 106/320 | 131/320 |
  | ring | 73/320 | 52/320 |
  | smooth_decay | 0/320 | 0/320 |
  | powerlaw | 36/320 | 7/320 |
  | DD | 62/4120 | 56/4120 |

  - The count is the same in every arm. All four arms run the same E step on the same training graphs; the fiedler arm
    runs it only for its diagnostics.
  - After relabelling, the degree start still wins on a similar share of graphs, so it is chosen on its objective value.
    It is not chosen only through the label tie-break.
  - The two runs use different graphs, so the counts are not a paired comparison.
- **Checks.** max |ΔW| between arms is 0 in every run: the fitted W does not depend on the arm. Raw MMDs, placement
  log-likelihoods, start picks and cells used are in `report.txt`.
- **Limitation of the midway H3 run (reported here, as the protocol requires; the midway results are unchanged).**
  - Its stored splits kept node i at its true position (synthetic data) or at its chain index (DD).
  - PARAS's `degree_rank` breaks ties by label, so EM's degree start could read the true order.
  - That start was kept on 131/320 sbm5, 52/320 ring and 56/4120 DD training graphs (7/320 powerlaw, 0/320 smooth_decay).
  - All 25 midway runs also shared one split per dataset, so its pooled interval understates the variance between
    splits.

### Item 5. Pipeline figure

`figure_pipeline.py` writes `writeup/figures/pipeline.pdf` (5.5 in, 8 pt) and `writeup/figures/pipeline.png` (16:9).

- **Data.** One ring graph, n 100, average degree 10, from a figure-only split (`results/final_fig/`, 64 / 8 / 16 graphs).
- **Panels.**
  - The observed graph in a random layout.
  - The Fiedler ordering on a circle (e 0.89), which folds the ring.
  - Soft-EM positions on a circle (e 0.35), boxed as where position inference enters, replacing the Fiedler ordering.
  - A graph generated by PARAS trained on that split with the em_rank arm (one run, seed 0;
    `results/final_fig/gph_ring_n100_*`).
- **The middle panel uses soft EM under the true W (protocol fallback; the caption must say so).** PARAS sorts its fitted W
  by its Fiedler vector, so on ring that W is itself folded. Positions under it cannot be drawn as an unfolded circle.
  So in H3 on ring, EM's order helps by matching the training graphs to a folded W, not by unfolding the ring.

## EXPLORATORY: does EM's node order help GRAN? (2026-12-07; not pre-registered, no decision rule)

**Status.** Exploratory: the question, arms, budget and score were set the day of the run, there is no decision rule,
and nothing here is confirmatory.

- **Undertrained.** 3,000 optimizer steps per run: 750 epochs on sbm5 and ring, 75 epochs on DD. That is far short of GRAN's own schedule.
- **DD is filtered to 100–500 nodes**, GRAN's own DD filter, applied to train and test in every arm. That leaves 641–652 of 824 training graphs and 176–188 of 236 test graphs per seed. **The DD numbers here are not comparable to item 4's DD row.**
- **EM's order comes from PARAS's fitted W** (the `W_hat` stored by item 4's em_rank run for the same dataset and seed). On ring that W is a band with no wrap-around: the corners are 0. It is the folded W described under item 5.

Script `src/exploratory_gran.py`, results `results/exploratory_gran/`. Text report: `report.txt`, written by `python src/exploratory_gran.py report`.

**Generator.** GRAN (Liao et al. 2019), official repo cloned to `external/GRAN` (commit fc9c04a, gitignored). GRAN's code is unmodified.
- The driver adds one compatibility shim for current networkx: `nx.to_numpy_matrix` is defined from `to_numpy_array`.
- It runs its own training loop mirroring `GranRunner.train`/`test`, which avoids tensorboardX and old networkx/py2 calls.
- Hyperparameters come from GRAN's `config/gran_DD.yaml` for every dataset:
  - batch 16, Adam lr 1e-4, hidden 512, 7 layers, 20 Bernoulli mixtures, block size 1, stride 1, 2 subgraphs per graph;
  - one canonical order;
  - `max_num_nodes` = the largest training graph.
- **Arms** are identical except for the node order of the training graphs:
  - **default:** GRAN's `node_order: DFS`.
  - **fiedler:** sort by the Fiedler rank used in item 4.
  - **em:** item 4's em_rank order. Soft EM under W_hat (`em_fit` from `downstream_paras.py`, 3 starts, pick by log-likelihood), then `lexsort((mean, MAP cell))`. Checked to reproduce item 4's start, log-likelihood and MAP cells exactly on ring seed 5, graphs 0–3.
  - For fiedler and em the driver passes the graph in that order and sets GRAN's `node_order` to a name GRAN does not recognise. GRAN then uses the graph's own node order.
- **Data.** `final_h3_splits.py`'s relabelled splits for gph_sbm5_n300, gph_ring_n300 and dd, seeds 5, 6, 7.
  - Every graph is rebuilt with nodes and edges inserted in sorted-label order before any ordering. Otherwise networkx's adjacency insertion order still carries the pre-relabelling order, and GRAN's DFS reads it.
- **Ring cut.** EM's order on a ring is circular, so it is cut at the point with the fewest edges crossing the seam, and the cut is recorded per graph in each em result's `orders` field.
  - On all 192 ring training graphs (64 × 3 seeds) the best cut was at 0, i.e. EM's own linear order. 4.8 edges cross on average.
  - This is what a W without wrap-around predicts.
- **Score.** The same evaluator as item 4: PARAS's `compute_standard_mmd` (degree, clustering, orbit, spectral). The number of generated graphs equals the number of test graphs, and generated sizes are drawn from the training size distribution.
  - D = mean over the four stats of log(MMD_em / MMD_other), with each MMD floored at 1e-3 as in `final_h3_report.py`. Negative favours em.
  - Paired 95% t intervals over seeds.
- **Isolated nodes.** GRAN drops all-zero rows from generated graphs. The same convention is applied to the test graphs before scoring.
  - This removed 1 test node in total: ring seed 6, the same test set in all three arms. None on DD or sbm5.
- **Training loss** is logged every 100 steps per run (`train.loss_per_100_steps`).
- **Disclosures.**
  - Short timing-only runs (`TIMING=1`, nothing written) were used to set the budget before launch.
  - Four runs (dd em s6, sbm5 fiedler s5, sbm5 default s6, sbm5 fiedler s7) crashed with CUDA out-of-memory when too many runs shared one GPU. They were rerun unchanged (same seed and config) on a free GPU. The crash logs are kept as `logs/*.oom_crash.log`.

**Result.** D, em against each other arm (negative favours em):

| Dataset | em vs DFS (default) | favours em | em vs Fiedler | favours em |
|---|---|---|---|---|
| sbm5 n300 | −0.09 [−1.02, +0.84] | 1/3 | +0.03 [−0.49, +0.55] | 1/3 |
| ring n300 | **−1.02 [−1.83, −0.20]** | 3/3 | +0.07 [−2.79, +2.92] | 2/3 |
| DD (100–500 nodes) | −0.11 [−1.63, +1.41] | 1/3 | −0.10 [−1.30, +1.11] | 2/3 |
| pooled (n 9) | −0.40 [−0.87, +0.06] | 5/9 | +0.00 [−0.49, +0.49] | 5/9 |

Per-stat mean log ratios, in the order degree, clustering, orbit, spectral:

| Dataset | em vs DFS | em vs Fiedler |
|---|---|---|
| sbm5 | +1.63, −1.46, −0.20, −0.33 | +0.61, −0.38, −0.35, +0.26 |
| ring | −2.30, −0.72, −0.41, −0.64 | −0.70, +0.58, +0.15, +0.24 |
| DD | −0.46, +0.11, −0.23, +0.15 | +0.71, −0.06, −0.87, −0.17 |

- **Ring vs DFS.** The one interval that excludes 0 is ring against DFS. There DFS-trained GRAN gets the degree distribution badly wrong (degree MMD 0.52, against 0.05 for em and 0.11 for Fiedler).
  - Em is no better than Fiedler on ring. So this is a spectral-order-vs-DFS effect, not something EM adds.
- **Em vs Fiedler** is indistinguishable everywhere: pooled D +0.00 [−0.49, +0.49].
- **Training loss.** DFS reaches a lower training loss than both spectral orders on every dataset at 3,000 steps:
  - sbm5: 0.122 vs 0.147–0.148;
  - ring: 0.123 vs 0.149;
  - DD: 0.071 vs 0.078 (em) and 0.088 (fiedler).
  - The fiedler and em loss curves track each other on sbm5 and ring. On DD em trains faster than fiedler from step ~1,000.
  - Lower loss under one order does not mean better samples: loss is the likelihood of that order's sequence.

## H3 rerun with 20 fresh seeds (protocol fixed 2026-12-07, committed before the run)

`PROTOCOL_h3_more.md` (commit 851cf87). This is item 4's H3 test, unchanged except for the seeds and arms:
- 20 fresh seeds (10–29) per dataset instead of 5, and two arms (fiedler, em_rank), so 200 PARAS runs.
- It was decided after item 4's result was known. Item 4 stays the confirmatory result.

Results are in `results/final_h3_more/`; the report is in `report.txt` and `report.json` there (`./h3_more_run.sh report`).

**Result.** D = mean log MMD ratio, em_rank against fiedler (negative favours em_rank), paired 95% t:

| Dataset | Seeds 10–29 (primary) | Favours em | Seeds 5–29 (secondary) | Favours em |
|---|---|---|---|---|
| sbm5 | −0.15 [−0.43, +0.12] | 11/20 | −0.12 [−0.34, +0.11] | 12/25 |
| ring | **−0.69 [−1.02, −0.36]** | 17/20 | **−0.66 [−0.98, −0.34]** | 21/25 |
| smooth_decay | **−1.10 [−1.35, −0.85]** | 20/20 | **−0.97 [−1.26, −0.69]** | 24/25 |
| powerlaw | **−0.87 [−1.12, −0.62]** | 19/20 | **−0.85 [−1.09, −0.61]** | 23/25 |
| DD | **+0.30 [+0.09, +0.50]** | 7/20 | **+0.31 [+0.14, +0.48]** | 8/25 |
| pooled | **−0.50 [−0.65, −0.35]** | 74/100 | **−0.46 [−0.59, −0.32]** | 88/125 |

- **H3 rule (item 4's): does not win, on both the primary and the secondary.** The pooled interval lies below zero (about
  40% lower MMD on the geometric mean), but DD's interval lies above zero, and the rule requires that no dataset's
  interval do so.
- **Where EM helps:** on ring, smooth_decay and powerlaw EM's order clearly gives better graphs, mostly through the degree
  and spectral MMDs. On ring the clustering MMD goes the other way: per-stat log ratio +1.30.
- **Where it doesn't:** on sbm5 there is no detectable difference. On DD EM's order is reliably worse: degree +0.62,
  orbit +0.37.
- **Checks:** max |ΔW| between the arms is 0 in every run. Degree starts were kept on 547/1280 sbm5, 252/1280 ring,
  2/1280 smooth_decay, 60/1280 powerlaw and 251/16480 DD training graphs. All graphs are relabelled, so the degree start
  carries no label information.

**Disclosures (runs that did not finish on the first try; every rerun was unchanged: same seed, split and settings).**
- **Killed:** 6 DD runs (seeds 22–24, both arms) were killed mid-scoring at 15:31, with no error. This was when the
  session that launched them was torn down. They were rerun from scratch; the partial logs are kept as
  `logs/*.killed.log`. The launcher was then started detached (`setsid nohup`), and its job list now skips runs whose
  result exists.
- **Disk full:** 18 powerlaw runs failed at 18:56 when the machine's root disk filled up from other users' files, so
  they could not write. They were rerun after space was freed (`logs/*.diskfull.log`).
  - One of them (fiedler s18) had left an empty PARAS output file, so its first rerun stopped at PARAS's
    overwrite guard (`logs/*.stale.log`). The empty file was set aside and the run repeated.
- **Launcher fix:** one empty-queue job (GNU `xargs` runs its command once with no input) stopped at the argument check
  and wrote nothing. The launcher now uses `xargs -r`.
- **Timeline: the protocol was committed before any run** (2026-12-07, local time UTC−6). All of these are local records
  on this machine: there is no third-party timestamp, because 851cf87 was first pushed after the runs.
  - 13:34:39–13:36:45: splits for seeds 10–29 built (data only; `stat` on the split pickles and `splits_manifest.json`).
  - 13:36:50: the report wrapper was checked on item 4's seeds 5–9 only, while the new folder was still empty. It
    reproduced item 4's −0.272 [−0.622, +0.078].
  - **13:36:57: commit 851cf87** (protocol, report script, driver and splits script). Checks: `git log -1 --format=%ci 851cf87`,
    `git reflog --date=iso`, and the change time of the commit's object file under `.git/objects/85/`.
  - **13:36:58: launch.** The first run logs (`logs/dd_*_s10.log`, `dd_*_s11.log`) were created then: `stat -c %w`.
  - 13:59:41: first result file.
  - **Unchanged since the commit:** `git diff 851cf87 --` on `PROTOCOL_h3_more.md`, `src/final_h3_more_report.py`,
    `src/final_h3_paras.py`, `src/final_h3_splits.py`, `src/final_h3_report.py` and `src/downstream_paras.py` is empty. The
    only later change is to the launcher `h3_more_run.sh`: it skips runs whose result exists, and uses `xargs -r`.
  - **What was fixed before the run, and what was not.** The seeds, arms, score, intervals, rule and the
    primary/secondary split were fixed before any of the 200 runs. The decision to run the extension, and to use 20
    seeds and two arms, was made after item 4's result was known.
- **Storage:** gitignored data (splits, `data/`, `external/`, generated-graph pickles, GRAN logs) now lives under
  `/array/dahlenw/graphon-em/` at the same relative paths. Each path in the repo is a symlink to it, and tracked files are
  unchanged.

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
powerlaw (0.299). Full records in `results/em_positions_*.json` under `W_recovery_*`. Write-up: `writeup/method.tex` (archived, in git history, last at commit 9c8ca54;
method and the comparison with Sischka & Kauermann 2022, arXiv 1903.06936, the closest prior work).
