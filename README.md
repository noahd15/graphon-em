# graphon-em

Inferring latent node positions under a graphon with EM. This is my CS 6362 (Advanced ML) project, fall 2026.

A graphon W generates a graph by giving each node a position t ∈ [0, 1] and connecting i and j with probability
W(tᵢ, tⱼ). Most graphon estimators and graphon-based generators (including my own generator, PARAS) need those
positions and get them by sorting nodes by degree or by the Fiedler vector. On graphons where every node has the same
expected degree (equal blocks, a ring), degree carries no position information and the Fiedler vector folds the ring.
I wanted to know whether inferring the positions by EM does better, and whether it matters downstream.

The full lab notebook (every protocol, amendment and exploratory run, about 1,400 lines) is the README at commit
`10669db`. This file is the summary.

The repo now holds only what's needed to run the experiments. The result files, run logs, protocols and writeup that
back every number below are at commit `af70585` (`git checkout af70585 -- results writeup PROTOCOL_*.md`).

## Hypotheses

- **H1.** On the equal-degree families (five-block, ring), at the true W, soft EM recovers positions better than the
  degree rank, Fiedler rank, angular rank and hard EM. The score is e = ‖P̂ − P‖_F / ‖P‖_F on edge probabilities.
- **H2.** A cut-norm E step, warm-started from soft EM, does not lower e on any family.
- **H3.** In PARAS, with everything else unchanged, training the denoiser on EM's node order instead of the Fiedler
  rank gives better generated graphs. The score is D = mean log MMD ratio over degree, clustering, orbit and spectral
  MMD; negative favours EM.

H1 and H2 protocols were committed on 2026-10-28 before their runs, and H3 on 2026-11-13. The final-report protocol is
`PROTOCOL_final.md` and the 20-seed H3 extension is `PROTOCOL_h3_more.md` (both at `af70585`); both were committed
before their runs.
All intervals are paired 95% t intervals over seeds.

A note on the spectral orderings: both use the normalised adjacency N = D^-1/2 A D^-1/2, not the Laplacian D − A. The
Fiedler rank sorts by eigenvector 2 of N (eigenvalues descending, per connected component), which is the Fiedler
vector of the normalised Laplacian I − N. The angular rank sorts by the angle of eigenvectors 2 and 3 of N.

## Results

### H1 and H2 (true W, n 300, average degree 10)

d = e(soft EM) − e(best competitor) for H1, and e(cut-norm step) − e(soft EM) for H2.

| Family | Soft EM e | Best competitor | H1, seeds 0–2 | H1, fresh seeds 5–9 | H2: cut − soft |
|---|---|---|---|---|---|
| five-block | 0.229 | hard EM 0.362 | **−0.133 [−0.171, −0.095]** | **−0.121 [−0.175, −0.068]** | +0.159 [+0.150, +0.169] |
| ring | 0.435 | angular 0.550 | **−0.115 [−0.122, −0.108]** | **−0.109 [−0.117, −0.101]** | +0.035 [+0.029, +0.042] |
| smooth | 0.406 | hard EM 0.502 | (−0.096) | (−0.093) | +0.017 [+0.013, +0.021] |
| power law | 0.312 | degree 0.326 | (−0.014) | (−0.014) | +0.007 [+0.002, +0.013] |

- **H1 holds** on five-block and ring, and it replicates on fresh seeds. Smooth and power law are descriptive only.
  - It holds only when each graph keeps the EM start (Fiedler, degree or angular) with the best likelihood. From the
    Fiedler start alone, soft EM loses on ring.
  - Mean field with start selection matches long Gibbs chains to within 0.016 at about 1/600 of the compute.
- **H2 is not refuted.** The cut-norm step makes e worse on every family, even though it drives the worst cut well
  below the value at the true positions.
- **Why the cut norm fails** (final item 1, 36 settings: 4 families × n 100/300/1000 × 3 densities, 20% of pairs held
  out). In every setting the cut-norm step lowers the training worst cut and raises the held-out error. It fits noise.
- **Grid size** (final item 3, M = 16 to 256 cells): H1 holds at every M on five-block and ring.
- **Real data** (exploratory):
  - College football (2014–2019 seasons): H1 holds on e, ARI and AUC.
  - Facebook ego nets: soft EM beats every ordering by about 0.2 AUC, but not hard EM, so H1 does not hold there.
  - DD proteins: dropped as an H1 test, because the truth isn't a fixed point of EM under its own W.

### H3: does EM's order help the generator?

PARAS is unchanged. Arms share the fitted W (max |ΔW| = 0) and differ only in the training graphs' node positions.
Datasets: five-block, ring, smooth and power law at n 300, plus DD proteins.

| Dataset | Item 4 (seeds 5–9) | EM better | Extension (seeds 10–29) | EM better |
|---|---|---|---|---|
| five-block | +0.04 [−0.33, +0.41] | 1/5 | −0.15 [−0.43, +0.12] | 11/20 |
| ring | −0.54 [−1.87, +0.80] | 4/5 | **−0.69 [−1.02, −0.36]** | 17/20 |
| smooth | −0.45 [−1.76, +0.86] | 4/5 | **−1.10 [−1.35, −0.85]** | 20/20 |
| power law | −0.78 [−1.86, +0.29] | 4/5 | **−0.87 [−1.12, −0.62]** | 19/20 |
| DD | +0.37 [−0.07, +0.80] | 1/5 | **+0.30 [+0.09, +0.50]** | 7/20 |
| pooled | −0.27 [−0.62, +0.08] | 14/25 | **−0.50 [−0.65, −0.35]** | 74/100 |

- **Decision rule:** EM's order wins if the pooled interval is below zero and no dataset's interval is above zero.
- **Item 4 is the confirmatory test, and EM's order does not win there:** the pooled interval crosses zero.
- **The 20-seed extension uses the same method, score and rule.** EM's order still does not win, but now because it is
  reliably worse on DD.
  - The pooled effect is clearly negative: about 40% lower MMD, as a geometric mean.
  - EM helps a lot on ring, smooth and power law, mostly through the degree and spectral MMDs.
  - It makes no difference on five-block.
  - Pooling all 25 seeds gives the same picture: −0.46 [−0.59, −0.32], with DD +0.31 [+0.14, +0.48].
- **Other placements did no better** (item 4): EM's MAP cells gave +0.11, and MAP cells spread within each cell gave
  +0.13.
- **GRAN** (exploratory, no rule, undertrained): EM's order vs Fiedler is indistinguishable, pooled +0.00 [−0.49, +0.49].
  EM's order beat GRAN's default DFS order on ring only, and Fiedler's order looked about as good there (not tested).

## Caveats

- **Synthetic node order (fixed 2026-11-01).** The synthetic samplers put node i at the i-th position. Degree ties were
  broken by label, so some methods could read the truth. Every H1/H2 number above is from the rerun after the fix; the
  old numbers are in the lab notebook.
- **Midway H3 run.** It had the same kind of leak on the PARAS side and one shared split for every seed. Item 4
  relabels every graph and draws a fresh split per seed. The midway em_rank advantage (−0.41) did not hold up there.
- **The 20-seed extension was my call after seeing item 4's result.** Its protocol (seeds, arms, score, rule, primary
  and secondary analysis) was committed in `851cf87` at 13:36:57 on 2026-12-07, and the runs started at 13:36:58.
  - The record is local: git, file times and the session log. The commit was pushed after the runs, so there's no
    outside timestamp.
  - No method or analysis file changed after that commit; only the launcher did.
  - Some runs were killed or hit a full disk. They were rerun unchanged, and the failed logs are kept in
    `results/final_h3_more/logs/`.
  - All 200 runs (5 datasets × 20 seeds × 2 arms) finished and are in the table. `src/check_h3_outputs.py` checks
    each result file rather than exit codes (four finite MMDs, the right seed and split, W shared across arms, the
    training-position file): 200/200 pass, and item 4's 100/100 pass too.
- **GRAN test.** Exploratory only:
  - 3 seeds and 3,000 training steps;
  - DD filtered to 100–500 nodes, so not comparable to the DD rows above;
  - EM's order comes from PARAS's fitted W, which on ring has no wrap-around.
- **SIGL graphon on DD** (exploratory, `PROTOCOL_dd_sigl.md`, pushed before the runs). The DD extension again, with
  PARAS's graphon fit by SIGL instead of MomentNet; 20 seeds, 40 runs, all pass the output check.
  - SIGL's W fits held-out DD pairs better than MomentNet's and better than a constant one; MomentNet's was worse than
    constant.
  - EM vs Fiedler: +0.18 [−0.00, +0.37], 8/20, against +0.30 under MomentNet. The change, −0.11 [−0.42, +0.19],
    isn't resolved.
  - SIGL's graphs are worse for both orders (+0.54 Fiedler, +0.43 EM vs MomentNet), so a better W fit didn't give
    better graphs.

## Layout

    src/                   all scripts (experiments, reports, figures)
    tests/                 checks for the data shuffles, the node-order fix, the GW ordering and the SDP cut bound
    results/               written by the runs (not tracked; the committed results are at af70585)
    writeup/               figures written by the figure scripts (not tracked)
    run.sh                 CPU wrapper
    final_run.sh           final-report runs: cpu (items 1–3), gpu (item 4), report
    h3_more_run.sh         20-seed extension: splits, gpu, report
    dd_sigl_run.sh         SIGL-on-DD runs: fit, gpu, check, report
    vae_run.sh             VAE node positions (exploratory), GPU wrapper for src/vae_positions.py

Large data that isn't tracked lives in `/array/dahlenw/graphon-em/` and is symlinked into the repo at the same paths:
- the data splits (rebuilt exactly by `final_h3_splits.py`);
- `data/` and `external/` (GRAN);
- generated-graph pickles.

## Running

The scripts expect graphdiff at `../graphdiff` (override with `GRAPHDIFF=...`) and PARAS at `~/repos/paras`. `run.sh`
puts graphdiff and `src/` on the path and uses the digress conda env; bare script names are looked up in `src/`.

    ./run.sh confirm.py gph_sbm5_n300        # H1/H2 on one family
    ./run.sh tests/test_relabel.py           # a test
    ./final_run.sh cpu | gpu | report        # final-report items 1-4
    ./h3_more_run.sh splits | gpu | report   # 20-seed H3 extension
    ./dd_sigl_run.sh fit | gpu | check | report   # SIGL graphon on DD
    python3 src/check_h3_outputs.py item4 | more20 | sigl   # output checks
    python3 src/final_summary.py             # rebuild results/final_summary.md
    python3 src/exploratory_gran.py report   # GRAN test report (needs external/GRAN at fc9c04a)

H3 and GRAN need a GPU; everything else runs on CPU.
