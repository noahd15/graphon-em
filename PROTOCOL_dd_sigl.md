# DD with a SIGL graphon (fixed 2026-12-08, committed before the runs)

## Why

In the 20-seed H3 rerun (`PROTOCOL_h3_more.md`), EM's node order (em_rank) made PARAS's generated graphs better on ring,
smooth and power law but reliably worse on DD: D +0.30 [+0.09, +0.50], 7/20 seeds favour EM. Degree MMD (+0.62) and
orbit MMD (+0.37) got worse. EM still fit the DD training graphs better than the Fiedler order did (log-likelihood per
pair −0.148 against −0.212).

EM places nodes under PARAS's fitted W. That W comes from moment matching (momentnet), which never sees node positions.
One explanation for DD is that this W is a poor node-level model of proteins, so EM's order adapts to the wrong W.

SIGL (Azizpour, Zilberstein and Segarra, *Scalable Implicit Graphon Learning*) fits W from the training graphs' sorted
adjacency, by edge reconstruction, rather than from moments. This run asks whether EM's order helps on DD when W comes
from SIGL. It was decided after the 20-seed result was known, so it is **exploratory**. It does not change any H3
verdict.

## What changes, and what doesn't

- **Changed:** only the graphon fit. `src/dd_sigl_paras.py` swaps PARAS's `fit_momentnet` for SIGL, in memory.
- **SIGL settings:** the code is graphdiff's `third_party/Graphon-Moment-Matching/SIGL/tools.py`, unchanged, with
  `trainSIGL.py`'s defaults:
  - GCN 8-8-8 and SIREN 20-20 with w0 10;
  - Adam with lr 0.01, 100 epochs in each stage, batch 1024;
  - pooling h = ⌊ln n⌋.

  No setting is tuned.
- **The grid:** W[i, j] = (f(xᵢ, xⱼ) + f(xⱼ, xᵢ)) / 2 at the 64 cell centres. The diagonal is not zeroed.
- **Unchanged:** after the fit, PARAS's own code sorts the grid by its Fiedler vector and rescales it to the training
  density, exactly as it does for momentnet. The denoiser, generation and scoring are PARAS at e9b9eab. The E step
  and the em_rank placement are item 4's.
- **Data:** DD, seeds 10–29, using the 20-seed rerun's splits (`results/final_h3_more/splits/dd_split3_s<seed>.pkl`).
- **Arms:** fiedler and em_rank, both under the SIGL W, which makes 40 PARAS runs.
- **The momentnet comparison:** the momentnet runs are the 20-seed rerun's DD runs (`results/final_h3_more/`), read
  only. They use the same splits, seeds and PARAS settings.
- **Same training graphs for both estimators.** The fit phase reads the training graphs with PARAS's own `load_split`,
  exactly as `run_experiment.py` does for momentnet: the split's 824 training graphs, relabelled, those with at least 3
  nodes, and no size cap. The momentnet runs record `n_train` 824 and the same split files. The cached grid stores a
  fingerprint of the graphs it was fitted on, and the PARAS run refuses a mismatch.
  - The 100–500 node DD filter belonged to the exploratory GRAN test only. The H3 DD runs never used it.
- **One SIGL grid per seed.** SIGL's GPU fit is not bit-reproducible, so each seed's grid is fitted once (phase 1),
  cached in `results/dd_sigl/sigl_W/`, and read by both arms (phase 2). The cache holds a fingerprint of the training
  graphs, and a mismatch stops the run.

## Score and comparisons

D(a, b) per seed is item 4's score: the mean over degree, clustering, orbit and spectral MMD of
log(max(MMD_a, 10⁻³) / max(MMD_b, 10⁻³)). Negative favours a. Each comparison gets a paired 95% t interval over the 20
seeds (19 dof) and a sign count.

- **A (primary).** em_rank against fiedler, both under SIGL's W.
  - EM's order **helps** on DD under SIGL if the interval lies below 0.
  - It **hurts** if the interval lies above 0.
  - Otherwise there is no detectable difference.
- **B.** A minus the same comparison under momentnet, per seed. SIGL makes EM's order relatively better if the interval
  lies below 0.
- **C1.** fiedler under SIGL against fiedler under momentnet: does SIGL help PARAS's default?
- **C2.** em_rank under SIGL against em_rank under momentnet.
- **C3.** em_rank under SIGL against fiedler under momentnet: the new pipeline against PARAS's default.

**A is the main question: does EM's order still hurt on DD under SIGL's W?** B and C1–C3 are supporting, with no
correction for multiple comparisons. B subtracts two noisy estimates, so its interval will be wider than A's, and 20
seeds may not resolve it. An unresolved B does not override A. A raw MMD change alone says little, because
the graphon is PARAS's prior for both arms; the test of the explanation is A next to its momentnet value (B).

## Does the SIGL graphon describe DD better?

`src/dd_sigl_graphon_check.py` runs after the PARAS runs, on each seed's DD **test** graphs, which neither fit saw. It
uses the grid each fit actually gave PARAS (W_hat in the fiedler run's JSON).

- **Per test graph, on held-out pairs** (as in H2):
  - 20% of the pairs i < j are hidden, with the rng seeded by seed and graph index. Everything is fitted on the
    observed 80% and scored on the hidden 20%.
  - p is the density of the observed pairs. Each graphon is rescaled to p, so the score is about structure, not
    density, and the constant graphon is p.
  - Placement uses item 4's soft E step with the hidden pairs left out:
    - the starts' ranks come from the observed graph, with hidden edges removed;
    - the start is kept by likelihood on the observed pairs;
    - each node goes to its MAP cell.
  - The Fiedler placement of the observed graph is also scored.
  - The score is the mean log-likelihood per hidden pair.
- **Comparisons**, paired over the 20 seeds:
  - **G1:** SIGL minus momentnet. SIGL **fits DD better** if the interval lies above 0.
  - **G2:** SIGL minus constant. SIGL is **near-constant** if the interval does not lie above 0.
  - **G3:** momentnet minus constant (reported).
- **Distance from constant:** std(W)/mean(W), and the cut norm of W/mean(W) − 1.
- Because placement and scoring use disjoint pairs, the comparison with the constant graphon is fair, as is SIGL against
  momentnet.

**Reading, fixed now:**

| SIGL graphon | A: EM vs Fiedler under SIGL | Reading |
|---|---|---|
| Near-constant (G2) | anything | Inconclusive about the estimator |
| Fits DD better (G1) | interval not above 0 | The momentnet estimate was the bottleneck |
| Fits DD better (G1) | interval above 0 | A single graphon may not suit proteins, or the even-spacing step is the issue |
| Neither | anything | SIGL is no better a model of DD, so the run says little about misspecification |

**Also reported:**
- per-statistic log ratios and mean raw MMDs;
- max |ΔW| between the SIGL arms, which is 0 by construction;
- the grids' mean and effective rank;
- SIGL fit times;
- EM's start picks and placement log-likelihoods per pair.

## Running

`./dd_sigl_run.sh all` runs three phases:
1. 20 SIGL fits, all at once. SIGL's stage 1 (about 20 GB of GPU memory) is admitted two at a time per GPU, and stage 2
   (single-threaded, about 50 minutes) runs in parallel. This is scheduling only;
2. 40 PARAS runs, 3 per GPU;
3. the graphon check.
`./dd_sigl_run.sh report` runs `src/dd_sigl_report.py`, which was written with this protocol.

**Disk.** The root disk was down to 1 GB free, and that is how 18 runs failed last time. Before launch,
`~/.cache/huggingface` and `~/.cache/relbench` (30 GB, ours) were moved to `/array/dahlenw/dotcache/` and
symlinked back, which leaves about 31 GB free. SIGL's library writes no files; we don't call its plotting helpers.
Each run writes about 1 MB, and a job waits to start while the disk has under 2 GB free.

All 40 runs are reported. A run that fails for reasons outside the method (a killed process, a full disk) is rerun
unchanged and disclosed.

**Smoke tests before the commit,** none on seeds 10–29 and nothing tuned:
- the SIGL fit alone, with no PARAS run, on item 4's seed 5 split: it checked that the fit runs, its time and memory,
  and that PARAS's sort and rescale accept the grid; the output is outside the repo. What it showed:
  - stage 1 took 5 minutes with about 20 GB of GPU memory; stage 2 took 50 minutes, single-threaded at 3% GPU use;
  - one epoch of each stage was then timed on the same graphs, to plan the scheduling above;
  - the raw grid's mean was 0.0029, against a training density of 0.0275, so the pooled histograms' size weighting
    favours the large, sparse graphs; PARAS's rescale removes this;
  - the grid ranged from 0.0005 to 0.0388, but its row means barely varied (spread 0.0001), so the degree function is
    nearly flat.

  This was seen before this commit. The reading table and comparisons were written before the fit finished, and
  nothing was changed in response;
- the graphon check's code path (`SMOKE=1`): seed 5, item 4's momentnet grid in both slots, 3 test graphs, nothing
  written. It printed momentnet's held-out log-likelihood per pair on those 3 graphs (EM placement −0.164, constant
  −0.135). This was seen, and is not part of any result.

**Not tested here:** SIGL's own GCN latent positions as training positions.
