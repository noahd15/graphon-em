# Final-report experiments: protocol (written 2026-12-06, approved and committed before any confirmatory run)

Five items for the final report (presentation Wed 2026-12-09). Items 1, 2, 3 and 5 are due Monday night (12-07); item 4
runs on the GPUs in parallel. This file is committed before the runs. The decision rules below are Noah's, unchanged; where
a rule needs an operational detail, the detail is marked **(operational)** and is fixed here before the run.

## General rules

- **Nothing existing changes.** No existing result file, script or writeup text is modified. Each item is a new script
  writing new results files (`results/final_*.json`, `results/final_h3/`). Each run's log goes to `results/_final_*.log`.
- **Intervals.** Paired 95% t intervals. The unit is the seed: each seed's value is pooled over its graphs (as in
  `confirm.py`), and the t interval has (seeds − 1) degrees of freedom, so 4 dof for 5 seeds. Item 4 pairs by dataset ×
  seed, as in the midway protocol.
- **Seeds.** All synthetic draws in items 1–3 use fresh seeds 5–9 (10 graphs each). These seeds have not been used by any
  earlier run, so no graph in items 1–3 has been seen before. Item 4 uses PARAS seeds 5–9.
- **True W.** Items 1–3 run at the true W. Every script reuses `confirm.py`'s sampler, relabelling, masks, E steps,
  start rule and score by executing its code; none of them is copied or changed.
- **Nothing is tuned after the run.** No setting below was chosen by looking at results on seeds 5–9.
- **Run order.** Items 1–3 (CPU, about 15 minutes wall in total) and item 4 (GPU, about 2–2.5 hours wall) start together
  once this file is committed. Item 5 is built while item 4 runs.

## Checks run before this protocol (no confirmatory seed touched)

- **Reproduction.** On `confirm.py`'s own seed 0 (graphs already reported), `final_hardem.py` (sbm5, ring) and
  `final_grid.py` at M = 256 (ring) reproduce every arm's e in `results/confirm_gph_*_n300.json` to within 1e-9. The
  worst cut matches too (ring: 0.0503 → 0.0126). Hard EM's complete-data pick matches `confirm.py`'s pick on 20/20 graphs.
- **Smoke tests (seed 100; outputs deleted).** These checked mechanics and timing only, but their printed values were
  seen, so they are disclosed:
  - item 1: sbm5 n 300 DF 1, held-out error after − before +0.147; ring n 1000 DF 1, +0.032; powerlaw n 100 DF 0.25,
    +0.011 (one seed, 10 graphs each);
  - item 3: sbm5 and ring at M = 16;
  - item 4: one 3-step PARAS run (ring, em_jitter), which showed the placement diagnostic (MAP cells 49/64; degree
    start kept on 12/64 graphs).
- **Prior knowledge from the midway report** (disclosed because it shaped items 1 and 4): H2's cut-norm step raises e on
  every family at n 300. In the midway H3 run (seeds 0–4), the even-spaced EM order was the secondary arm and favoured EM
  (pooled −0.41 [−0.65, −0.17]), while MAP cells did not.

---

## Item 1. Held-out refinement: the mechanism behind H2

Script: `final_heldout.py`. This replaces the planned cross-fit.

**Question.** Does the cut-norm E step lower the worst cut on the pairs it sees by fitting their noise, at the cost of
pairs it does not see?

- **Grid.** 4 families (sbm5, ring, smooth_decay, powerlaw) × n ∈ {100, 300, 1000} × density factor DF ∈ {0.25, 0.5, 1},
  which makes 36 settings.
  - DF scales W, and the sampler's average degree with it: 10 · (n − 1)/299 · DF.
  - That gives average degrees of 0.83 / 1.66 / 3.31 at n 100, 2.5 / 5 / 10 at n 300, and 8.4 / 16.7 / 33.4 at n 1000.
  - The true W in probability units is DF × `confirm.py`'s W, and the true P is DF × P.
- **Data.** Seeds 5–9 × 10 graphs per setting (`confirm.py`'s sampler and relabelling). 20% of each graph's pairs are
  held out (`HOLD` 0.2, drawn from the seed's mask generator).
- **Before.** Soft EM from the Fiedler, degree and angular starts. The start is kept per graph by objective (1) on the
  training pairs. This is `confirm.py`'s rule, and the held-out pairs are never seen.
- **After.** The cut-norm E step (`em_positions.py`: 60 steps, Adam lr 0.2, full 256 grid, 16-start inner ascent),
  warm-started from that solution, on the training pairs only.
- **Measures**, before and after. Each is pooled per seed over its 10 graphs.
  - *Training worst cut.* Fresh ascent (256 starts, seed 1) on the training pairs, relative to training pairs × density.
    This is `confirm_cutcheck.py`'s "fresh" measure: the E step never sees this ascent, so the measure cannot be
    gamed by drift. The E step's own ascent value is reported alongside.
  - *Held-out error.* ‖P̂ − P‖_F / ‖P‖_F over the held-out pairs, with P̂ᵢⱼ = rᵢᵀ W rⱼ (e restricted to held-out pairs).
  - *Held-out log-likelihood.* Mean log-likelihood of A per held-out pair under P̂ (nats).
  - *Training-pair error* (descriptive). The same form as the held-out error, over the training pairs.
- **Decision rule, per setting.**
  - **Noise fitting is supported** in a setting if the training worst cut falls and the paired held-out error difference
    (after − before) has its 95% interval above zero.
  - *(operational)* "The training worst cut falls" means that the paired 95% interval of after − before on the fresh
    measure lies below zero.
  - **Also reported:** every setting where the held-out error interval lies below zero.
- **Reported.** A 36-row table with, before and after: the training worst cut, held-out error, held-out log-likelihood and
  training-pair error. Each difference is given with its interval, and each setting with soft EM's start picks. The
  held-out log-likelihood carries no verdict.
- **Each condition is reported separately for every setting:** (a) the training worst cut falls; (b) the held-out error
  interval lies above zero. The verdict is (a) and (b), so a setting where only one holds is visible.
- **Midway reference.** At n 300, DF 1 the midway H2 result (10% mask, seeds 0–2, `results/confirm_gph_*_n300.json`) is
  shown next to the new numbers. It is the nearest earlier comparison; the mask and the seeds differ.

## Item 2. Hard EM protocol

Script: `final_hardem.py`. sbm5 and ring, n 300, seeds 5–9 × 10 graphs, 10% mask, as in `confirm.py`.

- **Hard EM with start search.** Hard EM runs from the same three starts as soft EM (Fiedler, degree, angular). Per graph
  it keeps the start with the highest complete-data log-likelihood of its cells on the observed pairs:
  Σ_{i<j observed} Aᵢⱼ log W(aᵢ, aⱼ) + (1 − Aᵢⱼ) log(1 − W(aᵢ, aⱼ)).
  - *Note.* `confirm.py` already gave hard EM three starts, with selection by objective (1) at its one-hot R. That equals
    this complete-data log-likelihood up to a constant (the two picks agree on 20/20 graphs of seed 0). Item 2 therefore
    computes the objective directly, reruns on fresh seeds with 5 instead of 3, and reports the decomposition below.
- **Protocol stated explicitly** (README and the results file's `protocol_note`). `confirm.py` gave hard EM the same
  three starts and kept one by objective (1) at its one-hot R, which is the complete-data log-likelihood minus n log M.
  On seed 0 of sbm5 and ring the two rules pick the same start on 20/20 graphs. Item 2 has no new decision rule: it is the
  H1 rerun on fresh seeds with the same rule. The agreement count is also recorded for the new run.
- **Reported arms.** Hard EM from Fiedler only; hard EM with selection; soft EM from Fiedler only; soft EM with selection;
  the degree, Fiedler and angular ranks.
- **H1, rule unchanged.**
  - d = e(soft EM, selected) − e(best competitor). The competitors are the degree, Fiedler and angular ranks and hard EM
    with selection; the best is the lowest mean e over the 5 seeds.
  - H1 holds on a family if the 95% interval lies below zero, and H1 holds if it holds on both sbm5 and ring.
- **Separating the soft-vs-hard gap from start search** (descriptive, each with its interval):
  - (a) soft EM − hard EM, both with start selection;
  - (b) soft EM with selection − soft EM from the Fiedler start only;
  - also: hard (selected) − hard (Fiedler), soft (Fiedler) − hard (Fiedler), and `confirm.py`'s Fiedler-start H1
    comparison.
- **Midway reference.** The new numbers are shown next to the midway ones (`results/confirm_gph_{sbm5,ring}_n300.json`,
  seeds 0–2), which stay unchanged.
- **Also reported:** start picks, and agreement between the complete-data pick and `confirm.py`'s objective (1) pick.

## Item 3. Grid sensitivity (descriptive only)

Script: `final_grid.py`. n 300, true W, seeds 5–9 × 10 graphs, all four families, M ∈ {16, 32, 64, 128, 256}.

- **Everything runs on the M grid.** W_M = `sg.graphon(family, r=M)`, scaled to the training density as
  `em_positions.py` scales the 256 grid.
  - The ranks enter as bilinear weights on the M grid.
  - Soft and hard EM run from three starts, kept by objective (1).
  - The cut-norm E step is warm-started from soft EM and sees the full M grid (`CUT_K` = M), with 60 steps.
  - The arms are `confirm.py`'s `run_graph`, unchanged.
- **Scores.**
  - *e.* Against the 256-cell P at the true positions, as in `confirm.py`, so e includes W_M's discretisation. The true
    positions under W_M are reported as that floor. On sbm5 the floor is large at M = 16, because 5 blocks do not align
    with 16 cells.
  - *e_M* (secondary). Against P_M = W_M at the true positions: the error of placement alone. Here the truth scores 0.
- **Reported, per family and M:**
  - soft EM's e (and e_M);
  - the best competitor by H1's rule, and soft − best, on sbm5 and ring;
  - cut − soft (H2's difference) on all four families, with intervals;
  - the worst cut before and after.
- **Midway reference.** The M = 256 row is the midway H1/H2 comparison on fresh seeds; the midway numbers (seeds 0–2)
  are shown next to it.
- **No decision rule.** Noah's prediction, recorded before the run: the cut-norm excess (cut − soft) shrinks as M
  decreases. The report states, per family, whether the mean excess falls monotonically from M = 256 to M = 16, and
  attaches no verdict.

## Item 4. H3 confirmatory (GPU)

Scripts: `final_h3_splits.py` (data), `final_h3_paras.py` (driver), `final_h3_report.py` (report, written now), launched
with `final_run.sh gpu`.

- **PARAS unchanged at commit e9b9eab** (`~/repos/paras`, clean). It is used as a library: one function is replaced in
  memory, exactly as in `downstream_paras.py`.
- **Settings.** The midway settings: graphon arm, 2 layers, 6000 steps, mode `global`, T 30, R 64, κ 4, per-graph density
  draw, MomentNet, `ORDER=fiedler`.
- **E step.** The midway E step itself (`downstream_paras.py`'s `em_fit`, executed, not copied): soft EM under the fitted
  W, R = 64, 40 damped passes from the Fiedler, degree and angular starts, kept by log-likelihood. No truth is used.
- **Arms.** All arms share W: same seed, same fit, and the report checks max |ΔW| = 0.
  - **fiedler** (control): PARAS's Fiedler-rank positions.
  - **em_rank** (primary): EM's order (MAP cell, ties by posterior mean) at even spacing, `latent_positions(n, R)[rank]`.
  - **em_map:** each node at its MAP cell, u = a/(R − 1).
  - **em_jitter** (new): the MAP cells are kept and the crowding removed. The m nodes in cell a, ordered by posterior mean,
    are spread evenly across the cell in PARAS's pixel-centre convention: x = a − ½ + (j + ½)/m, clamped to [0, R − 1]
    as generation positions are, and u = x/(R − 1). This keeps each node's cell, and the nodes in a cell are spread
    across it the way generated nodes are.
- **Data.** Five datasets (sbm5, ring, smooth_decay and powerlaw at n 300, and DD) × seeds 5–9 × 4 arms, which makes 100
  runs.
  - **DD:** a fresh split per seed. The 1,178 graphs of the midway DD split are pooled, shuffled by the seed, and cut
    824 / 118 / 236 as before.
  - **Synthetic families:** fresh draws per seed, 64 / 8 / 16 graphs of n 300 at average degree 10 from `confirm.py`'s
    sampler (graphdiff's split sampler), the sizes of graphdiff's split.
  - Every split's generator seeds (draw, shuffle and relabel) are recorded in `results/final_h3/splits_manifest.json`
    and copied into the report's results file. The split pickles are gitignored and rebuilt exactly by
    `final_h3_splits.py`.
- **Amendment against the midway run: every graph is relabelled by its own random permutation.**
  - *Why.* The stored splits keep node i at its true position (synthetic) or its chain index (DD). PARAS's `degree_rank`
    breaks ties by label, so EM's degree start could read the true order (this is the 11-01 leak, here on the PARAS side).
  - *How often (the leak counts, recorded here).* In the midway run, em_rank kept the degree start on **131/320 sbm5**,
    **52/320 ring** and **56/4120 DD** training graphs (and 7/320 powerlaw, 0/320 smooth_decay).
  - *Check that it is gone.* The report gives, per dataset and arm, how many training graphs keep the degree start in the
    new run, next to the midway counts.
  - *The fix.* Relabelling changes only node names, which PARAS's code does not depend on except through tie-breaks and
    numerics. After relabelling, the mean label gap along an edge is at the random level (0.34, against 0.17 on ring
    before).
  - The midway results are not changed. The final README notes this as a limitation of the midway H3 run.
- **Score.** As in the midway protocol: per dataset and seed,
  D = mean over the degree, clustering, orbit and spectral MMDs of log(max(MMD_arm, 10⁻³) / max(MMD_fiedler, 10⁻³)).
  Negative D favours the arm.
- **Intervals.** Paired t 95% over the 5 seeds per dataset, and pooled over all 25 dataset × seed pairs, with sign counts.
- **Decision rules (Noah's).**
  - **The even-spaced EM order wins** if the pooled D interval (em_rank against fiedler, 25 runs) lies below zero and no
    dataset's interval lies above zero.
  - **Crowding is supported** if jittered MAP's pooled D interval against fiedler lies below zero, while plain MAP's does
    not.
- **Reported without verdict:** per-statistic ratios, raw MMDs, max |ΔW|, start picks, placement log-likelihoods, and the
  cells each arm uses.
- **Independence.** Every seed has its own data split on every dataset (fresh synthetic draws, fresh DD split), so the
  25 runs no longer share a split. DD's splits are reshuffles of one pool of 1,178 graphs, so they overlap in graphs.

## Item 5. Pipeline figure (no test)

Script: `figure_pipeline.py`.

- **Data.** One ring graph with n = 100 and average degree 10, from a small ring split built for the figure
  (64 train / 16 test graphs of n 100, relabelled).
- **PARAS run.** One run (`final_h3_paras.py`, arm em_rank, seed 0, about 5 GPU-minutes) trains PARAS on that split, so
  the generated graph comes from the pipeline the figure shows.
- **Panels.**
  - *Left:* the observed graph in a random layout, with uncoloured nodes, since its positions are unknown.
  - *Middle:* nodes on a circle by their soft-EM position under PARAS's fitted W (the pipeline's own E step), coloured by
    true position with a cyclic colour map. Beside it, the same graph on a circle by Fiedler rank, which shows the fold:
    each colour appears on both sides.
  - *Right:* one graph generated by PARAS.
- **Annotation.** A marker where position inference enters the pipeline, replacing the Fiedler ordering for the
  denoiser's training positions.
- **Outputs.**
  - `writeup/figures/pipeline.pdf`: vector, NeurIPS column width (5.5 in), with text at 8 pt as in the midway figures.
  - `writeup/figures/pipeline.png`: 16:9 for slides.
- **Fallback.** If the fitted W at n 100 is too poor for a readable middle panel, the middle panel uses the true W, and
  the caption says so.

---

## Decisions taken at approval (2026-12-06)

1. **Item 4 splits:** fresh synthetic draws per seed (5–9) and a fresh DD split per seed, with generator seeds recorded.
2. **Item 4 relabelling:** amended as above, with the midway leak counts recorded and the new degree-start counts per arm
   reported. The midway results are not touched.
3. **Item 1:** the training worst cut is the independent 256-start ascent, and "falls" means the paired interval of after −
   before lies below zero. Noise fitting is supported only if that holds and the held-out error interval lies above zero.
   Both conditions are reported separately for every setting.
4. **Seeds:** 5–9 for items 1–3. The midway seed 0–2 results stay unchanged, and where an item reruns a midway
   comparison, the new numbers are shown next to the midway ones.
5. **Item 2:** the `confirm.py` protocol is stated explicitly, with the 20/20 agreement check. The split reported is
   (a) soft vs. hard EM, both with selection, and (b) soft EM with selection vs. soft EM from Fiedler. There is no new
   decision rule.

## Runtime estimates

These come from the smoke tests (7 jobs in parallel on the 128-core box) and the midway H3 run's logs.

| Item | Jobs | Per job | Wall |
|---|---|---|---|
| 1. Held-out refinement | 36 settings × 5 seeds × 10 graphs | 40 s (n 100, 300) to 130 s (n 1000) | ~10 min at 12 parallel |
| 2. Hard EM | 2 families × 50 graphs | ~5 s | < 1 min |
| 3. Grid sensitivity | 4 families × 5 M × 50 graphs | 15 s (M 16) to 65 s (M 256) | ~3 min |
| 4. H3 (GPU) | 100 PARAS runs | ~5 min (synthetic), ~16 min (DD) | ~2–2.5 h, 3 runs per GPU on 2 GPUs |
| 5. Figure | 1 PARAS run + plotting | ~5 GPU-min | ~1 h including layout work |

At launch, items 1–3 finish within about 20 minutes and item 4 within about 2.5 hours. The README results section and
the decision table follow once item 4's report is in.

## Final deliverables

- `results/final_*.json`, `results/final_h3/`, and logs.
- A README section "Final-report experiments" (new; nothing above it changes).
- One table of every decision-rule outcome:
  - item 1: 36 settings;
  - item 2: H1 on sbm5 and ring;
  - item 4: H3 primary and crowding.

  Item 3 is listed as descriptive.
