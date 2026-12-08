# H3 rerun with 20 fresh seeds (fixed 2026-12-07, committed before the run)

**Why.** Item 4 of `PROTOCOL_final.md` (H3 confirmatory, seeds 5–9) gave pooled D −0.27 [−0.62, +0.08] for em_rank
against fiedler: 14/25 dataset × seed pairs favoured EM, and the interval crossed zero, so H3 was not supported. Its
intervals have 4 dof per dataset and 24 pooled. This rerun asks the same question with four times as many seeds.
It was decided after item 4's result was known. That is disclosed here, and item 4's result stands as the confirmatory one.

**What is the same as item 4** (`PROTOCOL_final.md`, item 4). Same scripts, data generation, PARAS commit (e9b9eab, used
as a library and unchanged), settings, E step, relabelling, score and H3 rule. Nothing is tuned.
- Settings: graphon arm, 2 layers, 6000 steps, mode `global`, T 30, R 64, κ 4, per-graph density draw, MomentNet,
  `ORDER=fiedler`.
- Data: five datasets (sbm5, ring, smooth_decay and powerlaw at n 300, and DD).
  - Synthetic: fresh draws per seed, 64 / 8 / 16 graphs.
  - DD: the 1,178 midway graphs reshuffled per seed and cut 824 / 118 / 236.
  - Every graph is relabelled by its own random permutation.
- Score: per dataset and seed, D = mean over the degree, clustering, orbit and spectral MMDs of
  log(max(MMD_em_rank, 10⁻³) / max(MMD_fiedler, 10⁻³)). Negative favours em_rank.

**What changes.**
- **Seeds 10–29** (20 per dataset, 100 runs per arm). No earlier run in this repo, the archive or PARAS's results used
  these seeds (checked before writing this file).
- **Two arms only: fiedler (control) and em_rank (primary).** em_map and em_jitter are dropped. That makes 5 × 20 × 2 =
  200 runs.
- **Output folder `results/final_h3_more/`.** `final_h3_splits.py` and `final_h3_paras.py` gained one line each: the
  output folder is read from `H3_DIR`, default `results/final_h3`, so item 4 is unchanged and rebuilds as before.
  Item 4's results are only read.
- **Report `src/final_h3_more_report.py`**, written now. It executes `final_h3_report.py`'s functions unchanged and
  points them at the new folder.

**Analysis (fixed now).**
- **Primary: seeds 10–29 alone.** Per dataset, a paired 95% t interval over 20 seeds (19 dof); pooled over the 100
  dataset × seed pairs (99 dof), with sign counts.
  - **Rule (item 4's H3 rule):** the even-spaced EM order wins if the pooled interval lies below zero and no dataset's
    interval lies above zero.
- **Secondary: seeds 5–29.** Item 4's 25 pairs together with the 100 new ones (125 pairs), same score and rule.
- **Also reported:** per-statistic log ratios, mean MMDs per arm, max |ΔW| between the arms (should be 0), EM start picks
  and degree-start counts.

**Run.** `./h3_more_run.sh splits` (CPU), then `./h3_more_run.sh gpu`, then `./h3_more_run.sh report`.
- 3 runs per GPU on GPUs 0 and 1, DD first.
- Estimated about 4–5 hours wall, from item 4's ~5 min per synthetic run and ~16 min per DD run.
- A run that crashes for a reason outside the method (e.g. out of GPU memory) is rerun unchanged and listed in the README.
- No smoke runs: the scripts are item 4's, plus the output-folder line.

**Unrelated to this rerun.** The exploratory GRAN test (`src/exploratory_gran.py`, README) used item 4's splits for
seeds 5–7 and nothing from seeds 10–29.
