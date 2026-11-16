"""Figure for the downstream test (README, "Downstream test"; MODE=global run): per dataset and pooled, D = mean log MMD
ratio against the Fiedler arm, mean over seeds with paired t 95% intervals, for em_map (primary) and em_rank (secondary).
Reads results/downstream/ through downstream_report.py's loaders; writes writeup/figures/downstream.pdf and .png.
  python3 figure_downstream.py
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import downstream_report as dr

NAMES = {"gph_sbm5_n300": "five-block", "gph_ring_n300": "ring", "gph_smooth_decay_n300": "smooth",
         "gph_powerlaw_n300": "power law", "dd": "DD"}
ARMS = [("em_map", "MAP cells (primary)", "#2a6fdb"), ("em_rank", "EM order (secondary)", "#d9822b")]
K = 0.54   # the 5.5 in version printed at 0.54 scale: marks are scaled by K so they print as they did

rows = {}
for arm, _, _ in ARMS:
    pooled, out = [], []
    for ds in dr.DATASETS:
        Ds = [dr.log_ratios(a, b).mean() for s in dr.SEEDS
              for a, b in [(dr.load(ds, arm, s)[0], dr.load(ds, "fiedler", s)[0])] if a is not None and b is not None]
        pooled += Ds
        out.append((dr.interval(Ds), Ds))
    out.append((dr.interval(pooled), pooled))
    rows[arm] = out

labels = [NAMES[d].replace("-", "-\n").replace(" ", "\n") for d in dr.DATASETS] + ["pooled"]
x = np.arange(len(labels))
plt.rcParams.update({"font.size": 8})
fig, ax = plt.subplots(figsize=(2.97, 1.46), layout="constrained")   # placed size: a 0.54\linewidth minipage
ax.axhline(0, color="#888888", lw=0.8 * K, zorder=0)
for k, (arm, lab, col) in enumerate(ARMS):
    off = (k - 0.5) * 0.28
    for i, ((m, lo, hi), Ds) in enumerate(rows[arm]):
        ax.plot([x[i] + off] * 2, [lo, hi], color=col, lw=2 * K, solid_capstyle="round")
        ax.plot(x[i] + off, m, "o", color=col, ms=7 * K, mec="white", mew=1.2 * K, label=lab if i == 0 else None)
        if i < len(dr.DATASETS):
            ax.plot(np.full(len(Ds), x[i] + off + 0.09), Ds, ".", color=col, ms=4 * K, alpha=0.5)
ax.axvline(len(dr.DATASETS) - 0.5, color="#cccccc", lw=0.8 * K)
ax.set_xticks(x, labels)
ax.set_ylabel("$D$ (< 0: EM better)", fontsize=8)
ax.tick_params(labelsize=8)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.grid(axis="y", color="#eeeeee", lw=0.6 * K)
ax.legend(fontsize=8, frameon=False, loc="lower center", bbox_to_anchor=(0.45, 0.97), ncol=2, handlelength=0.8, handletextpad=0.3,
          columnspacing=0.8, borderaxespad=0, borderpad=0.2)
for ext in ("pdf", "png"):
    fig.savefig(dr.ROOT / f"writeup/figures/downstream.{ext}", dpi=300)
for arm, _, _ in ARMS:
    print(arm, [f"{m:+.2f} [{lo:+.2f},{hi:+.2f}]" for (m, lo, hi), _ in rows[arm]])
