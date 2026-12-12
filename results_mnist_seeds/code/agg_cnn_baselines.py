"""Figure: CNN pruning curves (hidden neurons only) against three baselines: random, layer-matched random and
activity-matched random. Rows: model; columns: strength / PageRank.
From the repo root:  python results_mnist_seeds/code/agg_cnn_baselines.py [seed]
Output: results_mnist_seeds/figures/cnn_pruning_baselines_seed<k>.png
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from common import load_json  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
d = load_json(os.path.join(ROOT, "results_mnist_seeds", "cnn_pruning_check.json"))
NAMES = {"mnist": "Handwritten CNN", "fashion": "Fashion CNN"}
COL = {"high": "#257de0", "low": "#f47230"}
rows = [ds for ds in ["mnist", "fashion"] if f"{ds}_seed{seed}" in d]

fig, axes = plt.subplots(len(rows), 2, figsize=(10, 3.3 * len(rows) + 0.7), sharex=True, sharey=True, squeeze=False)
for i, ds in enumerate(rows):
    r = d[f"{ds}_seed{seed}"]["graphs"]["hidden_only"]
    f = np.array(r["fractions"]) * 100
    for j, (m, mname) in enumerate([("strength", "strength (weighted degree)"), ("pagerank", "PageRank")]):
        ax = axes[i, j]
        for dirn, word in [("high", "highest"), ("low", "lowest")]:
            ax.plot(f, np.array(r[f"{m}_{dirn}"]) * 100, lw=2, color=COL[dirn], label=f"{word} centrality first")
            ax.plot(f, np.array(r[f"{m}_{dirn}_matched_random"]) * 100, lw=1.2, ls=":", color=COL[dirn],
                    label="  random, same layer types")
            if f"{m}_{dirn}_activity_matched" in r:
                ax.plot(f, np.array(r[f"{m}_{dirn}_activity_matched"]) * 100, lw=1.2, ls="-.", color=COL[dirn],
                        label="  random, same layer and similar activity")
        ax.plot(f, np.array(r["random"]) * 100, lw=1.2, ls="--", color="grey", label="random order")
        ax.set_ylim(0, 100)
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(f"{NAMES[ds]}, hidden neurons only\npruning by {mname} ({r['nodes']} nodes)", fontsize=8.5, loc="left")
        if i == len(rows) - 1:
            ax.set_xlabel("% of graph nodes removed", fontsize=9)
        if j == 0:
            ax.set_ylabel("test accuracy (%)", fontsize=9)
axes[0, 1].legend(frameon=False, fontsize=7.5, loc="lower left")
fig.suptitle(f"Small CNNs, Horta et al.'s pruning procedure vs three random baselines, seed {seed}", fontsize=10)
fig.tight_layout()
path = os.path.join(ROOT, "results_mnist_seeds", "figures", f"cnn_pruning_baselines_seed{seed}.png")
fig.savefig(path, dpi=200)
print("saved", path)
