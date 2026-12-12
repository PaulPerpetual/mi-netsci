"""Figure for cnn_pruning_check.json. Rows: model x graph variant; columns: strength / PageRank.
An "x" marks each step at which an output neuron (a class) was removed. Dotted lines: layer-matched random
baselines (random nodes with the same sequence of conv / dense / output as the centrality order).
From the repo root:  python results_mnist_seeds/code/agg_cnn_pruning.py [seed]
Output: results_mnist_seeds/figures/cnn_pruning_check_seed<k>.png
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
VARIANTS = {"with_outputs": "graph incl. output neurons (as Horta et al.)", "hidden_only": "hidden neurons only (as ours)"}
rows = [(ds, v) for ds in ["mnist", "fashion"] if f"{ds}_seed{seed}" in d for v in VARIANTS]
COL = {"high": "#257de0", "low": "#f47230"}

fig, axes = plt.subplots(len(rows), 2, figsize=(10, 2.7 * len(rows) + 0.6), sharex=True, sharey=True, squeeze=False)
for i, (ds, v) in enumerate(rows):
    r = d[f"{ds}_seed{seed}"]["graphs"][v]
    f = np.array(r["fractions"]) * 100
    for j, (m, mname) in enumerate([("strength", "strength (weighted degree)"), ("pagerank", "PageRank")]):
        ax = axes[i, j]
        for dirn, lab in [("high", "highest centrality first"), ("low", "lowest centrality first")]:
            acc = np.array(r[f"{m}_{dirn}"]) * 100
            ax.plot(f, acc, lw=1.8, color=COL[dirn], label=lab)
            out_steps = [k + 1 for k, kind in enumerate(r[f"{m}_{dirn}_removed_kind"]) if kind == "output"]
            if out_steps:
                ax.plot(f[out_steps], acc[out_steps], "x", ms=6, mew=1.6, color=COL[dirn])
            if f"{m}_{dirn}_matched_random" in r:
                ax.plot(f, np.array(r[f"{m}_{dirn}_matched_random"]) * 100, lw=1.3, ls=":", color=COL[dirn],
                        label=f"random, same layer mix as {dirn}est-first")
        ax.plot(f, np.array(r["random"]) * 100, lw=1.3, ls="--", color="grey", label="random order (mean of 10)")
        ax.set_ylim(0, 100)
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(f"{NAMES[ds]}, {VARIANTS[v]}\npruning by {mname} ({r['nodes']} nodes)", fontsize=8.5, loc="left")
        if i == len(rows) - 1:
            ax.set_xlabel("% of graph nodes removed", fontsize=9)
        if j == 0:
            ax.set_ylabel("test accuracy (%)", fontsize=9)
axes[0, 1].plot([], [], "x", color="#555555", label="an output neuron (class) removed")
axes[0, 1].legend(frameon=False, fontsize=7.5, loc="lower left")
fig.suptitle(f"Small CNNs (Adam, lr 0.002, 10 epochs, batch 32), Horta et al.'s pruning procedure, seed {seed}",
             fontsize=10)
fig.tight_layout()
path = os.path.join(ROOT, "results_mnist_seeds", "figures", f"cnn_pruning_check_seed{seed}.png")
fig.savefig(path, dpi=200)
print("saved", path)
