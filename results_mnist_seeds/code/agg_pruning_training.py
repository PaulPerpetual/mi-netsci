"""Figure for pruning_training_check.json: one column per training config, rows = strength / PageRank.
From the repo root:  python results_mnist_seeds/code/agg_pruning_training.py
Output: results_mnist_seeds/figures/pruning_training_check_mnist.png
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from common import load_json  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CONFIGS = ["adam_default", "adam_10ep", "adam_lr002_10ep", "adam_lr002_10ep_b32", "sgd_10ep"]
d = load_json(os.path.join(ROOT, "results_mnist_seeds", "pruning_training_check.json"))
order = [k for k in CONFIGS if k in d]

fig, axes = plt.subplots(2, len(order), figsize=(3.1 * len(order), 5.6), sharex=True, sharey=True)
axes = np.atleast_2d(axes).reshape(2, len(order))
for j, key in enumerate(order):
    r = d[key]
    f = np.array(r["fractions"]) * 100
    for i, (m, mname) in enumerate([("strength", "strength"), ("pagerank", "PageRank")]):
        ax = axes[i, j]
        ax.plot(f, np.array(r[f"{m}_high"]) * 100, lw=1.8, color="#257de0", label="highest centrality first")
        ax.plot(f, np.array(r[f"{m}_low"]) * 100, lw=1.8, color="#f47230", label="lowest centrality first")
        ax.plot(f, np.array(r["random"]) * 100, lw=1.3, ls="--", color="grey", label="random order (mean of 10)")
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylim(0, 100)
        if i == 0:
            ax.set_title(f"{r['label']}\n(test acc. {100 * r['acc']:.1f} %)", fontsize=8.5)
        if i == 1:
            ax.set_xlabel("% of graph neurons removed", fontsize=8.5)
        if j == 0:
            ax.set_ylabel(f"pruning by {mname}\ntest accuracy (%)", fontsize=8.5)
axes[0, 0].legend(frameon=False, fontsize=7.5, loc="lower left")
fig.suptitle("MNIST, MLP 128-128, seed 0: the same pruning procedure on networks trained with different settings",
             fontsize=10)
fig.tight_layout()
os.makedirs(os.path.join(ROOT, "results_mnist_seeds", "figures"), exist_ok=True)
fig.savefig(os.path.join(ROOT, "results_mnist_seeds", "figures", "pruning_training_check_mnist.png"), dpi=200)
print("saved results_mnist_seeds/figures/pruning_training_check_mnist.png")
