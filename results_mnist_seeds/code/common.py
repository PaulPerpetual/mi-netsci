"""Helpers shared by the per-seed checks and the aggregation scripts in this folder.

The scripts import it as `common` (Python puts a script's own folder on sys.path). It does not import torch, so the
MLP scripts stay torch-free.
"""

import glob
import json
from collections.abc import Callable, Iterable, Sequence

import networkx as nx
import numpy as np
from numpy.typing import NDArray

Params = tuple[Sequence[NDArray[np.float64]], Sequence[NDArray[np.float64]]]   # (weights, biases) per layer

# colours of the report figures
BG, INK, GREY, LIGHT, RED = "#F5F4F0", "#111111", "#7A7A7A", "#BDBDBA", "#D7261E"


# ------------------------------------------------------------------ forward pass with zero or mean ablation
def ablated_forward(params: Params, X: NDArray[np.float64], ablate: Iterable[int] = (), mode: str = "zero",
                    means: NDArray[np.float64] | None = None) -> NDArray[np.float64]:
    """Logits of the MLP with some hidden neurons ablated.

    Parameters
    ----------
    params : (weights, biases), as returned by src.model.train_mlp
    X : ndarray of shape (n_samples, n_inputs)
    ablate : global hidden-neuron indices (layer 1 first, then layer 2, ...)
    mode : "zero" sets an ablated neuron's output to 0, "mean" to its entry in `means`
    means : ndarray of shape (n_hidden,), each neuron's mean activation (needed for mode="mean")

    Returns
    -------
    logits : ndarray of shape (n_samples, n_classes)
    """
    W, b = params
    idx = np.asarray(sorted(int(i) for i in ablate), int)
    h, off = X, 0
    for i, (w, bb) in enumerate(zip(W, b)):
        z = h @ w + bb
        if i == len(W) - 1:
            return z
        h = np.maximum(z, 0)
        n = h.shape[1]
        m = idx[(idx >= off) & (idx < off + n)]
        if len(m) and mode == "zero":
            h[:, m - off] = 0.0
        elif len(m):
            assert means is not None, 'mode="mean" needs means'
            h[:, m - off] = means[m]
        off += n
    raise ValueError("params has no layers")


def ablated_accuracy(params: Params, X: NDArray[np.float64], y: NDArray[np.int_], ablate: Iterable[int] = (),
                     mode: str = "zero", means: NDArray[np.float64] | None = None) -> float:
    return float((ablated_forward(params, X, ablate, mode, means).argmax(1) == y).mean())


def make_drop_fn(params: Params, X: NDArray[np.float64], y: NDArray[np.int_], means: NDArray[np.float64] | None,
                 mode: str = "mean", n_classes: int = 10) -> tuple[float, Callable[..., tuple[float, float]]]:
    """Accuracy without ablation, and drops(ablate, mode=mode) -> (drop in overall accuracy, largest drop in the
    accuracy on a single class), both relative to the unablated network."""
    base_acc = float((ablated_forward(params, X, mode=mode, means=means).argmax(1) == y).mean())
    base_per_class = np.array([(ablated_forward(params, X[y == d], mode=mode, means=means).argmax(1) == d).mean()
                               for d in range(n_classes)])

    def drops(ablate: Iterable[int], mode: str = mode) -> tuple[float, float]:
        pred = ablated_forward(params, X, ablate, mode, means).argmax(1)
        per_class = np.array([(pred[y == d] == d).mean() for d in range(n_classes)])
        return base_acc - (pred == y).mean(), (base_per_class - per_class).max()

    return base_acc, drops


def weight_strength(W: Sequence[NDArray[np.float64]]) -> NDArray[np.float64]:
    """Strength of each hidden neuron in the weight graph of a 2-hidden-layer MLP: sum of |w| in and out."""
    return np.concatenate([np.abs(W[0]).sum(0) + np.abs(W[1]).sum(1), np.abs(W[1]).sum(0) + np.abs(W[2]).sum(1)])


# ------------------------------------------------------------------ pruning order (Horta et al. 2021)
def centrality_removal_order(G: nx.Graph, measure: str, lowest_first: bool, n_steps: int) -> list[int]:
    """Remove the node with the highest (or lowest) strength or PageRank, recompute, repeat n_steps times.
    Ties go to the smaller node id. Returns the removed nodes in order."""
    H = G.copy()
    sign = 1 if lowest_first else -1
    removed = []
    for _ in range(n_steps):
        score = dict(H.degree(weight="weight")) if measure == "strength" else nx.pagerank(H, weight="weight")
        v = min(score, key=lambda u: (sign * score[u], u))
        H.remove_node(v)
        removed.append(int(v))
    return removed


# ------------------------------------------------------------------ aggregation
def seed_of(path: str) -> int:
    """Seed number of a path .../per_seed/seedN/<file>."""
    return int(path.split("seed")[-1].split("/")[0])


def load_seed_runs(filename: str, results: str = "results_mnist_seeds") -> list[dict]:
    """All per_seed/seedN/<filename> files under `results`, loaded, in order of N."""
    runs = []
    for path in sorted(glob.glob(f"{results}/per_seed/seed*/{filename}"), key=seed_of):
        with open(path) as fh:
            runs.append(json.load(fh))
    return runs


def load_json(path: str) -> dict:
    with open(path) as fh:
        return json.load(fh)


def save_json(obj: object, path: str) -> None:
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=1)


def apply_report_style() -> None:
    """Matplotlib settings of the report figures (Inter or Helvetica if installed)."""
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm

    font = next((f for f in ["Inter", "Helvetica Neue", "Helvetica", "Arial"]
                 if any(e.name == f for e in fm.fontManager.ttflist)), "DejaVu Sans")
    plt.rcParams.update({"font.family": font, "font.size": 11, "axes.edgecolor": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK, "figure.facecolor": BG, "axes.facecolor": BG,
                         "savefig.facecolor": BG, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": 0.8})
