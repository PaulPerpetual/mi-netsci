"""Does the architecture explain why Horta et al.'s (2021) pruning curves collapse and ours do not?
Small CNNs in the style of their MNIST models, pruned with their procedure, with and without the output neurons
in the co-activation graph. From the repo root:
    python results_mnist_seeds/code/cnn_pruning_check.py                 # mnist and fashion, seed 0
    python results_mnist_seeds/code/cnn_pruning_check.py --data mnist --seed 1
Output: results_mnist_seeds/cnn_pruning_check.json (runs are merged into it, key "<data>_seed<k>")

Models (Sec. 4.1.1 of the paper gives only the layer types; widths are our choice):
  mnist (handwritten): conv32 -> pool -> conv64 -> pool -> dense128 -> dense64 -> output10  (2 conv + 3 dense)
  fashion:             conv32 -> pool -> conv64 -> pool -> conv64 -> dense128 -> output10   (3 conv + 2 dense)
  3x3 kernels, padding 1, ReLU, 2x2 max pooling, softmax output.
Training as in the paper: Adam, lr 0.002, 10 epochs. Batch size is not reported; we use 32 (the Keras default).
Graph as in the paper: one node per conv filter (its post-ReLU map averaged over positions), per dense unit, and per
output neuron (softmax probability); Spearman correlation on the test set, threshold 0.3, positive edges only.
Pruning as in the paper: remove the highest (or lowest) strength / PageRank node from the network and the graph,
recompute, repeat, up to 31 % of the graph's nodes. "Remove" = the neuron's output is set to 0; for an output neuron
the softmax probability is set to 0, so that class can no longer be predicted.
Two graphs per model: "with_outputs" (hidden + output nodes, as in the paper) and "hidden_only" (as in our study).
Baselines: random removal order over the same nodes (mean of 10 orders), and a layer-matched random order for each
centrality order: at every step a random node of the same kind (conv / dense / output) as the one the centrality
order removed (mean of 5 orders). It tests whether centrality matters beyond the layer type of the nodes it picks.
Trained models are saved to results_mnist_seeds/cnn_models/.
Runs on the Apple GPU (MPS) when available; GPU results are not bit-for-bit reproducible.
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from common import centrality_removal_order, load_json, save_json  # noqa: E402

from src.graphs import coactivation_graph  # noqa: E402

OUT = os.path.join(ROOT, "results_mnist_seeds", "cnn_pruning_check.json")
ARCH = {"mnist": dict(convs=[(32, True), (64, True)], dense=[128, 64]),
        "fashion": dict(convs=[(32, True), (64, True), (64, False)], dense=[128])}
TAU, MAX_FRAC, N_RANDOM, N_MATCHED = 0.3, 0.31, 10, 5
DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")   # Apple GPU if present


def load(name):
    from sklearn.datasets import fetch_openml
    X, y = fetch_openml("mnist_784" if name == "mnist" else "Fashion-MNIST", version=1,
                        return_X_y=True, as_frame=False)
    X = (X / 255.0).astype(np.float32).reshape(-1, 1, 28, 28)
    y = y.astype(int)
    return (torch.from_numpy(X[:60000]).to(DEV), torch.from_numpy(y[:60000]).to(DEV),
            torch.from_numpy(X[60000:]).to(DEV), y[60000:])


class CNN(nn.Module):
    def __init__(self, convs, dense):
        super().__init__()
        chans = [1] + [c for c, _ in convs]
        self.convs = nn.ModuleList(nn.Conv2d(a, b, 3, padding=1) for a, b in zip(chans[:-1], chans[1:]))
        self.pool = [p for _, p in convs]
        side = 28 // 2 ** sum(self.pool)
        sizes = [chans[-1] * side * side] + dense
        self.dense = nn.ModuleList(nn.Linear(a, b) for a, b in zip(sizes[:-1], sizes[1:]))
        self.out = nn.Linear(sizes[-1], 10)
        self.layer_sizes = [c for c, _ in convs] + dense + [10]
        self.layer_kind = ["conv"] * len(convs) + ["dense"] * len(dense) + ["output"]

    def forward(self, x, masks=None, record=False):
        """masks: list (one per layer) of 0/1 float tensors, or None. Returns logits/probs and, if record,
        the per-node activation values (conv maps averaged over positions)."""
        acts, L = [], 0
        h = x
        for conv, pool in zip(self.convs, self.pool):
            h = F.relu(conv(h))
            if masks is not None:
                h = h * masks[L].view(1, -1, 1, 1)
            if record:
                acts.append(h.mean((2, 3)))
            if pool:
                h = F.max_pool2d(h, 2)
            L += 1
        h = h.flatten(1)
        for lin in self.dense:
            h = F.relu(lin(h))
            if masks is not None:
                h = h * masks[L]
            if record:
                acts.append(h)
            L += 1
        p = F.softmax(self.out(h), 1)
        if masks is not None:
            p = p * masks[L]
        if record:
            acts.append(p)
        return p, (torch.cat(acts, 1) if record else None)


def train(model, Xtr, ytr, seed, epochs=10, batch=32, lr=0.002):
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(Xtr), generator=g)
        for i in range(0, len(Xtr), batch):
            idx = perm[i:i + batch].to(DEV)
            p, _ = model(Xtr[idx])
            loss = F.nll_loss(torch.log(p + 1e-12), ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()


@torch.no_grad()
def predict(model, X, masks=None, record=False, chunk=2500):
    preds, acts = [], []
    for i in range(0, len(X), chunk):
        p, a = model(X[i:i + chunk], masks, record)
        preds.append(p.argmax(1).cpu().numpy())
        if record:
            acts.append(a.cpu().numpy())
    return np.concatenate(preds), (np.concatenate(acts) if record else None)


def make_masks(model, removed):
    offs = np.cumsum([0] + model.layer_sizes)
    masks = [torch.ones(n) for n in model.layer_sizes]
    for v in removed:
        L = int(np.searchsorted(offs, v, side="right") - 1)
        masks[L][v - offs[L]] = 0.0
    return [m.to(DEV) for m in masks]


def prune(G, acc_fn, measure, lowest_first, n_steps):
    """Accuracy after removing 0, 1, ..., n_steps nodes in centrality order (common.centrality_removal_order).
    Returns (accuracies, removed nodes in order)."""
    removed = centrality_removal_order(G, measure, lowest_first, n_steps)
    return [acc_fn(removed[:k]) for k in range(n_steps + 1)], removed


def layer_matched_random(G, kind, removed, steps, acc_fn, seed):
    """Same sequence of node kinds as `removed`, random nodes within each kind; mean curve of N_MATCHED orders."""
    rng_m = np.random.default_rng(1000 + seed)
    curves = []
    for _ in range(N_MATCHED):
        pools = {k: list(rng_m.permutation([v for v in G if kind[v] == k])) for k in ["conv", "dense", "output"]}
        order = [int(pools[str(kind[v])].pop()) for v in removed]
        curves.append([acc_fn(order[:k]) for k in range(steps + 1)])
    return np.mean(curves, 0).tolist()


def prune_graph(A, kind, acc_fn, seed):
    """Graph on activations A, then all pruning curves and baselines for it."""
    G = coactivation_graph(A, TAU, method="spearman")
    n = G.number_of_nodes()
    steps = int(MAX_FRAC * n)
    r = {"nodes": n, "edges": G.number_of_edges(),
         "nodes_by_kind": {k: int(sum(kind[v] == k for v in G)) for k in ["conv", "dense", "output"]},
         "fractions": (np.arange(steps + 1) / n).tolist()}
    for m in ["strength", "pagerank"]:
        for d, low in [("high", False), ("low", True)]:
            acc, removed = prune(G, acc_fn, m, low, steps)
            r[f"{m}_{d}"] = acc
            r[f"{m}_{d}_removed_kind"] = [str(kind[v]) for v in removed]
            r[f"{m}_{d}_matched_random"] = layer_matched_random(G, kind, removed, steps, acc_fn, seed)
    rng = np.random.default_rng(seed)
    nodes = list(G.nodes())
    r["random"] = np.mean([[acc_fn(list(o[:k])) for k in range(steps + 1)]
                           for o in (rng.permutation(nodes) for _ in range(N_RANDOM))], 0).tolist()
    return r


def run_model(name, seed):
    t0 = time.time()
    Xtr, ytr, Xte, yte = load(name)
    torch.manual_seed(seed)
    model = CNN(**ARCH[name]).to(DEV)
    train(model, Xtr, ytr, seed)
    os.makedirs(os.path.join(ROOT, "results_mnist_seeds", "cnn_models"), exist_ok=True)
    torch.save(model.state_dict(), os.path.join(ROOT, "results_mnist_seeds", "cnn_models", f"{name}_seed{seed}.pt"))
    pred, acts = predict(model, Xte, record=True)
    base_acc = float((pred == yte).mean())
    kind = np.repeat(model.layer_kind, model.layer_sizes)

    def acc_fn(removed):
        return float((predict(model, Xte, make_masks(model, removed))[0] == yte).mean())

    print(f"{name} seed {seed}: test acc {base_acc:.4f}, trained in {time.time() - t0:.0f}s", flush=True)

    res = {"layers": dict(zip([f"{k}{i}" for i, k in enumerate(model.layer_kind)], model.layer_sizes)),
           "test_acc": base_acc, "graphs": {}}
    n_hidden = sum(model.layer_sizes[:-1])
    for variant, A in [("with_outputs", acts), ("hidden_only", acts[:, :n_hidden])]:
        r = prune_graph(A, kind, acc_fn, seed)
        res["graphs"][variant] = r
        print(f"  {variant}: {r['nodes']} nodes, {r['edges']} edges, {time.time() - t0:.0f}s", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", default=["mnist", "fashion"])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = load_json(OUT) if os.path.exists(OUT) else {}
    for name in args.data:
        out[f"{name}_seed{args.seed}"] = run_model(name, args.seed)
        save_json(out, OUT)
    print("saved", OUT)


if __name__ == "__main__":
    main()
