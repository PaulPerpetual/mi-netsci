"""Robustness check: do the Horta et al. (2021)-style pruning curves depend on how the network was trained?
MNIST, MLP 128-128, seed 0. From the repo root:
    python results_mnist_seeds/code/pruning_training_check.py            # all configs
    python results_mnist_seeds/code/pruning_training_check.py sgd_10ep   # one config
    python results_mnist_seeds/code/pruning_training_check.py --method spearman   # Spearman graph (keys get "_spearman")
Output: results_mnist_seeds/pruning_training_check.json (configs run are merged into it)

Per config: train, build the co-activation graph (Pearson by default, tau = 0.3, as in run_main.py), then prune one neuron
at a time by strength or PageRank, highest or lowest first, recomputing the centrality after every removal
(same procedure as centrality_pruning() in run_main.py), up to 30 % of the graph's neurons. Neurons are removed
by zeroing their output. Random baseline: mean of 10 random removal orders on the same grid.
Same seed = same initial weights and data order across configs; only the training settings differ.
"""
import argparse, json, os, sys, warnings
import numpy as np, networkx as nx
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from src.model import load_data, forward, accuracy
from src.graphs import coactivation_graph

warnings.filterwarnings("ignore", category=ConvergenceWarning)   # 10-epoch runs stop before convergence on purpose
OUT = os.path.join(ROOT, "results_mnist_seeds", "pruning_training_check.json")
SEED, TAU, MAX_FRAC = 0, 0.3, 0.3
SGD = dict(solver="sgd", momentum=0.9, nesterovs_momentum=True, learning_rate_init=0.01)
CONFIGS = {   # sklearn defaults otherwise: batch 200, L2 alpha 1e-4, stop when loss stalls (max 300 epochs)
    "adam_default": dict(label="Adam, lr 0.001, default stop (~43 ep.)", solver="adam", max_iter=300),
    "adam_10ep": dict(label="Adam, lr 0.001, 10 ep.", solver="adam", max_iter=10),
    "adam_lr002_10ep": dict(label="Adam, lr 0.002, 10 ep., batch 200", solver="adam", learning_rate_init=0.002, max_iter=10),
    "adam_lr002_10ep_b32": dict(label="Adam, lr 0.002, 10 ep., batch 32", solver="adam", learning_rate_init=0.002,
                                max_iter=10, batch_size=32),
    "sgd_10ep": dict(label="SGD + momentum, lr 0.01, 10 ep.", max_iter=10, **SGD),
}


def centrality_pruning(G, params, X, y, measure, lowest_first=False, max_frac=MAX_FRAC):
    H = G.copy(); n = G.number_of_nodes(); sign = 1 if lowest_first else -1
    removed, acc = [], [accuracy(params, X, y)]
    for _ in range(int(max_frac * n)):
        score = dict(H.degree(weight="weight")) if measure == "strength" else nx.pagerank(H, weight="weight")
        v = min(score, key=lambda u: (sign * score[u], u))
        H.remove_node(v); removed.append(v)
        acc.append(accuracy(params, X, y, removed))
    return np.arange(len(acc)) / n, np.array(acc)


Xtr, Xte, ytr, yte, _ = load_data("mnist", SEED)
out = json.load(open(OUT)) if os.path.exists(OUT) else {}
ap = argparse.ArgumentParser()
ap.add_argument("configs", nargs="*", default=list(CONFIGS))
ap.add_argument("--method", default="pearson", choices=["pearson", "spearman"])
args = ap.parse_args()
for key in args.configs:
    cfg = dict(CONFIGS[key]); label = cfg.pop("label")
    clf = MLPClassifier(hidden_layer_sizes=(128, 128), activation="relu", random_state=SEED, **cfg).fit(Xtr, ytr)
    P = (clf.coefs_, clf.intercepts_)
    G = coactivation_graph(forward(P, Xte)[0], TAU, method=args.method)
    res = {"label": label, "method": args.method, "epochs": int(clf.n_iter_), "acc": accuracy(P, Xte, yte), "nodes": G.number_of_nodes()}
    for m in ["strength", "pagerank"]:
        for d, low in [("high", False), ("low", True)]:
            f, a = centrality_pruning(G, P, Xte, yte, m, low)
            res[f"{m}_{d}"] = a.tolist()
    rng = np.random.default_rng(SEED); nodes = list(G.nodes())
    res["random"] = np.array([[accuracy(P, Xte, yte, o[:k]) for k in range(len(f))]
                              for o in (rng.permutation(nodes) for _ in range(10))]).mean(0).tolist()
    res["fractions"] = f.tolist()
    out[key if args.method == "pearson" else f"{key}_{args.method}"] = res
    print(key, "epochs", res["epochs"], "acc", round(res["acc"], 4), flush=True)
    json.dump(out, open(OUT, "w"), indent=1)
