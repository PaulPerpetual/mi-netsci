"""How closely do strength (weighted degree) and PageRank rank the nodes of a co-activation graph?
On an undirected graph, PageRank without random jumps is exactly proportional to strength; with damping 0.85 it
should stay close. This backs critique point 4 on Horta et al. (2021) in docs/method-notes.md.
From the repo root:
    python results_mnist_seeds/code/strength_pagerank_agreement.py
Output: results_mnist_seeds/strength_pagerank_agreement.json (and a printed table)

Networks: MLP 128-128 on MNIST, seeds 0-2 (retrained, as in run_main.py); MLP 64-64 on 8x8 digits, seed 0; the two
saved CNNs from cnn_pruning_check.py (seed 0), with and without the output neurons in the graph.
Graphs: Pearson and Spearman, tau = 0.3, test set (as in run_main.py and the CNN test).
Per graph: Spearman rank correlation of PageRank with strength and with unweighted degree, and the overlap of the
top 20 % of nodes by strength and by PageRank.
"""
import importlib.util
import os
import sys
import warnings

import networkx as nx
import torch
from scipy.stats import spearmanr
from sklearn.exceptions import ConvergenceWarning

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
from common import save_json  # noqa: E402

from src.graphs import coactivation_graph  # noqa: E402
from src.model import forward, load_data, train_mlp  # noqa: E402

warnings.filterwarnings("ignore", category=ConvergenceWarning)
OUT = os.path.join(ROOT, "results_mnist_seeds", "strength_pagerank_agreement.json")
TAU, TOP_FRACTION = 0.3, 0.2
MLPS = [("mnist", (128, 128), [0, 1, 2]), ("digits", (64, 64), [0])]


def agreement(acts) -> dict:
    res = {}
    for method in ["pearson", "spearman"]:
        G = coactivation_graph(acts, TAU, method=method)
        nodes = list(G)
        s = dict(G.degree(weight="weight"))
        k = dict(G.degree())
        pr = nx.pagerank(G, weight="weight")

        def top(d: dict) -> set:
            return set(sorted(nodes, key=lambda v: (-d[v], v))[: int(TOP_FRACTION * len(nodes))])

        res[method] = {"nodes": len(nodes), "edges": G.number_of_edges(),
                       "rho_strength_pagerank": float(spearmanr([s[v] for v in nodes], [pr[v] for v in nodes])[0]),
                       "rho_degree_pagerank": float(spearmanr([k[v] for v in nodes], [pr[v] for v in nodes])[0]),
                       "top20_overlap": len(top(s) & top(pr)) / len(top(s))}
    return res


def main() -> None:
    out = {}
    for data, hidden, seeds in MLPS:
        for seed in seeds:
            Xtr, Xte, ytr, yte, _ = load_data(data, seed)
            acts = forward(train_mlp(Xtr, ytr, hidden, seed), Xte)[0]
            out[f"mlp_{data}_{hidden[0]}-{hidden[1]}_seed{seed}"] = agreement(acts)
            print("done", data, seed, flush=True)

    spec = importlib.util.spec_from_file_location("cpc", os.path.join(HERE, "cnn_pruning_check.py"))
    assert spec is not None and spec.loader is not None
    cpc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cpc)
    for name in ["mnist", "fashion"]:
        path = os.path.join(ROOT, "results_mnist_seeds", "cnn_models", f"{name}_seed0.pt")
        if not os.path.exists(path):
            continue
        _, _, Xte, _ = cpc.load(name)
        model = cpc.CNN(**cpc.ARCH[name]).to(cpc.DEV)
        model.load_state_dict(torch.load(path, map_location=cpc.DEV))   # saved on MPS; loads on any device
        model.eval()
        acts = cpc.predict(model, Xte, record=True)[1]
        n_hidden = sum(model.layer_sizes[:-1])
        out[f"cnn_{name}_seed0_hidden_only"] = agreement(acts[:, :n_hidden])
        out[f"cnn_{name}_seed0_with_outputs"] = agreement(acts)
        print("done cnn", name, flush=True)

    save_json(out, OUT)
    print(f"\n{'network':40s} {'graph':9s} {'nodes':>5s} {'rho(s,PR)':>9s} {'rho(k,PR)':>9s} {'top20':>6s}")
    for key, r in out.items():
        for method, v in r.items():
            print(f"{key:40s} {method:9s} {v['nodes']:5d} {v['rho_strength_pagerank']:9.3f} "
                  f"{v['rho_degree_pagerank']:9.3f} {v['top20_overlap']:6.2f}")
    print("saved", OUT)


if __name__ == "__main__":
    main()
