"""Does co-activation centrality add anything beyond how *active* a neuron is? Activity-matched baseline for the
CNN pruning test (cnn_pruning_check.py, which must have been run first: it saves the models and the curves).
From the repo root:
    python results_mnist_seeds/code/cnn_activity_baseline.py            # mnist and fashion, seed 0
    python results_mnist_seeds/code/cnn_activity_baseline.py --seed 1   # needs cnn_pruning_check.py --seed 1 first
Output: adds to results_mnist_seeds/cnn_pruning_check.json, per model, graph "hidden_only":
    "<measure>_<high|low>_activity_matched": accuracy curve (mean of 5 orders)
    "activity_vs_centrality": Spearman correlation of mean activation with strength / PageRank, per layer

Baseline: for every node the centrality order removes, remove instead a random node from the *same layer* whose mean
activation (over the test set, the values the graph is built from) is among the 5 closest to it; nodes are not reused.
If this baseline is as damaging as the centrality order, centrality only stands in for activity.
The centrality orders are recomputed from the saved model (same graph, same tie-breaking as in cnn_pruning_check.py).
"""
import argparse, importlib.util, json, os, sys
import numpy as np, networkx as nx, torch
from scipy.stats import spearmanr
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("cpc", os.path.join(HERE, "cnn_pruning_check.py"))
cpc = importlib.util.module_from_spec(spec); spec.loader.exec_module(cpc)

N_ORDERS, K_NEAREST = 5, 5
OUT = cpc.OUT


def centrality_order(G, measure, lowest_first, n_steps):
    """Same removal sequence as cnn_pruning_check.prune(), without evaluating accuracy."""
    H = G.copy(); sign = 1 if lowest_first else -1; removed = []
    for _ in range(n_steps):
        score = dict(H.degree(weight="weight")) if measure == "strength" else nx.pagerank(H, weight="weight")
        v = min(score, key=lambda u: (sign * score[u], u))
        H.remove_node(v); removed.append(int(v))
    return removed


def activity_matched(removed, nodes, layer_of, activity, rng):
    """Returns the matched order and how often a layer had no unused node left, in which case the nearest unused
    node by activity from any layer is taken instead."""
    used, order, fallbacks = set(), [], 0
    for v in removed:
        cand = [u for u in nodes if layer_of[u] == layer_of[v] and u != v and u not in used]
        cand.sort(key=lambda u: abs(activity[u] - activity[v]))
        if cand:
            u = int(rng.choice(cand[:K_NEAREST]))
        else:
            fallbacks += 1
            u = int(min((w for w in nodes if w != v and w not in used), key=lambda w: abs(activity[w] - activity[v])))
        used.add(u); order.append(u)
    return order, fallbacks


ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, nargs="+", default=[0])
seeds = ap.parse_args().seed
out = json.load(open(OUT))
for name in ["mnist", "fashion"]:
    for seed in seeds:
        key = f"{name}_seed{seed}"
        Xtr, ytr, Xte, yte = cpc.load(name)
        model = cpc.CNN(**cpc.ARCH[name]).to(cpc.DEV)
        model.load_state_dict(torch.load(os.path.join(cpc.ROOT, "results_mnist_seeds", "cnn_models", f"{key}.pt")))
        model.eval()
        pred, acts = cpc.predict(model, Xte, record=True)
        # tolerance 1e-3: GPU (MPS) evaluation is not bit-for-bit reproducible; one flipped test image = 1e-4
        assert abs(float((pred == yte).mean()) - out[key]["test_acc"]) < 1e-3, "saved model differs from the run"
        acc_fn = lambda removed: float((cpc.predict(model, Xte, cpc.make_masks(model, removed))[0] == yte).mean())
        n_hidden = sum(model.layer_sizes[:-1])
        layer_of = np.repeat(np.arange(len(model.layer_sizes)), model.layer_sizes)
        activity = acts.mean(0)
        G = cpc.coactivation_graph(acts[:, :n_hidden], cpc.TAU, method="spearman")
        r = out[key]["graphs"]["hidden_only"]
        steps = len(r["fractions"]) - 1; nodes = sorted(G.nodes())
        strength = dict(G.degree(weight="weight")); pr = nx.pagerank(G, weight="weight")
        r["activity_vs_centrality"] = {}
        for L in sorted(set(layer_of[nodes])):
            ns = [v for v in nodes if layer_of[v] == L]
            r["activity_vs_centrality"][f"layer{L}_{model.layer_kind[L]}"] = {
                "n": len(ns), "rho_strength": float(spearmanr([activity[v] for v in ns], [strength[v] for v in ns])[0]),
                "rho_pagerank": float(spearmanr([activity[v] for v in ns], [pr[v] for v in ns])[0])}
        for m in ["strength", "pagerank"]:
            for d, low in [("high", False), ("low", True)]:
                removed = centrality_order(G, m, low, steps)
                check = acc_fn(removed)
                assert abs(check - r[f"{m}_{d}"][-1]) < 1e-3, f"order differs from the run ({m}, {d})"
                rng = np.random.default_rng(2000 + seed)
                curves, fallbacks = [], 0
                for _ in range(N_ORDERS):
                    order, fb = activity_matched(removed, nodes, layer_of, activity, rng)
                    fallbacks += fb
                    curves.append([acc_fn(order[:k]) for k in range(steps + 1)])
                r[f"{m}_{d}_activity_matched"] = np.mean(curves, 0).tolist()
                r[f"{m}_{d}_activity_fallbacks"] = fallbacks   # summed over the N_ORDERS orders
                print(f"{key} {m} {d}: order {100 * r[f'{m}_{d}'][-1]:.1f}, activity-matched {100 * r[f'{m}_{d}_activity_matched'][-1]:.1f}, "
                      f"layer-matched {100 * r[f'{m}_{d}_matched_random'][-1]:.1f}", flush=True)
        json.dump(out, open(OUT, "w"), indent=1)
print("saved", OUT)
