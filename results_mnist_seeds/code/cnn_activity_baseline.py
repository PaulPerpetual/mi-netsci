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
import argparse
import importlib.util
import os

import networkx as nx
import numpy as np
import torch
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("cpc", os.path.join(HERE, "cnn_pruning_check.py"))
assert spec is not None and spec.loader is not None
cpc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cpc)
from common import centrality_removal_order, load_json, save_json  # noqa: E402

N_ORDERS, K_NEAREST = 5, 5
SEED_OFFSET = 2000                 # rng seed = SEED_OFFSET + seed
OUT = cpc.OUT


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
        used.add(u)
        order.append(u)
    return order, fallbacks


def activity_vs_centrality(G, nodes, layer_of, layer_kind, activity) -> dict:
    """Spearman correlation of mean activation with strength and PageRank, per layer."""
    strength = dict(G.degree(weight="weight"))
    pr = nx.pagerank(G, weight="weight")
    res = {}
    for L in sorted(set(layer_of[nodes])):
        ns = [v for v in nodes if layer_of[v] == L]
        res[f"layer{L}_{layer_kind[L]}"] = {
            "n": len(ns), "rho_strength": float(spearmanr([activity[v] for v in ns], [strength[v] for v in ns])[0]),
            "rho_pagerank": float(spearmanr([activity[v] for v in ns], [pr[v] for v in ns])[0])}
    return res


def run_model(key: str, name: str, seed: int, r: dict, test_acc: float) -> None:
    """Adds the activity-matched curves to r (the "hidden_only" entry of the model in cnn_pruning_check.json)."""
    _, _, Xte, yte = cpc.load(name)
    model = cpc.CNN(**cpc.ARCH[name]).to(cpc.DEV)
    model.load_state_dict(torch.load(os.path.join(cpc.ROOT, "results_mnist_seeds", "cnn_models", f"{key}.pt"),
                                     map_location=cpc.DEV))   # saved on MPS; loads on any device
    model.eval()
    pred, acts = cpc.predict(model, Xte, record=True)
    # tolerance 1e-3: GPU (MPS) evaluation is not bit-for-bit reproducible; one flipped test image = 1e-4
    assert abs(float((pred == yte).mean()) - test_acc) < 1e-3, "saved model differs from the run"

    def acc_fn(removed):
        return float((cpc.predict(model, Xte, cpc.make_masks(model, removed))[0] == yte).mean())

    n_hidden = sum(model.layer_sizes[:-1])
    layer_of = np.repeat(np.arange(len(model.layer_sizes)), model.layer_sizes)
    activity = acts.mean(0)
    G = cpc.coactivation_graph(acts[:, :n_hidden], cpc.TAU, method="spearman")
    steps = len(r["fractions"]) - 1
    nodes = sorted(G.nodes())
    r["activity_vs_centrality"] = activity_vs_centrality(G, nodes, layer_of, model.layer_kind, activity)
    for m in ["strength", "pagerank"]:
        for d, low in [("high", False), ("low", True)]:
            removed = centrality_removal_order(G, m, low, steps)
            check = acc_fn(removed)
            assert abs(check - r[f"{m}_{d}"][-1]) < 1e-3, f"order differs from the run ({m}, {d})"
            rng = np.random.default_rng(SEED_OFFSET + seed)
            curves, fallbacks = [], 0
            for _ in range(N_ORDERS):
                order, fb = activity_matched(removed, nodes, layer_of, activity, rng)
                fallbacks += fb
                curves.append([acc_fn(order[:k]) for k in range(steps + 1)])
            r[f"{m}_{d}_activity_matched"] = np.mean(curves, 0).tolist()
            r[f"{m}_{d}_activity_fallbacks"] = fallbacks   # summed over the N_ORDERS orders
            print(f"{key} {m} {d}: order {100 * r[f'{m}_{d}'][-1]:.1f}, "
                  f"activity-matched {100 * r[f'{m}_{d}_activity_matched'][-1]:.1f}, "
                  f"layer-matched {100 * r[f'{m}_{d}_matched_random'][-1]:.1f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, nargs="+", default=[0])
    seeds = ap.parse_args().seed
    out = load_json(OUT)
    for name in ["mnist", "fashion"]:
        for seed in seeds:
            key = f"{name}_seed{seed}"
            run_model(key, name, seed, out[key]["graphs"]["hidden_only"], out[key]["test_acc"])
            save_json(out, OUT)
    print("saved", OUT)


if __name__ == "__main__":
    main()
