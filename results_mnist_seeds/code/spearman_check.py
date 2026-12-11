"""Robustness check: Pearson (our default) vs Spearman (Horta et al. 2021) co-activation graphs.
One seed per call, from the repo root:  python results_mnist_seeds/code/spearman_check.py SEED
Output: results_mnist_seeds/per_seed/seedN/spearman_check.json

Same protocol for both measures, density-matched graphs (10 %), so the two are directly comparable:
  agreement  r vs rho over all neuron pairs, shared edges (Jaccard), agreement of the Louvain partitions (NMI)
  H1         Q (Louvain, unweighted) trained vs untrained, degree-preserving null, clustering
  H2         NMI of communities vs preferred digit (+ shuffled-label chance); module mean ablation
             (modules >= 10 neurons, 50 random same-size sets each)
  H3         activity confound: Spearman(co-activation strength, mean activation); accuracy drop when the top 20 %
             by strength are mean-ablated, vs random
"""
import json
import os
import sys
from typing import Any

import networkx as nx
import numpy as np
from numpy.typing import NDArray
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import normalized_mutual_info_score as nmi_score

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from common import make_drop_fn, save_json  # noqa: E402

from src.graphs import (  # noqa: E402
    coactivation_graph,
    communities,
    community_labels,
    nmi_with_classes,
    null_modularity,
    preferred_class,
)
from src.model import forward, load_data, random_mlp, train_mlp  # noqa: E402

HIDDEN, N_INPUTS, DENS = (128, 128), 784, 0.1
METHODS = ["pearson", "spearman"]
SEED_OFFSET = 2000                 # rng seed = SEED_OFFSET + seed
MIN_MODULE, N_RANDOM_MODULE, N_RANDOM_TOP = 10, 50, 10
TOP_FRACTION = 0.2


def module_and_top_ablation(params, Xte, yte, means, comms, nodes, strength, rng: np.random.Generator) -> dict:
    """H2: mean ablation of each module (>= MIN_MODULE neurons) vs random same-size sets;
    H3: mean ablation of the top 20 % by strength vs random."""
    _, drops = make_drop_fn(params, Xte, yte, means, mode="mean")
    mods = []
    for c in sorted(comms, key=len, reverse=True):
        if len(c) < MIN_MODULE:
            continue
        o, mx = drops(c)
        R = np.array([drops(rng.choice(nodes, len(c), replace=False)) for _ in range(N_RANDOM_MODULE)])
        mods.append(dict(size=len(c), overall_drop=float(o), max_digit_drop=float(mx),
                         rand_overall_mean=float(R[:, 0].mean()), rand_overall_p95=float(np.percentile(R[:, 0], 95)),
                         rand_maxdigit_mean=float(R[:, 1].mean()), rand_maxdigit_p95=float(np.percentile(R[:, 1], 95))))
    k = int(TOP_FRACTION * len(nodes))
    top = sorted(nodes, key=lambda v: -strength[v])[:k]
    rand = [drops(rng.choice(nodes, k, replace=False))[0] for _ in range(N_RANDOM_TOP)]
    return dict(modules=mods, top20_strength_drop=float(drops(top)[0]), top20_random_drop=float(np.mean(rand)))


def graph_measures(name: str, params, acts, means, pref, g: nx.Graph, s: int, yte, Xte,
                   rng: np.random.Generator) -> dict:
    comms, _ = communities(g, s)
    Q = communities(g, s, weight=None)[1]
    nmi, base = nmi_with_classes(g, comms, pref)
    res = dict(comms=comms, Q=Q, Q_null=float(null_modularity(g, n=5, seed=s).mean()),
               clustering=nx.average_clustering(g), n_communities=len(comms),
               NMI=nmi, NMI_chance=float(base.mean()), NMI_chance_p95=float(np.percentile(base, 95)))
    strength = dict(g.degree(weight="weight"))
    nodes = sorted(g)
    res["rho_strength_meanact"] = float(spearmanr([strength[v] for v in nodes], means[nodes])[0])
    if name == "trained":
        res.update(module_and_top_ablation(params, Xte, yte, means, comms, nodes, strength, rng))
    return res


def agreement(acts: NDArray[np.float64], G: dict, res: dict) -> dict:
    """Pearson vs Spearman: correlations over all pairs, edge overlap, partition overlap."""
    alive = acts.std(0) > 1e-8
    Cp = np.corrcoef(acts[:, alive].T)
    Cs = np.corrcoef(rankdata(acts[:, alive], axis=0).T)
    iu = np.triu_indices(len(Cp), 1)
    Ep = {tuple(sorted(e)) for e in G["pearson"].edges()}
    Es = {tuple(sorted(e)) for e in G["spearman"].edges()}
    lp = dict(zip(*community_labels(G["pearson"], res["pearson"]["comms"])))
    ls = dict(zip(*community_labels(G["spearman"], res["spearman"]["comms"])))
    common = sorted(set(lp) & set(ls))
    return dict(r_vs_rho=float(np.corrcoef(Cp[iu], Cs[iu])[0, 1]),
                edge_jaccard=len(Ep & Es) / len(Ep | Es),
                partition_nmi=float(nmi_score([lp[v] for v in common], [ls[v] for v in common])),
                share_exact_zero=float((acts[:, alive] == 0).mean()))


def main(s: int) -> None:
    rng = np.random.default_rng(SEED_OFFSET + s)
    Xtr, Xte, ytr, yte, side = load_data("mnist", s)
    nets = {"trained": train_mlp(Xtr, ytr, HIDDEN, s), "untrained": random_mlp(N_INPUTS, HIDDEN, seed=s)}
    out: dict[str, Any] = {"seed": s, "density": DENS}
    for name, params in nets.items():
        acts, _ = forward(params, Xte)
        means = acts.mean(0)
        pref = preferred_class(acts, yte)
        G = {m: coactivation_graph(acts, density=DENS, method=m) for m in METHODS}
        res = {m: graph_measures(name, params, acts, means, pref, g, s, yte, Xte, rng) for m, g in G.items()}
        agree = agreement(acts, G, res)
        for m in res:
            res[m].pop("comms")
        out[name] = dict(agreement=agree, **res)
        print(s, name, json.dumps(agree), {m: (round(res[m]["Q"], 3), round(res[m]["NMI"], 3)) for m in res},
              flush=True)

    d = os.path.join(ROOT, "results_mnist_seeds", "per_seed", f"seed{s}")
    os.makedirs(d, exist_ok=True)
    save_json(out, os.path.join(d, "spearman_check.json"))
    print("saved", os.path.join(d, "spearman_check.json"))


if __name__ == "__main__":
    main(int(sys.argv[1]))
