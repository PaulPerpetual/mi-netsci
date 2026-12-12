"""Robustness check: does the optimizer change the co-activation graph? Adam (our default) vs SGD with momentum.
One seed per call, from the repo root:  python results_mnist_seeds/code/optimizer_check.py SEED
Output: results_mnist_seeds/per_seed/seedN/optimizer_check.json

Same seed = same initial weights and same batch order for both optimizers; only the update rule differs.
SGD: Nesterov momentum 0.9, learning rate 0.01 (sklearn's 0.001 default is tuned for Adam and too slow for SGD).
Per optimizer: accuracy, epochs, dead neurons, weight norms; graph at density 10 % (Pearson): Q, degree-preserving null,
clustering, NMI vs preferred digit (+ chance), degree statistics, effective dimension; H2 module mean ablation;
H3 top-20 % mean ablation by co-activation strength, weight-graph strength and at random.
"""
import os
import sys
import time
from typing import Any

import networkx as nx
import numpy as np
from scipy.stats import spearmanr
from sklearn.neural_network import MLPClassifier

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from common import make_drop_fn, save_json, weight_strength  # noqa: E402

from src.graphs import coactivation_graph, communities, nmi_with_classes, null_modularity, preferred_class  # noqa: E402
from src.model import forward, load_data, random_mlp  # noqa: E402

HIDDEN, N_INPUTS, DENS, MAX_ITER = (128, 128), 784, 0.1, 300
SEED_OFFSET = 3000                 # rng seed = SEED_OFFSET + seed
MIN_MODULE, N_RANDOM_MODULE, N_RANDOM_TOP = 10, 30, 10
TOP_FRACTION = 0.2
CONFIGS: dict[str, dict[str, Any]] = {"adam": dict(solver="adam"),
           "sgd": dict(solver="sgd", momentum=0.9, nesterovs_momentum=True, learning_rate_init=0.01)}


def analyse(params, Xte, yte, s: int):
    """Accuracy and graph measures. Returns (results, acts, means, G, comms, nodes, strength)."""
    acts, logits = forward(params, Xte)
    means = acts.mean(0)
    G = coactivation_graph(acts, density=DENS)
    comms, _ = communities(G, s)
    Q = communities(G, s, weight=None)[1]
    nmi, base = nmi_with_classes(G, comms, preferred_class(acts, yte))
    k = np.array([d for _, d in G.degree()])
    alive = acts.std(0) > 1e-8
    ev = np.linalg.eigvalsh(np.corrcoef(acts[:, alive].T))
    nodes = sorted(G)
    strength = dict(G.degree(weight="weight"))
    r = dict(acc=float((logits.argmax(1) == yte).mean()), dead=int((~alive).sum()),
             share_exact_zero=float((acts[:, alive] == 0).mean()),
             Q=Q, Q_null=float(null_modularity(G, n=5, seed=s).mean()), clustering=nx.average_clustering(G),
             n_communities=len(comms), NMI=nmi, NMI_chance=float(base.mean()),
             cv_k=float(k.std() / k.mean()), k_max_over_mean=float(k.max() / k.mean()),
             assortativity=nx.degree_assortativity_coefficient(G),
             d_eff=float(ev.sum() ** 2 / (ev ** 2).sum()),
             rho_strength_meanact=float(spearmanr([strength[v] for v in nodes], means[nodes])[0]))
    return r, acts, means, G, comms, nodes, strength


def ablations(params, Xte, yte, means, comms, nodes, strength, rng: np.random.Generator) -> dict:
    """H2: module mean ablation (modules >= 10 neurons, 30 random same-size sets);
    H3: top 20 % by co-activation strength, weight-graph strength, random."""
    _, drops = make_drop_fn(params, Xte, yte, means, mode="mean")
    mods = []
    for c in sorted(comms, key=len, reverse=True):
        if len(c) < MIN_MODULE:
            continue
        o, mx = drops(c)
        R = np.array([drops(rng.choice(nodes, len(c), replace=False)) for _ in range(N_RANDOM_MODULE)])
        mods.append(dict(size=len(c), overall_drop=float(o), rand_overall_mean=float(R[:, 0].mean()),
                         rand_overall_p95=float(np.percentile(R[:, 0], 95)), max_digit_drop=float(mx),
                         rand_maxdigit_mean=float(R[:, 1].mean())))
    wstr = weight_strength(params[0])
    kk = int(TOP_FRACTION * len(nodes))
    top20 = dict(coact_strength=float(drops(sorted(nodes, key=lambda v: -strength[v])[:kk])[0]),
                 weight_strength=float(drops(sorted(nodes, key=lambda v: -wstr[v])[:kk])[0]),
                 random=float(np.mean([drops(rng.choice(nodes, kk, replace=False))[0] for _ in range(N_RANDOM_TOP)])))
    return {"modules": mods, "top20_drop": top20}


def main(s: int) -> None:
    rng = np.random.default_rng(SEED_OFFSET + s)
    Xtr, Xte, ytr, yte, side = load_data("mnist", s)
    out: dict[str, Any] = {"seed": s, "configs": {k: dict(c) for k, c in CONFIGS.items()}}
    untrained = random_mlp(N_INPUTS, HIDDEN, seed=s)
    out["untrained"] = analyse(untrained, Xte, yte, s)[0]
    for name, cfg in CONFIGS.items():
        t0 = time.time()
        clf = MLPClassifier(hidden_layer_sizes=HIDDEN, activation="relu", max_iter=MAX_ITER, random_state=s, **cfg)
        clf.fit(Xtr, ytr)
        params = (clf.coefs_, clf.intercepts_)
        r, acts, means, G, comms, nodes, strength = analyse(params, Xte, yte, s)
        r.update(epochs=int(clf.n_iter_), train_seconds=time.time() - t0,
                 weight_norm=[float(np.linalg.norm(w)) for w in clf.coefs_])
        r.update(ablations(params, Xte, yte, means, comms, nodes, strength, rng))
        out[name] = r
        print(s, name, {q: round(r[q], 3) for q in ["acc", "Q", "NMI", "clustering", "d_eff"]}, "epochs", r["epochs"],
              flush=True)

    d = os.path.join(ROOT, "results_mnist_seeds", "per_seed", f"seed{s}")
    save_json(out, os.path.join(d, "optimizer_check.json"))
    print("saved", os.path.join(d, "optimizer_check.json"))


if __name__ == "__main__":
    main(int(sys.argv[1]))
