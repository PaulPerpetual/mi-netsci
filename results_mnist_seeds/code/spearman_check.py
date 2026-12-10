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
import json, os, sys
import numpy as np, networkx as nx
from scipy.stats import spearmanr
from sklearn.metrics import normalized_mutual_info_score as nmi_score
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from src.model import load_data, train_mlp, random_mlp, forward
from src.graphs import (coactivation_graph, communities, null_modularity, preferred_class,
                        nmi_with_classes, community_labels)

s = int(sys.argv[1]); rng = np.random.default_rng(2000 + s); DENS = 0.1
Xtr, Xte, ytr, yte, side = load_data("mnist", s)
nets = {"trained": train_mlp(Xtr, ytr, (128, 128), s), "untrained": random_mlp(784, (128, 128), seed=s)}
out = {"seed": s, "density": DENS}


def fwd(params, X, ablate=(), means=None):
    """Forward pass with mean ablation (neuron set to its mean activation on the test images)."""
    W, b = params; ablate = np.asarray(sorted(int(i) for i in ablate), int)
    h, off = X, 0
    for i, (w, bb) in enumerate(zip(W, b)):
        z = h @ w + bb
        if i == len(W) - 1:
            return z
        h = np.maximum(z, 0); n = h.shape[1]
        m = ablate[(ablate >= off) & (ablate < off + n)]
        if len(m):
            h[:, m - off] = means[m]
        off += n


for name, params in nets.items():
    acts, _ = forward(params, Xte)
    means = acts.mean(0)
    pref = preferred_class(acts, yte)
    G = {m: coactivation_graph(acts, density=DENS, method=m) for m in ["pearson", "spearman"]}
    res = {}
    for m, g in G.items():
        comms, _ = communities(g, s)
        Q = communities(g, s, weight=None)[1]
        nmi, base = nmi_with_classes(g, comms, pref)
        res[m] = dict(comms=comms, Q=Q, Q_null=float(null_modularity(g, n=5, seed=s).mean()),
                      clustering=nx.average_clustering(g), n_communities=len(comms),
                      NMI=nmi, NMI_chance=float(base.mean()), NMI_chance_p95=float(np.percentile(base, 95)))
        strength = dict(g.degree(weight="weight"))
        nodes = sorted(g)
        res[m]["rho_strength_meanact"] = float(spearmanr([strength[v] for v in nodes], means[nodes])[0])

        if name == "trained":
            # H2: module mean ablation; H3: top-20 % strength mean ablation
            base_acc = float((fwd(params, Xte, means=means).argmax(1) == yte).mean())
            base_d = np.array([(fwd(params, Xte[yte == d], means=means).argmax(1) == d).mean() for d in range(10)])

            def drops(ab):
                pred = fwd(params, Xte, ablate=ab, means=means).argmax(1)
                pd = np.array([(pred[yte == d] == d).mean() for d in range(10)])
                return base_acc - (pred == yte).mean(), (base_d - pd).max()
            mods = []
            for c in sorted(comms, key=len, reverse=True):
                if len(c) < 10:
                    continue
                o, mx = drops(c)
                R = np.array([drops(rng.choice(nodes, len(c), replace=False)) for _ in range(50)])
                mods.append(dict(size=len(c), overall_drop=float(o), max_digit_drop=float(mx),
                                 rand_overall_mean=float(R[:, 0].mean()), rand_overall_p95=float(np.percentile(R[:, 0], 95)),
                                 rand_maxdigit_mean=float(R[:, 1].mean()), rand_maxdigit_p95=float(np.percentile(R[:, 1], 95))))
            res[m]["modules"] = mods
            k = int(0.2 * len(nodes))
            top = sorted(nodes, key=lambda v: -strength[v])[:k]
            rand = [drops(rng.choice(nodes, k, replace=False))[0] for _ in range(10)]
            res[m]["top20_strength_drop"] = float(drops(top)[0])
            res[m]["top20_random_drop"] = float(np.mean(rand))

    # agreement between the two graphs
    alive = acts.std(0) > 1e-8
    Cp = np.corrcoef(acts[:, alive].T)
    from scipy.stats import rankdata
    Cs = np.corrcoef(rankdata(acts[:, alive], axis=0).T)
    iu = np.triu_indices(len(Cp), 1)
    Ep = {tuple(sorted(e)) for e in G["pearson"].edges()}; Es = {tuple(sorted(e)) for e in G["spearman"].edges()}
    lp = dict(zip(*community_labels(G["pearson"], res["pearson"]["comms"])))
    ls = dict(zip(*community_labels(G["spearman"], res["spearman"]["comms"])))
    common = sorted(set(lp) & set(ls))
    agree = dict(r_vs_rho=float(np.corrcoef(Cp[iu], Cs[iu])[0, 1]),
                 edge_jaccard=len(Ep & Es) / len(Ep | Es),
                 partition_nmi=float(nmi_score([lp[v] for v in common], [ls[v] for v in common])),
                 share_exact_zero=float((acts[:, alive] == 0).mean()))
    for m in res:
        res[m].pop("comms")
    out[name] = dict(agreement=agree, **res)
    print(s, name, json.dumps(agree), {m: (round(res[m]["Q"], 3), round(res[m]["NMI"], 3)) for m in res}, flush=True)

d = os.path.join(ROOT, "results_mnist_seeds", "per_seed", f"seed{s}")
os.makedirs(d, exist_ok=True)
json.dump(out, open(os.path.join(d, "spearman_check.json"), "w"), indent=1)
print("saved", os.path.join(d, "spearman_check.json"))
