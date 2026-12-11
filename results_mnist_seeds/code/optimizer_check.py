"""Robustness check: does the optimizer change the co-activation graph? Adam (our default) vs SGD with momentum.
One seed per call, from the repo root:  python results_mnist_seeds/code/optimizer_check.py SEED
Output: results_mnist_seeds/per_seed/seedN/optimizer_check.json

Same seed = same initial weights and same batch order for both optimizers; only the update rule differs.
SGD: Nesterov momentum 0.9, learning rate 0.01 (sklearn's 0.001 default is tuned for Adam and too slow for SGD).
Per optimizer: accuracy, epochs, dead neurons, weight norms; graph at density 10 % (Pearson): Q, degree-preserving null,
clustering, NMI vs preferred digit (+ chance), degree statistics, effective dimension; H2 module mean ablation;
H3 top-20 % mean ablation by co-activation strength, weight-graph strength and at random.
"""
import json, os, sys, time
import numpy as np, networkx as nx
from scipy.stats import spearmanr
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from src.model import load_data, train_mlp, random_mlp, forward
from src.graphs import coactivation_graph, communities, null_modularity, preferred_class, nmi_with_classes

s = int(sys.argv[1]); rng = np.random.default_rng(3000 + s); DENS = 0.1
Xtr, Xte, ytr, yte, side = load_data("mnist", s)
CONFIGS = {"adam": dict(solver="adam"),
           "sgd": dict(solver="sgd", momentum=0.9, nesterovs_momentum=True, learning_rate_init=0.01)}


def fwd(params, X, ablate=(), means=None):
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


def analyse(params):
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


out = {"seed": s, "configs": {k: {a: v for a, v in c.items()} for k, c in CONFIGS.items()}}
untrained = random_mlp(784, (128, 128), seed=s)
out["untrained"] = analyse(untrained)[0]
for name, cfg in CONFIGS.items():
    t0 = time.time()
    from sklearn.neural_network import MLPClassifier
    clf = MLPClassifier(hidden_layer_sizes=(128, 128), activation="relu", max_iter=300, random_state=s, **cfg)
    clf.fit(Xtr, ytr)
    params = (clf.coefs_, clf.intercepts_)
    r, acts, means, G, comms, nodes, strength = analyse(params)
    r.update(epochs=int(clf.n_iter_), train_seconds=time.time() - t0,
             weight_norm=[float(np.linalg.norm(w)) for w in clf.coefs_])
    # H2: module mean ablation (modules >= 10 neurons, 30 random same-size sets)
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
        R = np.array([drops(rng.choice(nodes, len(c), replace=False)) for _ in range(30)])
        mods.append(dict(size=len(c), overall_drop=float(o), rand_overall_mean=float(R[:, 0].mean()),
                         rand_overall_p95=float(np.percentile(R[:, 0], 95)), max_digit_drop=float(mx),
                         rand_maxdigit_mean=float(R[:, 1].mean())))
    r["modules"] = mods
    # H3: top 20 % by co-activation strength, weight-graph strength, random
    W = params[0]
    wstr = np.concatenate([np.abs(W[0]).sum(0) + np.abs(W[1]).sum(1), np.abs(W[1]).sum(0) + np.abs(W[2]).sum(1)])
    kk = int(0.2 * len(nodes))
    r["top20_drop"] = dict(coact_strength=float(drops(sorted(nodes, key=lambda v: -strength[v])[:kk])[0]),
                           weight_strength=float(drops(sorted(nodes, key=lambda v: -wstr[v])[:kk])[0]),
                           random=float(np.mean([drops(rng.choice(nodes, kk, replace=False))[0] for _ in range(10)])))
    out[name] = r
    print(s, name, {q: round(r[q], 3) for q in ["acc", "Q", "NMI", "clustering", "d_eff"]}, "epochs", r["epochs"], flush=True)

d = os.path.join(ROOT, "results_mnist_seeds", "per_seed", f"seed{s}")
json.dump(out, open(os.path.join(d, "optimizer_check.json"), "w"), indent=1)
print("saved", os.path.join(d, "optimizer_check.json"))
