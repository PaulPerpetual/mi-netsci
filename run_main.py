"""Main study: H1 (modularity vs null), H2 (communities vs classes, NMI),
H3 (centrality-based ablation vs random), plus threshold sensitivity.

    python run_main.py --data digits        # quick, offline
    python run_main.py --data mnist --hidden 128 128
"""
import argparse, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from src.model import load_data, train_mlp, random_mlp, forward, accuracy
from src.graphs import (coactivation_graph, communities, null_modularity,
                        preferred_class, nmi_with_classes, centrality_rankings)

p = argparse.ArgumentParser()
p.add_argument("--data", default="digits")
p.add_argument("--hidden", type=int, nargs="+", default=[64, 64])
p.add_argument("--tau", type=float, default=0.3)
p.add_argument("--density", type=float, default=0.1, help="density for the trained-vs-untrained comparison")
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()
os.makedirs("results/figures", exist_ok=True)
out = {"data": a.data, "hidden": a.hidden, "tau": a.tau}

Xtr, Xte, ytr, yte, side = load_data(a.data, a.seed)
trained = train_mlp(Xtr, ytr, tuple(a.hidden), a.seed)
untrained = random_mlp(Xtr.shape[1], tuple(a.hidden), seed=a.seed)
out["test_accuracy"] = accuracy(trained, Xte, yte)
print("test accuracy", out["test_accuracy"])

# ---------------------------------------------------------- H1 + H2
for name, params in [("trained", trained), ("untrained", untrained)]:
    acts, _ = forward(params, Xte)
    # density-matched so Q of trained vs untrained is comparable
    G = coactivation_graph(acts, density=a.density)
    comms, Q = communities(G, a.seed)
    Qu = communities(G, a.seed, weight=None)[1]
    Qnull = null_modularity(G, n=10, seed=a.seed)
    nmi, base = nmi_with_classes(G, comms, preferred_class(acts, yte))
    out[name] = dict(nodes=G.number_of_nodes(), edges=G.number_of_edges(),
                     density=nx.density(G), clustering=nx.average_clustering(G),
                     n_communities=len(comms), Q_weighted=Q, Q_unweighted=Qu,
                     Q_null_mean=float(Qnull.mean()), Q_null_std=float(Qnull.std()),
                     Q_excess_over_null=float(Qu - Qnull.mean()),
                     NMI=nmi, NMI_chance_mean=float(base.mean()), NMI_chance_p95=float(np.percentile(base, 95)))
    print(name, json.dumps(out[name], indent=1))
    if name == "trained":
        acts_tr = acts

# main graph of the trained network at fixed threshold tau
G_tr = coactivation_graph(acts_tr, a.tau)
comms_tr, Q_tr = communities(G_tr, a.seed)
out["trained_tau_graph"] = dict(nodes=G_tr.number_of_nodes(), edges=G_tr.number_of_edges(),
                                 n_communities=len(comms_tr), Q=Q_tr)

# ------------------------------------------- threshold sensitivity
rows = []
for tau in [0.1, 0.2, 0.3, 0.4, 0.5]:
    G = coactivation_graph(acts_tr, tau)
    if G.number_of_edges() == 0:
        continue
    comms, Q = communities(G, a.seed)
    nmi, base = nmi_with_classes(G, comms, preferred_class(acts_tr, yte), n_shuffle=50)
    rows.append(dict(tau=tau, edges=G.number_of_edges(), Q=Q, NMI=nmi, NMI_chance=float(base.mean())))
out["threshold_sensitivity"] = rows

# --------------------------------------------------------------- H3
ranks = centrality_rankings(G_tr)
n_alive = G_tr.number_of_nodes()
fracs = np.linspace(0, 0.5, 11)
curves = {}
for cname, order in ranks.items():
    curves[cname] = [accuracy(trained, Xte, yte, order[: int(f * n_alive)]) for f in fracs]
rng = np.random.default_rng(a.seed)
nodes = list(G_tr.nodes())
rand = np.array([[accuracy(trained, Xte, yte, rng.choice(nodes, int(f * n_alive), replace=False))
                  for f in fracs] for _ in range(10)])
curves["random (mean of 10)"] = rand.mean(0).tolist()
out["ablation"] = {"fractions": fracs.tolist(), **curves}

# ---------------------------------------------- per-community ablation
per_comm = []
for k, c in enumerate([c for c in sorted(comms_tr, key=len, reverse=True) if len(c) > 1]):
    pred = forward(trained, Xte, ablate=c)[1].argmax(1)
    base_pred = forward(trained, Xte)[1].argmax(1)
    drop = [float((base_pred[yte == d] == d).mean() - (pred[yte == d] == d).mean()) for d in range(10)]
    # baseline: random neuron sets of the same size
    rnd = []
    for _ in range(20):
        rp = forward(trained, Xte, ablate=rng.choice(nodes, len(c), replace=False))[1].argmax(1)
        rnd.append([float((base_pred[yte == d] == d).mean() - (rp[yte == d] == d).mean()) for d in range(10)])
    rnd = np.array(rnd)
    per_comm.append(dict(community=k, size=len(c), acc_drop_per_digit=drop,
                         random_same_size_drop_mean=rnd.mean(0).tolist(),
                         max_drop=max(drop), random_max_drop_mean=float(rnd.max(1).mean())))
out["community_ablation"] = per_comm

json.dump(out, open(f"results/main_{a.data}.json", "w"), indent=1)

# ------------------------------------------------------------ figures
fig, ax = plt.subplots(figsize=(5.5, 3.6))
for k, v in curves.items():
    ax.plot(fracs * 100, np.array(v) * 100, marker="o", ms=3, label=k,
            ls="--" if k.startswith("random") else "-", color="grey" if k.startswith("random") else None)
ax.set_xlabel("% of neurons ablated"); ax.set_ylabel("test accuracy (%)")
ax.set_title("H3: ablation by centrality vs random"); ax.legend(frameon=False, fontsize=8)
ax.spines[["top", "right"]].set_visible(False); fig.tight_layout()
fig.savefig(f"results/figures/ablation_{a.data}.png", dpi=200)

M = np.array([r["acc_drop_per_digit"] for r in per_comm]) * 100
fig, ax = plt.subplots(figsize=(5.5, 0.45 * len(M) + 1.2))
im = ax.imshow(M, cmap="Blues", aspect="auto", vmin=0)
ax.set_xticks(range(10)); ax.set_xlabel("digit")
ax.set_yticks(range(len(M)), [f"C{r['community']} (n={r['size']})" for r in per_comm])
ax.set_title("Accuracy drop per digit when a community is ablated")
fig.colorbar(im, ax=ax, label="drop (pp)"); fig.tight_layout()
fig.savefig(f"results/figures/community_ablation_{a.data}.png", dpi=200)

H = G_tr.subgraph(max(nx.connected_components(G_tr), key=len))   # largest component only
pos = nx.spring_layout(H, seed=1, weight="weight")
lab = {v: k for k, c in enumerate(comms_tr) for v in c}
fig, ax = plt.subplots(figsize=(5, 5))
nx.draw_networkx_edges(H, pos, alpha=0.08, ax=ax)
nx.draw_networkx_nodes(H, pos, node_size=18, node_color=[lab[v] for v in H], cmap="tab10", ax=ax)
ax.set_title(f"Co-activation graph (trained, τ={a.tau}), colour = community"); ax.axis("off")
fig.tight_layout(); fig.savefig(f"results/figures/graph_{a.data}.png", dpi=200)
print("saved results/main_%s.json and figures" % a.data)
