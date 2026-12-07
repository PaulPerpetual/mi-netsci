"""Follow-up to Paul's critique (7 Dec). Per seed:
(1) null models: degree-preserving rewiring, per-neuron activation permutation, RMT null (MacMahon & Garlaschelli 2015)
(2) module ablation: zero vs mean ablation, overall accuracy drop vs random same size
(3) ablation control: highest mean activation, weight-graph strength vs co-activation strength
(4) backdoor without trigger knowledge: modules of the clean-input graph of the backdoored model
"""
import json, os, sys
import numpy as np, networkx as nx
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))  # repo root
sys.path.insert(0, ROOT)
from src.model import load_data, poison, add_trigger, train_mlp, random_mlp, forward, attack_success
from src.graphs import coactivation_graph, communities, null_modularity

s = int(sys.argv[1]); rng = np.random.default_rng(1000 + s); T = 7
Xtr, Xte, ytr, yte, side = load_data("mnist", s)
trained = train_mlp(Xtr, ytr, (128, 128), s)
untrained = random_mlp(784, (128, 128), seed=s)
out = {"seed": s}

def fwd(params, X, ablate=(), mode="zero", means=None):
    """forward with zero or mean ablation (mean = neuron's mean activation on the test images)"""
    W, b = params; ablate = np.asarray(sorted(int(i) for i in ablate), int)
    h, off = X, 0
    for i, (w, bb) in enumerate(zip(W, b)):
        z = h @ w + bb
        if i == len(W) - 1:
            return z
        h = np.maximum(z, 0); n = h.shape[1]
        m = ablate[(ablate >= off) & (ablate < off + n)]
        if len(m):
            h[:, m - off] = 0.0 if mode == "zero" else means[m]
        off += n
acc = lambda p, X, y, **k: float((fwd(p, X, **k).argmax(1) == y).mean())

# ------------------------------------------------------------ (1) null models
def rmt_q(acts, comms_list, n_rand=100):
    alive = np.where(acts.std(0) > 1e-8)[0]
    Z = acts[:, alive]; Tn, N = Z.shape
    C = np.corrcoef(Z.T); lam, V = np.linalg.eigh(C)
    lp = (1 + np.sqrt(N / Tn)) ** 2                      # Marchenko-Pastur upper edge
    keep = np.where(lam > lp)[0]; keep_s = keep[:-1]     # drop the largest ("global"/market) mode
    Cs = (V[:, keep_s] * lam[keep_s]) @ V[:, keep_s].T
    pos = {v: i for i, v in enumerate(alive)}
    def q(lab): return float((Cs * (lab[:, None] == lab[None, :])).sum() / C.sum())
    res = {"n_eig_above_MP": int(len(keep)), "lambda_max": float(lam[-1]), "MP_edge": float(lp),
           "share_var_global_mode": float(lam[-1] / N), "share_var_structured_modes": float(lam[keep_s].sum() / N)}
    for name, comms in comms_list.items():
        lab = np.full(N, -1)
        for k, c in enumerate(comms):
            for v in c: lab[pos[v]] = k
        qr = [q(rng.permutation(lab)) for _ in range(n_rand)]
        res[name] = dict(Q_rmt=q(lab), Q_rmt_random_partition_mean=float(np.mean(qr)), Q_rmt_random_partition_max=float(np.max(qr)))
    return res

out["nulls"] = {}
for name, params in [("trained", trained), ("untrained", untrained)]:
    acts = forward(params, Xte)[0]
    G = coactivation_graph(acts, density=0.1)
    comms, _ = communities(G, s); Qu = communities(G, s, weight=None)[1]
    Qdeg = null_modularity(G, n=5, seed=s)
    Qperm = []
    for r in range(3):
        P = np.column_stack([rng.permutation(acts[:, j]) for j in range(acts.shape[1])])
        Gp = coactivation_graph(P, density=0.1); Qperm.append(communities(Gp, s, weight=None)[1])
    out["nulls"][name] = dict(Q=Qu, Q_degree_preserving=float(Qdeg.mean()), Q_permutation=float(np.mean(Qperm)),
                              rmt=rmt_q(acts, {"louvain_density10": comms}))

# ---------------------------------------------- (2) module ablation, zero vs mean
acts_tr = forward(trained, Xte)[0]; means = acts_tr.mean(0)
G_tr = coactivation_graph(acts_tr, 0.3); comms_tr, _ = communities(G_tr, s)
nodes = np.array(list(G_tr.nodes())); base = acc(trained, Xte, yte)
base_d = np.array([acc(trained, Xte[yte == d], yte[yte == d]) for d in range(10)])
def drops(ab, mode):
    pred = fwd(trained, Xte, ablate=ab, mode=mode, means=means).argmax(1)
    pd = np.array([(pred[yte == d] == d).mean() for d in range(10)])
    return base - (pred == yte).mean(), (base_d - pd).max()
mods = []
for c in sorted(comms_tr, key=len, reverse=True):
    if len(c) < 2: continue
    row = {"size": len(c)}
    for mode in ["zero", "mean"]:
        o, mx = drops(c, mode)
        R = np.array([drops(rng.choice(nodes, len(c), replace=False), mode) for _ in range(50)])
        row[mode] = dict(overall_drop=float(o), max_digit_drop=float(mx),
                         rand_overall_mean=float(R[:, 0].mean()), rand_overall_p95=float(np.percentile(R[:, 0], 95)),
                         rand_maxdigit_mean=float(R[:, 1].mean()), rand_maxdigit_p95=float(np.percentile(R[:, 1], 95)))
    mods.append(row)
out["module_ablation"] = {"base_acc": base, "modules": mods}

# ------------------------------------- (3) ablation control: what does strength measure?
strength = dict(G_tr.degree(weight="weight"))
W, _ = trained
wstr = np.concatenate([np.abs(W[0]).sum(0) + np.abs(W[1]).sum(1), np.abs(W[1]).sum(0) + np.abs(W[2]).sum(1)])
alive = nodes
orders = {"coact_strength": sorted(alive, key=lambda v: -strength[v]),
          "mean_activation": sorted(alive, key=lambda v: -means[v]),
          "weight_strength": sorted(alive, key=lambda v: -wstr[v])}
fr = [0.05, 0.1, 0.2, 0.3]
from scipy.stats import spearmanr
curves = {k: [base - acc(trained, Xte, yte, ablate=o[:int(f * len(alive))]) for f in fr] for k, o in orders.items()}
curves["random"] = np.mean([[base - acc(trained, Xte, yte, ablate=rng.choice(alive, int(f * len(alive)), replace=False)) for f in fr]
                            for _ in range(10)], 0).tolist()
curves_mean = {k: [base - acc(trained, Xte, yte, ablate=o[:int(f * len(alive))], mode="mean", means=means) for f in fr] for k, o in orders.items()}
curves_mean["random"] = np.mean([[base - acc(trained, Xte, yte, ablate=rng.choice(alive, int(f * len(alive)), replace=False), mode="mean", means=means) for f in fr]
                                 for _ in range(10)], 0).tolist()
out["centrality_control"] = dict(fractions=fr, drops=curves, drops_mean_ablation=curves_mean,
    spearman_strength_vs_meanact=float(spearmanr([strength[v] for v in alive], means[alive])[0]),
    spearman_strength_vs_weightstrength=float(spearmanr([strength[v] for v in alive], wstr[alive])[0]))

# ------------------------- (4) backdoor: trigger-free modules (graph on clean images only)
Xp, yp = poison(Xtr, ytr, side, T, 0.1, s)
bad = train_mlp(Xp, yp, (128, 128), s)
asr0 = attack_success(bad, Xte, yte, side, T)
acts_b = forward(bad, Xte)[0]
Gb = coactivation_graph(acts_b, 0.3); cb, _ = communities(Gb, s); nb = np.array(list(Gb.nodes()))
rows = []
for c in sorted(cb, key=len, reverse=True):
    if len(c) < 2: continue
    rs = [rng.choice(nb, len(c), replace=False) for _ in range(10)]
    rows.append(dict(size=len(c), asr=attack_success(bad, Xte, yte, side, T, c), clean=acc(bad, Xte, yte, ablate=c),
                     rand_asr=float(np.mean([attack_success(bad, Xte, yte, side, T, r) for r in rs])),
                     rand_clean=float(np.mean([acc(bad, Xte, yte, ablate=r) for r in rs]))))
out["backdoor_cleangraph"] = dict(asr_before=asr0, clean_before=acc(bad, Xte, yte), modules=rows)
json.dump(out, open(os.path.join(ROOT, "results_mnist_seeds", "per_seed", f"seed{s}", "followup.json"), "w"), indent=1)
print(s, "ok", round(base, 4))
