"""Follow-up to Paul's critique (7 Dec). Per seed:
(1) null models: degree-preserving rewiring, per-neuron activation permutation, RMT null (MacMahon & Garlaschelli 2015)
(2) module ablation: zero vs mean ablation, overall accuracy drop vs random same size
(3) ablation control: highest mean activation, weight-graph strength vs co-activation strength
(4) backdoor without trigger knowledge: modules of the clean-input graph of the backdoored model
From the repo root:  python results_mnist_seeds/code/followup.py SEED
Output: results_mnist_seeds/per_seed/seedN/followup.json
"""
import os
import sys
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.stats import spearmanr

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))  # repo root
sys.path.insert(0, ROOT)
from common import ablated_accuracy, make_drop_fn, save_json, weight_strength  # noqa: E402

from src.graphs import coactivation_graph, communities, null_modularity  # noqa: E402
from src.model import attack_success, forward, load_data, poison, random_mlp, train_mlp  # noqa: E402

HIDDEN, N_INPUTS, TARGET, POISON_RATE = (128, 128), 784, 7, 0.1
DENSITY, TAU = 0.1, 0.3          # density-matched graphs for the nulls (1), tau graph for (2)-(4) as in run_main.py
SEED_OFFSET = 1000               # rng seed = SEED_OFFSET + seed
N_RMT_PARTITIONS, N_PERMUTATIONS, N_DEG_NULL = 100, 3, 5
N_RANDOM_MODULE, N_RANDOM_CURVE, N_RANDOM_BACKDOOR = 50, 10, 10
FRACTIONS = [0.05, 0.1, 0.2, 0.3]


# ------------------------------------------------------------ (1) null models
def rmt_q(acts: NDArray[np.float64], comms_list: dict, rng: np.random.Generator, n_rand: int = N_RMT_PARTITIONS) -> dict:
    """Modularity against the RMT null: correlation matrix filtered to the modes above the Marchenko-Pastur edge,
    without the largest ("global") mode; compared with random partitions of the same sizes."""
    alive = np.where(acts.std(0) > 1e-8)[0]
    Z = acts[:, alive]
    Tn, N = Z.shape
    C = np.corrcoef(Z.T)
    lam, V = np.linalg.eigh(C)
    lp = (1 + np.sqrt(N / Tn)) ** 2                      # Marchenko-Pastur upper edge
    keep = np.where(lam > lp)[0]
    keep_s = keep[:-1]                                   # drop the largest ("global"/market) mode
    Cs = (V[:, keep_s] * lam[keep_s]) @ V[:, keep_s].T
    pos = {v: i for i, v in enumerate(alive)}

    def q(lab: NDArray[np.int_]) -> float:
        return float((Cs * (lab[:, None] == lab[None, :])).sum() / C.sum())

    res: dict[str, Any] = {"n_eig_above_MP": int(len(keep)), "lambda_max": float(lam[-1]), "MP_edge": float(lp),
           "share_var_global_mode": float(lam[-1] / N), "share_var_structured_modes": float(lam[keep_s].sum() / N)}
    for name, comms in comms_list.items():
        lab = np.full(N, -1)
        for k, c in enumerate(comms):
            for v in c:
                lab[pos[v]] = k
        qr = [q(rng.permutation(lab)) for _ in range(n_rand)]
        res[name] = dict(Q_rmt=q(lab), Q_rmt_random_partition_mean=float(np.mean(qr)),
                         Q_rmt_random_partition_max=float(np.max(qr)))
    return res


def null_models(nets: dict, Xte: NDArray[np.float64], s: int, rng: np.random.Generator) -> dict:
    out = {}
    for name, params in nets.items():
        acts = forward(params, Xte)[0]
        G = coactivation_graph(acts, density=DENSITY)
        comms, _ = communities(G, s)
        Qu = communities(G, s, weight=None)[1]
        Qdeg = null_modularity(G, n=N_DEG_NULL, seed=s)
        Qperm = []
        for _ in range(N_PERMUTATIONS):
            P = np.column_stack([rng.permutation(acts[:, j]) for j in range(acts.shape[1])])
            Gp = coactivation_graph(P, density=DENSITY)
            Qperm.append(communities(Gp, s, weight=None)[1])
        out[name] = dict(Q=Qu, Q_degree_preserving=float(Qdeg.mean()), Q_permutation=float(np.mean(Qperm)),
                         rmt=rmt_q(acts, {"louvain_density10": comms}, rng))
    return out


# ---------------------------------------------- (2) module ablation, zero vs mean
def module_ablation(comms: list, nodes: NDArray[np.int_], base: float, drops, rng: np.random.Generator) -> dict:
    mods = []
    for c in sorted(comms, key=len, reverse=True):
        if len(c) < 2:
            continue
        row: dict[str, Any] = {"size": len(c)}
        for mode in ["zero", "mean"]:
            o, mx = drops(c, mode)
            R = np.array([drops(rng.choice(nodes, len(c), replace=False), mode) for _ in range(N_RANDOM_MODULE)])
            row[mode] = dict(overall_drop=float(o), max_digit_drop=float(mx),
                             rand_overall_mean=float(R[:, 0].mean()), rand_overall_p95=float(np.percentile(R[:, 0], 95)),
                             rand_maxdigit_mean=float(R[:, 1].mean()),
                             rand_maxdigit_p95=float(np.percentile(R[:, 1], 95)))
        mods.append(row)
    return {"base_acc": base, "modules": mods}


# ------------------------------------- (3) ablation control: what does strength measure?
def centrality_control(params, Xte, yte, G, nodes, means, base: float, rng: np.random.Generator) -> dict:
    strength = dict(G.degree(weight="weight"))
    wstr = weight_strength(params[0])
    alive = nodes
    orders = {"coact_strength": sorted(alive, key=lambda v: -strength[v]),
              "mean_activation": sorted(alive, key=lambda v: -means[v]),
              "weight_strength": sorted(alive, key=lambda v: -wstr[v])}

    def drop(ablate, mode: str) -> float:
        return base - ablated_accuracy(params, Xte, yte, ablate=ablate, mode=mode, means=means)

    def curves(mode: str) -> dict:
        c = {k: [drop(o[:int(f * len(alive))], mode) for f in FRACTIONS] for k, o in orders.items()}
        c["random"] = np.mean([[drop(rng.choice(alive, int(f * len(alive)), replace=False), mode) for f in FRACTIONS]
                               for _ in range(N_RANDOM_CURVE)], 0).tolist()
        return c

    zero, mean = curves("zero"), curves("mean")
    return dict(fractions=FRACTIONS, drops=zero, drops_mean_ablation=mean,
                spearman_strength_vs_meanact=float(spearmanr([strength[v] for v in alive], means[alive])[0]),
                spearman_strength_vs_weightstrength=float(spearmanr([strength[v] for v in alive], wstr[alive])[0]))


# ------------------------- (4) backdoor: trigger-free modules (graph on clean images only)
def backdoor_clean_graph(Xtr, ytr, Xte, yte, side, s: int, rng: np.random.Generator) -> dict:
    Xp, yp = poison(Xtr, ytr, side, TARGET, POISON_RATE, s)
    bad = train_mlp(Xp, yp, HIDDEN, s)
    asr0 = attack_success(bad, Xte, yte, side, TARGET)
    acts_b = forward(bad, Xte)[0]
    Gb = coactivation_graph(acts_b, TAU)
    cb, _ = communities(Gb, s)
    nb = np.array(list(Gb.nodes()))
    rows = []
    for c in sorted(cb, key=len, reverse=True):
        if len(c) < 2:
            continue
        rs = [rng.choice(nb, len(c), replace=False) for _ in range(N_RANDOM_BACKDOOR)]
        rows.append(dict(size=len(c), asr=attack_success(bad, Xte, yte, side, TARGET, c),
                         clean=ablated_accuracy(bad, Xte, yte, ablate=c),
                         rand_asr=float(np.mean([attack_success(bad, Xte, yte, side, TARGET, r) for r in rs])),
                         rand_clean=float(np.mean([ablated_accuracy(bad, Xte, yte, ablate=r) for r in rs]))))
    return dict(asr_before=asr0, clean_before=ablated_accuracy(bad, Xte, yte), modules=rows)


def main(s: int) -> None:
    rng = np.random.default_rng(SEED_OFFSET + s)    # one stream for (1)-(4), used in this order
    Xtr, Xte, ytr, yte, side = load_data("mnist", s)
    trained = train_mlp(Xtr, ytr, HIDDEN, s)
    untrained = random_mlp(N_INPUTS, HIDDEN, seed=s)
    out: dict[str, Any] = {"seed": s}
    out["nulls"] = null_models({"trained": trained, "untrained": untrained}, Xte, s, rng)

    acts_tr = forward(trained, Xte)[0]
    means = acts_tr.mean(0)
    G_tr = coactivation_graph(acts_tr, TAU)
    comms_tr, _ = communities(G_tr, s)
    nodes = np.array(list(G_tr.nodes()))
    base, drops = make_drop_fn(trained, Xte, yte, means, mode="zero")
    out["module_ablation"] = module_ablation(comms_tr, nodes, base, drops, rng)
    out["centrality_control"] = centrality_control(trained, Xte, yte, G_tr, nodes, means, base, rng)
    out["backdoor_cleangraph"] = backdoor_clean_graph(Xtr, ytr, Xte, yte, side, s, rng)
    save_json(out, os.path.join(ROOT, "results_mnist_seeds", "per_seed", f"seed{s}", "followup.json"))
    print(s, "ok", round(base, 4))


if __name__ == "__main__":
    main(int(sys.argv[1]))
