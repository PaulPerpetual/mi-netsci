"""Co-activation graphs and the network analyses (communities, null
models, NMI, centrality)."""
import networkx as nx
import numpy as np
from sklearn.metrics import normalized_mutual_info_score


def coactivation_graph(acts, tau=0.3, density=None, method="pearson"):
    """Nodes = hidden neurons (global index), undirected edge if the
    correlation of two neurons' activations over all inputs is > tau;
    edge weight = correlation. Dead neurons (never active) are dropped.
    Only positive correlations are kept so modularity is defined.
    method: "pearson" (default) or "spearman" (Pearson on ranks; ties,
    e.g. the many exact ReLU zeros, get their average rank).
    """
    alive = np.where(acts.std(0) > 1e-8)[0]
    A = acts[:, alive]
    if method == "spearman":
        from scipy.stats import rankdata
        A = rankdata(A, axis=0)
    elif method != "pearson":
        raise ValueError(method)
    C = np.corrcoef(A.T)
    np.fill_diagonal(C, 0)
    if density is not None:
        tri = C[np.triu_indices(len(C), 1)]
        tau = max(0.0, float(np.quantile(tri, 1 - density)))
    G = nx.Graph()
    G.add_nodes_from(alive.tolist())
    ii, jj = np.where(np.triu(C > tau))
    G.add_weighted_edges_from((int(alive[i]), int(alive[j]), float(C[i, j])) for i, j in zip(ii, jj))
    return G


def communities(G, seed=0, weight="weight"):
    comms = nx.community.louvain_communities(G, weight=weight, seed=seed)
    return comms, nx.community.modularity(G, comms, weight=weight)


def null_modularity(G, n=10, seed=0):
    """Degree-preserving null model: rewire edges with double-edge swaps
    (configuration-model-like), then run Louvain. Unweighted Q."""
    Qs = []
    for k in range(n):
        H = nx.Graph(G.edges())
        H.add_nodes_from(G.nodes())
        m = H.number_of_edges()
        if m > 2:
            nx.double_edge_swap(H, nswap=5 * m, max_tries=100 * m, seed=seed + k)
        Qs.append(communities(H, seed=seed + k, weight=None)[1])
    return np.array(Qs)


def preferred_class(acts, y, n_classes=10):
    """Each neuron's favourite digit = class with the highest mean activation."""
    means = np.stack([acts[y == c].mean(0) for c in range(n_classes)])
    return means.argmax(0)


def community_labels(G, comms):
    lab = {}
    for k, c in enumerate(comms):
        for v in c:
            lab[v] = k
    nodes = sorted(G.nodes())
    return nodes, np.array([lab[v] for v in nodes])


def nmi_with_classes(G, comms, pref, n_shuffle=200, seed=0):
    """NMI between communities and neurons' preferred classes, plus a
    label-shuffling baseline (what chance alone gives)."""
    nodes, lab = community_labels(G, comms)
    cls = pref[nodes]
    nmi = normalized_mutual_info_score(lab, cls)
    rng = np.random.default_rng(seed)
    base = np.array([normalized_mutual_info_score(lab, rng.permutation(cls)) for _ in range(n_shuffle)])
    return nmi, base


def centrality_rankings(G):
    """Node rankings (most central first) for several centralities."""
    ranks = {
        "strength": nx.degree(G, weight="weight"),
        "betweenness": nx.betweenness_centrality(G, weight=None, seed=0, k=min(200, len(G))).items(),
        "pagerank": nx.pagerank(G, weight="weight").items(),
    }
    return {k: [n for n, _ in sorted(v, key=lambda t: -t[1])] for k, v in ranks.items()}
