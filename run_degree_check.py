"""Degree check: is the co-activation graph scale-free, and if not, what is it?

    python run_degree_check.py --data digits
    python run_degree_check.py --data mnist --hidden 128 128

For the trained and the untrained network (same density as run_main.py) it reports
1. the degree distribution: <k>, CV, k_max, <k^2>/<k>, decades spanned, and the
   same numbers for Erdos-Renyi graphs with the same N and number of edges;
2. a power-law test after Clauset, Shalizi & Newman (2009): discrete MLE with k_min
   chosen by the KS distance, a bootstrap goodness-of-fit p-value, and likelihood-ratio
   (Vuong) tests against an exponential and a log-normal tail;
3. what kind of network it is instead: clustering, path length and small-world sigma
   against ER; assortativity; C(k); and three null graphs with the same density:
   ER (no structure), configuration model (same degrees) and a random geometric
   graph (random points in d_eff dimensions, d_eff = participation ratio of the
   correlation spectrum, thresholded the same way).
Results go to results/degree_<data>.json, the figure to results/figures/degree_<data>.png.
"""
import argparse
import json
import os
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager as fm  # noqa: E402
from numpy.typing import NDArray  # noqa: E402
from scipy import optimize, special, stats  # noqa: E402

from src.graphs import coactivation_graph, communities  # noqa: E402
from src.model import forward, load_data, random_mlp, train_mlp  # noqa: E402

MIN_TAIL = 50          # Broido & Clauset (2019): fewer tail nodes give no meaningful test
NULL_KEYS = ["cv_k", "k_max_over_mean", "clustering", "path_length", "assortativity", "Q"]
DEAD_STD = 1e-8        # neurons with a smaller activation SD count as dead (as in coactivation_graph)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="digits")
    p.add_argument("--hidden", type=int, nargs="+", default=[64, 64])
    p.add_argument("--density", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-null", type=int, default=10, help="samples per null model")
    p.add_argument("--n-boot", type=int, default=200, help="bootstrap samples for the power-law p-value")
    p.add_argument("--outdir", default="results", help="folder for degree_<data>.json")
    p.add_argument("--figdir", default="results/figures", help="folder for degree_<data>.png")
    return p.parse_args(argv)


def degree_sequence(G: nx.Graph) -> NDArray[np.int_]:
    """Degrees in node order of G."""
    return np.array([d for _, d in G.degree()])


# ------------------------------------------------------------ power-law test
def pl_fit(k: NDArray[np.int_], kmin: int) -> tuple[float, float]:
    """Discrete power law P(k) = k^-alpha / zeta(alpha, kmin) on k >= kmin: MLE alpha, KS distance."""
    t = k[k >= kmin].astype(float)

    def nll(al: float) -> float:
        return len(t) * np.log(special.zeta(al, kmin)) + al * np.log(t).sum()

    al = optimize.minimize_scalar(nll, bounds=(1.01, 30), method="bounded").x
    xs = np.unique(t)
    emp = np.array([(t >= x).mean() for x in xs])                  # empirical CCDF
    fit = special.zeta(al, xs) / special.zeta(al, kmin)             # model CCDF
    return al, float(np.abs(emp - fit).max())


def pl_best(k: NDArray[np.int_], min_tail: int = MIN_TAIL) -> tuple[int, float, float] | None:
    """k_min that minimises the KS distance (Clauset et al. 2009), with at least min_tail nodes in the tail.
    Returns (k_min, alpha, KS distance), or None if no k_min leaves min_tail nodes."""
    best = None
    for kmin in np.unique(k[k > 0]):
        if (k >= kmin).sum() < min_tail:
            break
        al, D = pl_fit(k, kmin)
        if best is None or D < best[2]:
            best = (int(kmin), al, D)
    return best


def pl_sample(n: int, alpha: float, kmin: int, rng: np.random.Generator) -> NDArray[np.int_]:
    """Discrete power-law samples (continuous approximation, Clauset et al. 2009, App. D)."""
    return np.floor((kmin - 0.5) * (1 - rng.random(n)) ** (-1 / (alpha - 1)) + 0.5).astype(int)


def pl_pvalue(k: NDArray[np.int_], kmin: int, alpha: float, D: float, n_boot: int,
              rng: np.random.Generator) -> tuple[float | None, int]:
    """Semi-parametric bootstrap: share of synthetic data sets that fit worse than the data.
    Synthetic sets with too few tail nodes to fit (pl_best returns None) are skipped, not counted as fitting
    better. Returns (p-value or None if no set could be fitted, number of fitted sets)."""
    body, n, n_tail = k[k < kmin], len(k), int((k >= kmin).sum())
    worse = valid = 0
    for _ in range(n_boot):
        m = rng.binomial(n, n_tail / n)
        syn = np.concatenate([pl_sample(m, alpha, kmin, rng),
                              rng.choice(body, n - m) if len(body) else np.array([], int)])
        b = pl_best(syn)
        if b is None:
            continue
        valid += 1
        worse += b[2] >= D
    return (worse / valid if valid else None), valid


def vuong(ll_pl: NDArray[np.float64], ll_alt: NDArray[np.float64]) -> tuple[float, float]:
    """Normalised log-likelihood ratio R/(sigma sqrt n) and its two-sided p-value. > 0 favours the power law.
    If the pointwise differences have no variance (e.g. all tail degrees equal) the test is undefined:
    returns (0, 1), i.e. no evidence for either model, instead of dividing by zero."""
    d = ll_pl - ll_alt
    s = d.std() * np.sqrt(len(d))
    if s == 0:
        return 0.0, 1.0
    return float(d.sum() / s), float(special.erfc(abs(d.sum()) / (np.sqrt(2) * s)))


def tail_tests(k: NDArray[np.int_], kmin: int, alpha: float) -> dict[str, float]:
    """Vuong tests of the power-law tail against a discrete exponential and a discretised log-normal tail."""
    t = k[k >= kmin].astype(float)
    ll_pl = -alpha * np.log(t) - np.log(special.zeta(alpha, kmin))
    lam = np.log(1 + 1 / (t.mean() - kmin))                         # discrete exponential (geometric)
    ll_exp = np.log(1 - np.exp(-lam)) - lam * (t - kmin)

    def ll_ln(par: NDArray[np.float64]) -> NDArray[np.float64]:     # discretised log-normal on k >= kmin
        mu, sg = par[0], abs(par[1]) + 1e-9

        def cdf(x: NDArray[np.float64] | float) -> NDArray[np.float64]:
            return stats.norm.cdf((np.log(x) - mu) / sg)

        pk = cdf(t + 0.5) - cdf(t - 0.5)
        return np.log(np.maximum(pk, 1e-300)) - np.log(max(float(1 - cdf(kmin - 0.5)), 1e-300))

    par = optimize.minimize(lambda q: -ll_ln(q).sum(), [np.log(t).mean(), np.log(t).std() + 0.1],
                            method="Nelder-Mead").x
    R_e, p_e = vuong(ll_pl, ll_exp)
    R_l, p_l = vuong(ll_pl, ll_ln(par))
    return dict(LR_vs_exponential=R_e, p_vs_exponential=p_e, LR_vs_lognormal=R_l, p_vs_lognormal=p_l)


# ------------------------------------------------------------ graph measures
def giant(G: nx.Graph) -> nx.Graph:
    return G.subgraph(max(nx.connected_components(G), key=len)).copy()


def ck_slope(G: nx.Graph) -> float:
    """Slope of log C(k) against log k (about -1 for hierarchical networks, Ravasz & Barabasi 2003)."""
    cl = nx.clustering(G)
    k = degree_sequence(G)
    c = np.array([cl[v] for v in G])
    ok = (k >= 2) & (c > 0)
    return float(np.polyfit(np.log(k[ok]), np.log(c[ok]), 1)[0])


def summary(G: nx.Graph, seed: int) -> dict:
    """Degree statistics, clustering, path length (giant component), assortativity, Louvain Q (unweighted)."""
    k = degree_sequence(G)
    Gc = giant(G)
    return dict(N=G.number_of_nodes(), M=G.number_of_edges(), density=nx.density(G),
                mean_k=float(k.mean()), sd_k=float(k.std()), cv_k=float(k.std() / k.mean()),
                k_max=int(k.max()), k_max_over_mean=float(k.max() / k.mean()),
                kappa=float((k ** 2).mean() / k.mean()),
                clustering=nx.average_clustering(G), transitivity=nx.transitivity(G),
                path_length=nx.average_shortest_path_length(Gc), giant_share=Gc.number_of_nodes() / G.number_of_nodes(),
                assortativity=nx.degree_assortativity_coefficient(G),
                Q=communities(G, seed, weight=None)[1])


def geometric_graph(n: int, d: int, density: float, rng: np.random.Generator, n_samples: int) -> nx.Graph:
    """Random geometric graph: n random Gaussian points in d dimensions, linked when their
    correlation is in the top `density` share, exactly as coactivation_graph thresholds.
    The correlations are estimated from n_samples samples, as many as the real graph uses (the test set),
    so the null has the same sampling noise as the data and not more."""
    acts = rng.standard_normal((n_samples, d)) @ rng.standard_normal((d, n))
    return coactivation_graph(acts, density=density)


def null_graphs(G: nx.Graph, d_eff: int, rng: np.random.Generator, n_samples: int, n_null: int,
                seed: int) -> tuple[dict, dict[str, list[nx.Graph]]]:
    """n_null samples each of Barabasi-Albert, Erdos-Renyi, configuration-model and geometric graphs of the
    size of G. Returns (mean and SD of NULL_KEYS per null model, the graphs)."""
    graphs: dict[str, list[nx.Graph]] = {"ER": [], "configuration": [], "geometric": [], "BA": []}
    n, m = G.number_of_nodes(), G.number_of_edges()
    for _ in range(n_null):
        graphs["BA"].append(nx.barabasi_albert_graph(n, max(1, round(m / n)), seed=int(rng.integers(1 << 31))))
        graphs["ER"].append(nx.gnm_random_graph(n, m, seed=int(rng.integers(1 << 31))))
        H = nx.Graph(G.edges())
        H.add_nodes_from(G)
        nx.double_edge_swap(H, nswap=5 * m, max_tries=100 * m, seed=int(rng.integers(1 << 31)))
        graphs["configuration"].append(H)
        graphs["geometric"].append(geometric_graph(n, d_eff, nx.density(G), rng, n_samples))
    stats_ = {}
    for name, Gs in graphs.items():
        S = [summary(H, seed) for H in Gs]
        stats_[name] = {q: dict(mean=float(np.mean([s[q] for s in S])), std=float(np.std([s[q] for s in S])))
                        for q in NULL_KEYS}
    return stats_, graphs


def participation_ratio(acts: NDArray[np.float64]) -> float:
    """Effective dimension of the live neurons' correlation spectrum: (sum lambda)^2 / sum lambda^2."""
    alive = acts[:, acts.std(0) > DEAD_STD]
    ev = np.linalg.eigvalsh(np.corrcoef(alive.T))
    return float(ev.sum() ** 2 / (ev ** 2).sum())


def analyse_network(acts: NDArray[np.float64], args: argparse.Namespace,
                    rng: np.random.Generator) -> tuple[dict, NDArray[np.int_], dict[str, list[nx.Graph]]]:
    """All measures of one co-activation graph. Returns (results, degree sequence, null graphs)."""
    G = coactivation_graph(acts, density=args.density)
    k = degree_sequence(G)
    d_eff = participation_ratio(acts)

    r = summary(G, args.seed)
    r["decades_spanned"] = float(np.log10(k.max() / max(k[k > 0].min(), 1)))
    r["d_eff_participation_ratio"] = d_eff
    r["ck_slope"] = ck_slope(G)
    best = pl_best(k)
    if best is None:   # fewer than MIN_TAIL nodes with k > 0: no meaningful power-law test
        r["power_law"] = None
    else:
        kmin, alpha, D = best
        p_gof, n_boot_valid = pl_pvalue(k, kmin, alpha, D, args.n_boot, rng)
        r["power_law"] = dict(k_min=kmin, alpha=alpha, KS=D, n_tail=int((k >= kmin).sum()),
                              p_gof=p_gof, n_boot_valid=n_boot_valid,
                              k_max_expected_if_power_law=float(kmin * r["N"] ** (1 / (alpha - 1))),
                              **tail_tests(k, kmin, alpha))
    r["nulls"], graphs = null_graphs(G, max(2, round(d_eff)), rng, len(acts), args.n_null, args.seed)
    er = r["nulls"]["ER"]
    C_r, L_r = er["clustering"]["mean"], er["path_length"]["mean"]
    r["small_world_sigma"] = float((r["clustering"] / C_r) / (r["path_length"] / L_r))
    return r, k, graphs


# ----------------------------------------------------------------- figure (style of the report figures)
BG, INK, GREY, LIGHT, RED = "#F5F4F0", "#111111", "#7A7A7A", "#BDBDBA", "#D7261E"


def apply_report_style() -> None:
    font = next((f for f in ["Inter", "Helvetica Neue", "Helvetica", "Arial"]
                 if any(e.name == f for e in fm.fontManager.ttflist)), "DejaVu Sans")
    plt.rcParams.update({"font.family": font, "font.size": 11,
                         "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                         "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8})


def ccdf(k: NDArray[np.int_]) -> tuple[NDArray[np.int_], list[float]]:
    """Distinct positive degrees x and the share of nodes with degree >= x."""
    xs = np.unique(k[k > 0])
    return xs, [(k >= x).mean() for x in xs]


def plot_degree_distribution(ax: plt.Axes, kt: NDArray[np.int_], ku: NDArray[np.int_],
                             k_er: NDArray[np.int_]) -> None:
    """(a) P(k), linear axes, against Erdos-Renyi with the same N and M."""
    w = max(1, int(np.ceil(max(kt.max(), ku.max()) / 15)))          # about 15 bins
    bins = np.arange(0, max(kt.max(), ku.max(), k_er.max()) + w + 1, w)
    mid = bins[:-1] + w / 2
    for k, c, lw in [(ku, INK, 1.4), (kt, RED, 2.2)]:
        h, _ = np.histogram(k, bins=bins)
        ax.plot(mid, h / len(k), color=c, lw=lw, marker="o", ms=3.5)
    h, _ = np.histogram(k_er, bins=bins)
    her = h / len(k_er)
    ax.plot(mid, her, color=GREY, ls="--", lw=1.4)
    i = int(np.argmax(her))
    ax.text(mid[i] + w, her[i], "Erdős–Rényi", color=GREY, fontsize=9, va="bottom")
    ax.set_xlabel("degree k", color=GREY)
    ax.set_ylabel(f"share of neurons (bins of {w})", color=GREY)
    ax.set_title("Degree distribution", loc="left", fontweight="bold")
    ax.set_ylim(0, None)
    ax.text(0.98, 0.97, "trained", transform=ax.transAxes, color=RED, fontsize=10, ha="right", va="top",
            fontweight="bold")
    ax.text(0.98, 0.90, "untrained", transform=ax.transAxes, color=INK, fontsize=10, ha="right", va="top")


def plot_ccdf(ax: plt.Axes, kt: NDArray[np.int_], ku: NDArray[np.int_], k_er: NDArray[np.int_],
              k_ba: NDArray[np.int_]) -> None:
    """(b) CCDF on log-log axes, against a scale-free (Barabasi-Albert) and an ER graph of the same size."""
    for k, c, lw, ls, nm in [(k_ba, GREY, 1.4, "--", "Barabási–Albert (scale-free),\nsame N and mean degree"),
                             (k_er, LIGHT, 1.4, "--", "Erdős–Rényi, same N and edges"),
                             (ku, INK, 1.4, "-", None), (kt, RED, 2.2, "-", None)]:
        x, y = ccdf(k)
        ax.loglog(x, y, color=c, lw=lw, ls=ls, label=nm)
    ax.legend(loc="lower left", frameon=False, fontsize=9, labelcolor=GREY, handlelength=2.2)
    x, y = ccdf(kt)
    ax.text(x[-1] * 1.05, y[-1], "trained", color=RED, fontsize=10, va="center", fontweight="bold")
    x, y = ccdf(ku)
    ax.text(x[-1] * 1.05, y[-1], "untrained", color=INK, fontsize=10, va="center")
    ax.set_ylim(1 / (2 * len(k_ba)), 1.5)
    ax.set_xlabel("degree k", color=GREY)
    ax.set_ylabel("share of neurons with degree ≥ k", color=GREY)
    ax.set_title("Logarithmic axes: no tail", loc="left", fontweight="bold")


def plot_clustering_vs_nulls(ax: plt.Axes, trained: dict) -> None:
    """(c) clustering of the trained network against the three null graphs."""
    nl = trained["nulls"]
    vals = [trained["clustering"], nl["geometric"]["clustering"]["mean"], nl["configuration"]["clustering"]["mean"],
            nl["ER"]["clustering"]["mean"]]
    sds = [0, nl["geometric"]["clustering"]["std"], nl["configuration"]["clustering"]["std"],
           nl["ER"]["clustering"]["std"]]
    x = np.arange(4)
    ax.bar(x, vals, color=[RED, GREY, LIGHT, LIGHT], width=0.62)
    ax.errorbar(x[1:], vals[1:], yerr=sds[1:], fmt="none", ecolor=INK, lw=0.8, capsize=3)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=10, fontweight="bold", color=INK)
    ax.set_xticks(x, ["trained", f"geometric\n(d = {round(trained['d_eff_participation_ratio'])})", "same\ndegrees",
                      "Erdős–\nRényi"], fontsize=9)
    ax.set_ylabel("average clustering", color=GREY)
    ax.set_ylim(0, max(vals) * 1.25)
    ax.set_title("Clustering vs null graphs", loc="left", fontweight="bold")


def plot_degree_figure(out: dict, degrees: dict[str, NDArray[np.int_]], ref_graphs: dict[str, list[nx.Graph]],
                       args: argparse.Namespace, path: str) -> None:
    apply_report_style()
    f, axs = plt.subplots(1, 3, figsize=(13, 4.2))
    kt, ku = degrees["trained"], degrees["untrained"]
    k_er = np.concatenate([degree_sequence(H) for H in ref_graphs["ER"]])
    k_ba = np.concatenate([degree_sequence(H) for H in ref_graphs["BA"]])
    plot_degree_distribution(axs[0], kt, ku, k_er)
    plot_ccdf(axs[1], kt, ku, k_er, k_ba)
    plot_clustering_vs_nulls(axs[2], out["trained"])
    for ax in axs:
        ax.tick_params(length=3, labelsize=9)
    f.text(0.01, 0.01, f"{args.data}, MLP {'-'.join(map(str, args.hidden))}, seed {args.seed}, co-activation graph "
           f"at density {args.density:.0%}. Null graphs: same N and density, mean of {args.n_null}.",
           fontsize=8, color=GREY)
    f.tight_layout(rect=(0, 0.06, 1, 1), w_pad=2.5)
    f.savefig(path, dpi=200)


# ------------------------------------------------------------------ run
def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    os.makedirs(args.outdir, exist_ok=True)
    os.makedirs(args.figdir, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    Xtr, Xte, ytr, yte, side = load_data(args.data, args.seed)
    nets = {"trained": train_mlp(Xtr, ytr, tuple(args.hidden), args.seed),
            "untrained": random_mlp(Xtr.shape[1], tuple(args.hidden), seed=args.seed)}
    out: dict[str, Any] = {"data": args.data, "hidden": args.hidden, "density": args.density, "seed": args.seed}
    degrees: dict[str, NDArray[np.int_]] = {}
    ref_graphs: dict[str, list[nx.Graph]] | None = None
    for name, params in nets.items():   # trained first: both share one random stream, in this order
        acts, _ = forward(params, Xte)
        r, degrees[name], graphs = analyse_network(acts, args, rng)
        out[name] = r
        if name == "trained":
            ref_graphs = graphs
        print(name, json.dumps({q: v for q, v in r.items() if q != "nulls"}, indent=1))
        print(" nulls", json.dumps(r["nulls"], indent=1))

    json_path = f"{args.outdir}/degree_{args.data}.json"
    fig_path = f"{args.figdir}/degree_{args.data}.png"
    with open(json_path, "w") as fh:
        json.dump(out, fh, indent=1)
    assert ref_graphs is not None
    plot_degree_figure(out, degrees, ref_graphs, args, fig_path)
    print(f"saved {json_path} and {fig_path}")


if __name__ == "__main__":
    main()
