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
import argparse, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from scipy import optimize, special, stats

from src.model import load_data, train_mlp, random_mlp, forward
from src.graphs import coactivation_graph, communities

p = argparse.ArgumentParser()
p.add_argument("--data", default="digits")
p.add_argument("--hidden", type=int, nargs="+", default=[64, 64])
p.add_argument("--density", type=float, default=0.1)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--n-null", type=int, default=10, help="samples per null model")
p.add_argument("--n-boot", type=int, default=200, help="bootstrap samples for the power-law p-value")
p.add_argument("--outdir", default="results", help="folder for degree_<data>.json")
p.add_argument("--figdir", default="results/figures", help="folder for degree_<data>.png")
a = p.parse_args()
os.makedirs(a.outdir, exist_ok=True); os.makedirs(a.figdir, exist_ok=True)
rng = np.random.default_rng(a.seed)


# ------------------------------------------------------------ power-law test
def pl_fit(k, kmin):
    """Discrete power law P(k) = k^-alpha / zeta(alpha, kmin) on k >= kmin: MLE alpha, KS distance."""
    t = k[k >= kmin].astype(float)
    nll = lambda al: len(t) * np.log(special.zeta(al, kmin)) + al * np.log(t).sum()
    al = optimize.minimize_scalar(nll, bounds=(1.01, 30), method="bounded").x
    xs = np.unique(t)
    emp = np.array([(t >= x).mean() for x in xs])                  # empirical CCDF
    fit = special.zeta(al, xs) / special.zeta(al, kmin)             # model CCDF
    return al, float(np.abs(emp - fit).max())


MIN_TAIL = 50   # Broido & Clauset (2019): fewer tail nodes give no meaningful test


def pl_best(k, min_tail=MIN_TAIL):
    """k_min that minimises the KS distance (Clauset et al. 2009), with at least min_tail nodes in the tail."""
    best = None
    for kmin in np.unique(k[k > 0]):
        if (k >= kmin).sum() < min_tail:
            break
        al, D = pl_fit(k, kmin)
        if best is None or D < best[2]:
            best = (int(kmin), al, D)
    return best


def pl_sample(n, alpha, kmin, r):
    """Discrete power-law samples (continuous approximation, Clauset et al. 2009, App. D)."""
    return np.floor((kmin - 0.5) * (1 - r.random(n)) ** (-1 / (alpha - 1)) + 0.5).astype(int)


def pl_pvalue(k, kmin, alpha, D, n_boot, r):
    """Semi-parametric bootstrap: share of synthetic data sets that fit worse than the data.
    Synthetic sets with too few tail nodes to fit (pl_best returns None) are skipped, not counted as fitting
    better. Returns (p-value or None if no set could be fitted, number of fitted sets)."""
    body, n, n_tail = k[k < kmin], len(k), int((k >= kmin).sum())
    worse = valid = 0
    for _ in range(n_boot):
        m = r.binomial(n, n_tail / n)
        syn = np.concatenate([pl_sample(m, alpha, kmin, r),
                              r.choice(body, n - m) if len(body) else np.array([], int)])
        b = pl_best(syn)
        if b is None:
            continue
        valid += 1
        worse += b[2] >= D
    return (worse / valid if valid else None), valid


def vuong(ll_pl, ll_alt):
    """Normalised log-likelihood ratio R/(sigma sqrt n) and its two-sided p-value. > 0 favours the power law."""
    d = ll_pl - ll_alt
    s = d.std() * np.sqrt(len(d))
    return float(d.sum() / s), float(special.erfc(abs(d.sum()) / (np.sqrt(2) * s)))


def tail_tests(k, kmin, alpha):
    t = k[k >= kmin].astype(float)
    ll_pl = -alpha * np.log(t) - np.log(special.zeta(alpha, kmin))
    lam = np.log(1 + 1 / (t.mean() - kmin))                         # discrete exponential (geometric)
    ll_exp = np.log(1 - np.exp(-lam)) - lam * (t - kmin)

    def ll_ln(par):                                                   # discretised log-normal on k >= kmin
        mu, sg = par[0], abs(par[1]) + 1e-9
        cdf = lambda x: stats.norm.cdf((np.log(x) - mu) / sg)
        pk = cdf(t + 0.5) - cdf(t - 0.5)
        return np.log(np.maximum(pk, 1e-300)) - np.log(max(1 - cdf(kmin - 0.5), 1e-300))
    par = optimize.minimize(lambda q: -ll_ln(q).sum(), [np.log(t).mean(), np.log(t).std() + 0.1],
                            method="Nelder-Mead").x
    R_e, p_e = vuong(ll_pl, ll_exp)
    R_l, p_l = vuong(ll_pl, ll_ln(par))
    return dict(LR_vs_exponential=R_e, p_vs_exponential=p_e, LR_vs_lognormal=R_l, p_vs_lognormal=p_l)


# ------------------------------------------------------------ graph measures
def giant(G):
    return G.subgraph(max(nx.connected_components(G), key=len)).copy()


def path_length(G):
    return nx.average_shortest_path_length(giant(G))


def ck_slope(G):
    """Slope of log C(k) against log k (about -1 for hierarchical networks, Ravasz & Barabasi 2003)."""
    cl = nx.clustering(G)
    k = np.array([G.degree(v) for v in G]); c = np.array([cl[v] for v in G])
    ok = (k >= 2) & (c > 0)
    return float(np.polyfit(np.log(k[ok]), np.log(c[ok]), 1)[0])


def summary(G):
    k = np.array([d for _, d in G.degree()])
    return dict(N=G.number_of_nodes(), M=G.number_of_edges(), density=nx.density(G),
                mean_k=float(k.mean()), sd_k=float(k.std()), cv_k=float(k.std() / k.mean()),
                k_max=int(k.max()), k_max_over_mean=float(k.max() / k.mean()),
                kappa=float((k ** 2).mean() / k.mean()),
                clustering=nx.average_clustering(G), transitivity=nx.transitivity(G),
                path_length=path_length(G), giant_share=giant(G).number_of_nodes() / G.number_of_nodes(),
                assortativity=nx.degree_assortativity_coefficient(G),
                Q=communities(G, a.seed, weight=None)[1])


def geometric_graph(n, d, density, r, n_samples):
    """Random geometric graph: n random Gaussian points in d dimensions, linked when their
    correlation is in the top `density` share, exactly as coactivation_graph thresholds.
    The correlations are estimated from n_samples samples, as many as the real graph uses (the test set),
    so the null has the same sampling noise as the data and not more."""
    acts = r.standard_normal((n_samples, d)) @ r.standard_normal((d, n))
    return coactivation_graph(acts, density=density)


def nulls(G, d_eff, r, n_samples):
    out = {"ER": [], "configuration": [], "geometric": [], "BA": []}
    n, m = G.number_of_nodes(), G.number_of_edges()
    for _ in range(a.n_null):
        out["BA"].append(nx.barabasi_albert_graph(n, max(1, round(m / n)), seed=int(r.integers(1 << 31))))
        out["ER"].append(nx.gnm_random_graph(n, m, seed=int(r.integers(1 << 31))))
        H = nx.Graph(G.edges()); H.add_nodes_from(G)
        nx.double_edge_swap(H, nswap=5 * m, max_tries=100 * m, seed=int(r.integers(1 << 31)))
        out["configuration"].append(H)
        out["geometric"].append(geometric_graph(n, d_eff, nx.density(G), r, n_samples))
    keys = ["cv_k", "k_max_over_mean", "clustering", "path_length", "assortativity", "Q"]
    res = {}
    for name, Gs in out.items():
        S = [summary(H) for H in Gs]
        res[name] = {q: dict(mean=float(np.mean([s[q] for s in S])), std=float(np.std([s[q] for s in S])))
                     for q in keys}
    return res, out


# ------------------------------------------------------------------ run
Xtr, Xte, ytr, yte, side = load_data(a.data, a.seed)
nets = {"trained": train_mlp(Xtr, ytr, tuple(a.hidden), a.seed),
        "untrained": random_mlp(Xtr.shape[1], tuple(a.hidden), seed=a.seed)}
out = {"data": a.data, "hidden": a.hidden, "density": a.density, "seed": a.seed}
degrees, ref_graphs = {}, None
for name, params in nets.items():
    acts, _ = forward(params, Xte)
    G = coactivation_graph(acts, density=a.density)
    k = np.array([d for _, d in G.degree()])
    degrees[name] = k
    alive = acts[:, acts.std(0) > 1e-8]
    ev = np.linalg.eigvalsh(np.corrcoef(alive.T))
    d_eff = float(ev.sum() ** 2 / (ev ** 2).sum())                  # participation ratio

    r = summary(G)
    r["decades_spanned"] = float(np.log10(k.max() / max(k[k > 0].min(), 1)))
    r["d_eff_participation_ratio"] = d_eff
    r["ck_slope"] = ck_slope(G)
    best = pl_best(k)
    if best is None:   # fewer than MIN_TAIL nodes with k > 0: no meaningful power-law test
        r["power_law"] = None
    else:
        kmin, alpha, D = best
        p_gof, n_boot_valid = pl_pvalue(k, kmin, alpha, D, a.n_boot, rng)
        r["power_law"] = dict(k_min=kmin, alpha=alpha, KS=D, n_tail=int((k >= kmin).sum()),
                              p_gof=p_gof, n_boot_valid=n_boot_valid,
                              k_max_expected_if_power_law=float(kmin * r["N"] ** (1 / (alpha - 1))),
                              **tail_tests(k, kmin, alpha))
    r["nulls"], refs = nulls(G, max(2, round(d_eff)), rng, len(Xte))
    er = r["nulls"]["ER"]; C_r, L_r = er["clustering"]["mean"], er["path_length"]["mean"]
    r["small_world_sigma"] = float((r["clustering"] / C_r) / (r["path_length"] / L_r))
    out[name] = r
    if name == "trained":
        ref_graphs = refs
    print(name, json.dumps({q: v for q, v in r.items() if q != "nulls"}, indent=1))
    print(" nulls", json.dumps(r["nulls"], indent=1))

with open(f"{a.outdir}/degree_{a.data}.json", "w") as f:
    json.dump(out, f, indent=1)

# ----------------------------------------------------------------- figure (style of the report figures)
from matplotlib import font_manager as fm
FONT = next((f for f in ["Inter", "Helvetica Neue", "Helvetica", "Arial"]
             if any(e.name == f for e in fm.fontManager.ttflist)), "DejaVu Sans")
BG, INK, GREY, LIGHT, RED = "#F5F4F0", "#111111", "#7A7A7A", "#BDBDBA", "#D7261E"
plt.rcParams.update({"font.family": FONT, "font.size": 11,
                     "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8})
f, axs = plt.subplots(1, 3, figsize=(13, 4.2))

# (a) P(k), linear axes, against Erdos-Renyi with the same N and M
ax = axs[0]
kt, ku = degrees["trained"], degrees["untrained"]
kall = np.concatenate([[d for _, d in H.degree()] for H in ref_graphs["ER"]])
w = max(1, int(np.ceil(max(kt.max(), ku.max()) / 15)))          # about 15 bins
bins = np.arange(0, max(kt.max(), ku.max(), kall.max()) + w + 1, w)
mid = bins[:-1] + w / 2
for k, c, lw in [(ku, INK, 1.4), (kt, RED, 2.2)]:
    h, _ = np.histogram(k, bins=bins); ax.plot(mid, h / len(k), color=c, lw=lw, marker="o", ms=3.5)
h, _ = np.histogram(kall, bins=bins); her = h / len(kall)
ax.plot(mid, her, color=GREY, ls="--", lw=1.4)
i = int(np.argmax(her)); ax.text(mid[i] + w, her[i], "Erdős–Rényi", color=GREY, fontsize=9, va="bottom")
ax.set_xlabel("degree k", color=GREY); ax.set_ylabel(f"share of neurons (bins of {w})", color=GREY)
ax.set_title("Degree distribution", loc="left", fontweight="bold")
ax.set_ylim(0, None)
ax.text(0.98, 0.97, "trained", transform=ax.transAxes, color=RED, fontsize=10, ha="right", va="top", fontweight="bold")
ax.text(0.98, 0.90, "untrained", transform=ax.transAxes, color=INK, fontsize=10, ha="right", va="top")

# (b) CCDF on log-log axes, against a scale-free (Barabasi-Albert) and an ER graph of the same size
ax = axs[1]
ccdf = lambda k: (np.unique(k[k > 0]), [(k >= x).mean() for x in np.unique(k[k > 0])])
kba = np.concatenate([[d for _, d in H.degree()] for H in ref_graphs["BA"]])
for k, c, lw, ls, nm in [(kba, GREY, 1.4, "--", "Barabási–Albert (scale-free),\nsame N and mean degree"),
                         (kall, LIGHT, 1.4, "--", "Erdős–Rényi, same N and edges"),
                         (ku, INK, 1.4, "-", None), (kt, RED, 2.2, "-", None)]:
    x, y = ccdf(k); ax.loglog(x, y, color=c, lw=lw, ls=ls, label=nm)
ax.legend(loc="lower left", frameon=False, fontsize=9, labelcolor=GREY, handlelength=2.2)
x, y = ccdf(kt); ax.text(x[-1] * 1.05, y[-1], "trained", color=RED, fontsize=10, va="center", fontweight="bold")
x, y = ccdf(ku); ax.text(x[-1] * 1.05, y[-1], "untrained", color=INK, fontsize=10, va="center")
ax.set_ylim(1 / (2 * len(kba)), 1.5)
ax.set_xlabel("degree k", color=GREY); ax.set_ylabel("share of neurons with degree ≥ k", color=GREY)
ax.set_title("Logarithmic axes: no tail", loc="left", fontweight="bold")

# (c) clustering against the three null graphs
ax = axs[2]
t, nl = out["trained"], out["trained"]["nulls"]
names = ["trained", "geometric", "configuration", "Erdős–Rényi"]
vals = [t["clustering"], nl["geometric"]["clustering"]["mean"], nl["configuration"]["clustering"]["mean"],
        nl["ER"]["clustering"]["mean"]]
sds = [0, nl["geometric"]["clustering"]["std"], nl["configuration"]["clustering"]["std"], nl["ER"]["clustering"]["std"]]
x = np.arange(4)
ax.bar(x, vals, color=[RED, GREY, LIGHT, LIGHT], width=0.62)
ax.errorbar(x[1:], vals[1:], yerr=sds[1:], fmt="none", ecolor=INK, lw=0.8, capsize=3)
for i, v in enumerate(vals):
    ax.text(i, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=10, fontweight="bold", color=INK)
ax.set_xticks(x, ["trained", f"geometric\n(d = {round(t['d_eff_participation_ratio'])})", "same\ndegrees", "Erdős–\nRényi"],
              fontsize=9)
ax.set_ylabel("average clustering", color=GREY); ax.set_ylim(0, max(vals) * 1.25)
ax.set_title("Clustering vs null graphs", loc="left", fontweight="bold")
for ax in axs:
    ax.tick_params(length=3, labelsize=9)
f.text(0.01, 0.01, f"{a.data}, MLP {'-'.join(map(str, a.hidden))}, seed {a.seed}, co-activation graph at density "
       f"{a.density:.0%}. Null graphs: same N and density, mean of {a.n_null}.", fontsize=8, color=GREY)
f.tight_layout(rect=(0, 0.06, 1, 1), w_pad=2.5)
f.savefig(f"{a.figdir}/degree_{a.data}.png", dpi=200)
print(f"saved {a.outdir}/degree_{a.data}.json and {a.figdir}/degree_{a.data}.png")
