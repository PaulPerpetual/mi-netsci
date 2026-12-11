"""Aggregate MNIST multi-seed results: mean ± std (n seeds) + error-bar figures. From the repo root:
    python results_mnist_seeds/code/aggregate.py [RUNS [OUT]]
RUNS/seedN/{main,backdoor}_mnist.json (+ RUNS/seedN/backdoor_ext.json) -> OUT/summary_mnist.json, OUT/figures/.
Defaults: RUNS = results_mnist_seeds/per_seed (as written by runall.sh), OUT = results_mnist_seeds.
"""
import glob
import os
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from common import load_json, save_json  # noqa: E402

BLUE, ORANGE, AQUA, GREY, RED, TXT = "#257de0", "#f47230", "#00b894", "#8c8c8c", "#ec4647", "#191919"
NETS = ["trained", "untrained"]
NET_KEYS = ["nodes", "n_communities", "clustering", "Q_weighted", "Q_unweighted", "Q_null_mean", "Q_excess_over_null",
            "NMI", "NMI_chance_mean", "NMI_chance_p95"]
CENTS = ["strength", "betweenness", "pagerank", "random (mean of 10)"]
RANDOM = CENTS[3]
MIN_COMMUNITY = 10
EXT_KEYS = ["trig_asr", "trig_clean", "rand_asr", "rand_clean"]


def ms(x) -> dict:
    """Mean, sample SD and the values (rounded to 4 decimals)."""
    x = np.asarray(x, float)
    return dict(mean=float(x.mean()), std=float(x.std(ddof=1)), values=x.round(4).tolist())


def load_runs(runs: str) -> tuple[list[int], list[dict], list[dict], list[dict]]:
    """Seeds with a backdoor result, their main and backdoor results, and the backdoor_ext results that exist."""
    seeds = sorted(int(d.split("seed")[-1]) for d in glob.glob(f"{runs}/seed*")
                   if os.path.exists(f"{d}/backdoor_mnist.json"))
    M = [load_json(f"{runs}/seed{s}/main_mnist.json") for s in seeds]
    B = [load_json(f"{runs}/seed{s}/backdoor_mnist.json") for s in seeds]
    E = [load_json(f"{runs}/seed{s}/backdoor_ext.json") for s in seeds if os.path.exists(f"{runs}/seed{s}/backdoor_ext.json")]
    return seeds, M, B, E


def ablation_curves(M: list[dict]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Ablated fractions and accuracy curves, shape (n_seeds, n_fractions), per centrality."""
    return np.array(M[0]["ablation"]["fractions"]), {c: np.array([m["ablation"][c] for m in M]) for c in CENTS}


def backdoor_curves(B: list[dict]) -> tuple[list[int], dict[str, np.ndarray]]:
    """k (number of top trigger neurons ablated) and attack success / clean accuracy, shape (n_seeds, n_k)."""
    ks = [c["k"] for c in B[0]["ablate_top_trigger_neurons"]]
    return ks, {k: np.array([[c[k] for c in b["ablate_top_trigger_neurons"]] for b in B])
                for k in ["attack_success", "clean_acc"]}


def summarise(seeds: list[int], M: list[dict], B: list[dict]) -> dict:
    n = len(seeds)
    S: dict[str, Any] = {"seeds": seeds, "n": n, "setup": "MNIST, MLP 128-128 (sklearn, ReLU, Adam), co-activation graph on 10k test images"}
    S["test_accuracy"] = ms([m["test_accuracy"] for m in M])
    for net in NETS:
        S[net] = {k: ms([m[net][k] for m in M]) for k in NET_KEYS}
    S["paired_diff_trained_minus_untrained"] = {k: ms([m["trained"][k] - m["untrained"][k] for m in M])
                                                for k in ["Q_unweighted", "Q_excess_over_null", "NMI"]}
    S["tau_graph"] = {k: ms([m["trained_tau_graph"][k] for m in M]) for k in ["nodes", "edges", "n_communities", "Q"]}
    taus = [r["tau"] for r in M[0]["threshold_sensitivity"]]

    def at_tau(m: dict, t: float) -> dict:
        return [r for r in m["threshold_sensitivity"] if r["tau"] == t][0]

    S["threshold_sensitivity"] = [{"tau": t, **{k: ms([at_tau(m, t)[k] for m in M]) for k in ["edges", "Q", "NMI", "NMI_chance"]}}
                                  for t in taus]
    fr, abl = ablation_curves(M)
    S["ablation"] = {"fractions": fr.tolist(),
                     **{c: {"mean": abl[c].mean(0).tolist(), "std": abl[c].std(0, ddof=1).tolist()} for c in CENTS}}
    S["ablation_auc_drop_vs_random"] = {c: ms([np.trapezoid(r - a, fr) / fr[-1] for a, r in zip(abl[c], abl[RANDOM])])
                                        for c in CENTS[:3]}
    i30 = int(np.argmin(abs(fr - 0.3)))
    S["ablation_acc_at_30pct"] = {c: ms(abl[c][:, i30]) for c in CENTS}
    S["community_ablation"] = community_ablation_summary(M)
    S["backdoor"] = backdoor_summary(B)
    return S


def community_ablation_summary(M: list[dict]) -> dict:
    """Per community: max drop on one digit vs random same-size sets (communities >= MIN_COMMUNITY neurons)."""
    ca = [(c["max_drop"], c["random_max_drop_mean"], c["size"]) for m in M for c in m["community_ablation"]]
    ca_big = [x for x in ca if x[2] >= MIN_COMMUNITY]

    def per_seed_mean(m: dict, key: str) -> float:
        return np.mean([c[key] for c in m["community_ablation"] if c["size"] >= MIN_COMMUNITY])

    return dict(n_communities_total=len(ca), n_size_ge10=len(ca_big),
                max_drop_community=ms([x[0] for x in ca_big]), max_drop_random_same_size=ms([x[1] for x in ca_big]),
                share_communities_max_drop_ge_80pp=float(np.mean([x[0] >= 0.8 for x in ca_big])),
                per_seed_mean_max_drop=ms([per_seed_mean(m, "max_drop") for m in M]),
                per_seed_mean_random=ms([per_seed_mean(m, "random_max_drop_mean") for m in M]))


def backdoor_summary(B: list[dict]) -> dict:
    sb: dict[str, Any] = {f"{net}_{k}": ms([b[net][k] for b in B]) for net in ["clean", "backdoored"] for k in ["clean_acc", "attack_success"]}
    ks, bc = backdoor_curves(B)
    sb["ablate_top_trigger_neurons"] = [{"k": k, "attack_success": ms(bc["attack_success"][:, i]),
                                         "clean_acc": ms(bc["clean_acc"][:, i])} for i, k in enumerate(ks)]
    for key in ["ablate_trigger_community", "ablate_random_same_size"]:
        sb[key] = {k: ms([b[key][k] for b in B]) for k in B[0][key]}
    sb["top10_in_one_community"] = ms([b["top10_trigger_neurons_by_community(overlap,size,id)"][0][0] for b in B])
    sb["silent_on_clean_active_with_trigger"] = ms([b["neurons_silent_on_clean_but_active_with_trigger"] for b in B])
    for g in ["backdoored_cleaninput", "backdoored_mixedinput", "clean_cleaninput"]:
        sb[f"Q_{g}"] = ms([b[g]["Q"] for b in B])
    return sb


def backdoor_extended_summary(E: list[dict]) -> dict:
    def arr(key: str) -> np.ndarray:
        return np.array([[r[key] for r in e["rows"]] for e in E])

    return {"n_seeds": len(E), "ks": E[0]["ks"],
            **{key: {"mean": arr(key).mean(0).tolist(), "std": arr(key).std(0, ddof=1).tolist()} for key in EXT_KEYS},
            "share_top20_in_layer2": ms([np.mean(np.array(e["layer_of_top20"]) == 2) for e in E])}


# ------------------------------------------------------------------ figures
def style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#eeeeee", lw=0.8)
    ax.set_axisbelow(True)


def bars(ax, groups, cols, labels) -> None:
    """groups: list of arrays (per-seed values); dots = seeds, bar = mean, whisker = ±1 SD"""
    rng = np.random.default_rng(0)
    for i, (v, c) in enumerate(zip(groups, cols)):
        v = np.asarray(v)
        ax.bar(i, v.mean(), 0.6, color=c, alpha=0.85, edgecolor="white", lw=2)
        ax.errorbar(i, v.mean(), v.std(ddof=1), color=TXT, capsize=4, lw=1.2)
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=10, color="white", edgecolor=TXT, lw=0.6, zorder=3)
        ax.text(i, max(v.max(), v.mean() + v.std(ddof=1)) + 0.02, f"{v.mean():.2f}±{v.std(ddof=1):.2f}", ha="center",
                fontsize=8, color=TXT)
    ax.set_xticks(range(len(groups)), labels)
    style(ax)


def band(ax, x, Y, col, **kw) -> None:
    """Mean line over seeds (rows of Y, in %) with a ±1 SD band."""
    mu, sd = Y.mean(0) * 100, Y.std(0, ddof=1) * 100
    ax.plot(x, mu, color=col, lw=2, marker="o", ms=4, **kw)
    ax.fill_between(x, mu - sd, mu + sd, color=col, alpha=0.18, lw=0)


def plot_h1_h2(M: list[dict], n: int, path: str) -> None:
    def g(net, k):
        return [m[net][k] for m in M]

    fig, axs = plt.subplots(1, 2, figsize=(8.5, 3.5))
    bars(axs[0], [g("trained", "Q_unweighted"), g("trained", "Q_null_mean"), g("untrained", "Q_unweighted"),
                  g("untrained", "Q_null_mean")],
         [BLUE, "#a9cdf5", ORANGE, "#f9c4a6"], ["trained", "trained\nnull", "untrained", "untrained\nnull"])
    axs[0].set_ylabel("modularity Q (Louvain)")
    axs[0].set_title("H1: modularity vs degree-preserving null", fontsize=10)
    bars(axs[1], [g("trained", "NMI"), g("trained", "NMI_chance_mean"), g("untrained", "NMI"),
                  g("untrained", "NMI_chance_mean")],
         [BLUE, "#cccccc", ORANGE, "#cccccc"], ["trained", "trained\nchance", "untrained", "untrained\nchance"])
    axs[1].set_ylabel("NMI (communities vs preferred digit)")
    axs[1].set_title("H2: communities vs digit classes", fontsize=10)
    fig.suptitle(f"MNIST, MLP 128-128, density 10%, mean ± SD over {n} seeds (dots = seeds)", fontsize=9, color="#666666")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_h3(M: list[dict], n: int, path: str) -> None:
    fr, abl = ablation_curves(M)
    fig, ax = plt.subplots(figsize=(5.8, 3.8))
    for c, col, lab in zip(CENTS, [BLUE, ORANGE, AQUA, GREY], ["strength", "betweenness", "PageRank", "random"]):
        band(ax, fr * 100, abl[c], col, ls="--" if lab == "random" else "-", label=lab)
    ax.set_xlabel("% of neurons ablated (most central first)")
    ax.set_ylabel("test accuracy (%)")
    ax.set_title(f"H3: centrality-targeted vs random ablation (MNIST, {n} seeds, ±1 SD)", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_h5_curve(B: list[dict], n: int, path: str) -> None:
    ks, bc = backdoor_curves(B)
    fig, ax = plt.subplots(figsize=(5.8, 3.8))
    for k, col, lab in [("attack_success", RED, "attack success (trigger → 7)"), ("clean_acc", BLUE, "clean accuracy")]:
        band(ax, ks, bc[k], col, label=lab)
    ax.set_xlabel("# top trigger neurons ablated")
    ax.set_ylabel("%")
    ax.set_ylim(0, 102)
    ax.set_title(f"H5: removing the backdoor by ablation (MNIST, {n} seeds, ±1 SD)", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_h5_community(B: list[dict], sb: dict, n: int, path: str) -> None:
    def grp(key, k):
        return [b[key][k] for b in B]

    fig, axs = plt.subplots(1, 2, figsize=(8.5, 3.5))
    for ax, k, title in [(axs[0], "attack_success", "attack success"), (axs[1], "clean_acc", "clean accuracy")]:
        bars(ax, [grp("ablate_trigger_community", k), grp("ablate_random_same_size", k)],
             [RED if k == "attack_success" else BLUE, GREY], ["trigger community", "random same size"])
        ax.set_ylim(0, 1.1)
        ax.set_title(f"{title} after ablation", fontsize=10)
    fig.suptitle(f"Ablating the community holding the top-10 trigger neurons ({sb['ablate_trigger_community']['size']['mean']:.0f}"
                 f" of 256 neurons on average) vs random same-size sets (MNIST, {n} seeds)", fontsize=9, color="#666666")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_h2_community(ca: dict, n: int, path: str) -> None:
    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    bars(ax, [ca["per_seed_mean_max_drop"]["values"], ca["per_seed_mean_random"]["values"]],
         [BLUE, GREY], ["Louvain community", "random same size"])
    ax.set_ylabel("largest drop on any single digit")
    ax.set_ylim(0, 1.1)
    ax.set_title(f"H2: community ablation is digit-specific\n(mean over communities ≥10 neurons, {n} seeds)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200)


def plot_h5_extended(E: list[dict], path: str) -> None:
    """Extended backdoor curve (backdoor_ext.py): trigger-ranked vs random k, up to 80 neurons."""
    kx = E[0]["ks"]

    def arr(key: str) -> np.ndarray:
        return np.array([[r[key] for r in e["rows"]] for e in E])

    fig, axs = plt.subplots(1, 2, figsize=(8.8, 3.6), sharey=True)
    for ax, key, title in [(axs[0], "asr", "attack success (trigger → 7)"), (axs[1], "clean", "clean accuracy")]:
        for pre, col, lab, ls in [("trig", RED if key == "asr" else BLUE, "top-k trigger neurons", "-"),
                                  ("rand", GREY, "random k neurons", "--")]:
            band(ax, kx, arr(f"{pre}_{key}"), col, ls=ls, label=lab)
        ax.set_xlabel("# neurons ablated (of 256)")
        ax.set_title(title, fontsize=10)
        ax.legend(frameon=False, fontsize=8)
        style(ax)
    axs[0].set_ylabel("%")
    axs[0].set_ylim(0, 102)
    fig.suptitle(f"H5: backdoor removal needs ~40 targeted neurons on MNIST ({len(E)} seeds, ±1 SD)", fontsize=9,
                 color="#666666")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main(runs: str, out: str) -> None:
    os.makedirs(f"{out}/figures", exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TXT,
                         "xtick.color": "#666666", "ytick.color": "#666666"})
    seeds, M, B, E = load_runs(runs)
    n = len(seeds)
    S = summarise(seeds, M, B)
    save_json(S, f"{out}/summary_mnist.json")
    plot_h1_h2(M, n, f"{out}/figures/h1_h2_modularity_nmi_mnist.png")
    plot_h3(M, n, f"{out}/figures/h3_ablation_mnist.png")
    plot_h5_curve(B, n, f"{out}/figures/h5_backdoor_ablation_mnist.png")
    plot_h5_community(B, S["backdoor"], n, f"{out}/figures/h5_trigger_community_mnist.png")
    plot_h2_community(S["community_ablation"], n, f"{out}/figures/h2_community_ablation_mnist.png")
    print("seeds", seeds)
    if E:
        S["backdoor_extended"] = backdoor_extended_summary(E)
        save_json(S, f"{out}/summary_mnist.json")
        plot_h5_extended(E, f"{out}/figures/h5_backdoor_ablation_extended_mnist.png")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results_mnist_seeds/per_seed",
         sys.argv[2] if len(sys.argv) > 2 else "results_mnist_seeds")
