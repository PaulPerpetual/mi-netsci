"""Aggregate the degree check over seeds (run from the repo root after run_degree_seeds.sh):
    python results_mnist_seeds/code/agg_degree.py
Writes results_mnist_seeds/degree_summary_mnist.json, prints a table, and draws
results_mnist_seeds/figures/degree_summary_mnist.png.
"""
import os
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from common import GREY, INK, LIGHT, RED, apply_report_style, load_seed_runs, save_json  # noqa: E402

R = "results_mnist_seeds"
NETS = ["trained", "untrained"]
M = ["mean_k", "cv_k", "k_max_over_mean", "kappa", "clustering", "path_length", "assortativity", "Q",
     "small_world_sigma", "ck_slope", "d_eff_participation_ratio"]
NM = ["cv_k", "k_max_over_mean", "clustering", "path_length", "assortativity", "Q"]
NULLS = ["ER", "configuration", "geometric", "BA"]
P_LEVEL = 0.1


def ms(x) -> dict:
    """Mean and sample SD (0 for a single value)."""
    return dict(mean=float(np.mean(x)), std=float(np.std(x, ddof=1)) if len(x) > 1 else 0.0)


def f2(s: dict) -> str:
    return f"{s['mean']:.2f} ± {s['std']:.2f}"


def power_law_summary(pl: list[dict]) -> dict:
    """Counts over seeds of the power-law test outcomes (pl: seeds where the tail was large enough to test)."""
    def favoured(p: dict, alt: str, sign: int) -> bool:
        return sign * p[f"LR_vs_{alt}"] > 0 and p[f"p_vs_{alt}"] < P_LEVEL

    return dict(
        alpha=ms([p["alpha"] for p in pl]), n_tail=ms([p["n_tail"] for p in pl]),
        k_min=ms([p["k_min"] for p in pl]),
        rejected_p_lt_0_1=int(sum(p["p_gof"] < P_LEVEL for p in pl)),
        exponential_better=int(sum(favoured(p, "exponential", -1) for p in pl)),
        lognormal_better=int(sum(favoured(p, "lognormal", -1) for p in pl)),
        power_law_better=int(sum(favoured(p, "exponential", 1) or favoured(p, "lognormal", 1) for p in pl)),
        alpha_in_2_3=int(sum(2 < p["alpha"] < 3 for p in pl)), n=len(pl),
        p_gof=[p["p_gof"] for p in pl], alphas=[p["alpha"] for p in pl])


def summarise(runs: list[dict]) -> dict:
    summary: dict[str, Any] = {"seeds": [r["seed"] for r in runs]}
    for net in NETS:
        S = {m: ms([r[net][m] for r in runs]) for m in M}
        S["kappa_over_mean_k"] = ms([r[net]["kappa"] / r[net]["mean_k"] for r in runs])
        S["power_law"] = power_law_summary([r[net]["power_law"] for r in runs
                                            if r[net]["power_law"] is not None])   # None: tail too small to test
        S["nulls"] = {n: {m: ms([r[net]["nulls"][n][m]["mean"] for r in runs]) for m in NM} for n in NULLS}
        summary[net] = S

    # paired training effects, data vs geometric null
    def effect(f) -> list[float]:
        return [f(r["trained"]) - f(r["untrained"]) for r in runs]

    dQ = effect(lambda x: x["Q"])
    dQ_geo = effect(lambda x: x["nulls"]["geometric"]["Q"]["mean"])
    summary["training_effect"] = {
        "Q_data": ms(dQ), "Q_geometric_null": ms(dQ_geo),
        "C_data": ms(effect(lambda x: x["clustering"])),
        "C_geometric_null": ms(effect(lambda x: x["nulls"]["geometric"]["clustering"]["mean"])),
        "d_eff": ms(effect(lambda x: x["d_eff_participation_ratio"])),
        "share_of_Q_effect_from_geometry": ms([g / q for g, q in zip(dQ_geo, dQ)]),
        "seeds_Q_data_up": int(sum(v > 0 for v in dQ)),
        "seeds_Q_data_effect_larger_than_geometric": int(sum(a > b for a, b in zip(dQ, dQ_geo))),
    }
    return summary


def print_table(summary: dict) -> None:
    for net in NETS:
        S = summary[net]
        print(f"\n== {net}")
        print("  data:", ", ".join(f"{m}={f2(S[m])}" for m in M), f"<k2>/<k>^2={f2(S['kappa_over_mean_k'])}")
        pl = S["power_law"]
        print(f"  power law: alpha={f2(pl['alpha'])}, tail={f2(pl['n_tail'])}; rejected (p<0.1) in "
              f"{pl['rejected_p_lt_0_1']}/{pl['n']}; exponential better {pl['exponential_better']}, log-normal better "
              f"{pl['lognormal_better']}, power law better {pl['power_law_better']}; alpha in (2,3): {pl['alpha_in_2_3']}")
        print("    p_gof:", [round(p, 3) for p in pl["p_gof"]])
        for n, v in S["nulls"].items():
            print(f"  {n:13s}", ", ".join(f"{m}={f2(v[m])}" for m in NM))
    print("\n== training effect (trained - untrained, paired by seed)")
    for k, v in summary["training_effect"].items():
        print(f"  {k}: {f2(v) if isinstance(v, dict) else v}")


# ------------------------------------------------------------------ figure, style of the report figures
def dots(ax, cols, labels, colors, ylab, title, rng, fmt="{:.2f}"):
    """One dot per seed, a line at the mean."""
    for i, (vals, c) in enumerate(zip(cols, colors)):
        v = np.asarray(vals)
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=22, color=c, alpha=0.75, lw=0, zorder=3)
        ax.plot([i - 0.25, i + 0.25], [v.mean()] * 2, color=INK, lw=1.6, zorder=4)
        ax.text(i + 0.3, v.mean(), fmt.format(v.mean()), fontsize=9, va="center", color=INK)
    ax.set_xticks(range(len(cols)), labels, fontsize=9)
    ax.set_xlim(-0.5, len(cols) - 0.2)
    ax.set_ylabel(ylab, color=GREY)
    ax.set_title(title, loc="left", fontweight="bold")
    ax.tick_params(length=3, labelsize=9)


def plot_summary(runs: list[dict], seeds: list[int], path: str) -> None:
    apply_report_style()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.2))
    rng = np.random.default_rng(0)

    def g(net, k):
        return [r[net][k] for r in runs]

    def gn(net, n, k):
        return [r[net]["nulls"][n][k]["mean"] for r in runs]

    dots(axs[0], [g("trained", "k_max_over_mean"), g("untrained", "k_max_over_mean"),
                  gn("trained", "ER", "k_max_over_mean"), gn("trained", "BA", "k_max_over_mean")],
         ["trained", "untrained", "Erdős–\nRényi", "Barabási–\nAlbert"], [RED, INK, LIGHT, GREY],
         "largest degree / mean degree", "No hubs", rng)
    axs[0].set_ylim(0, None)
    dots(axs[1], [g("trained", "clustering"), gn("trained", "geometric", "clustering"),
                  gn("trained", "configuration", "clustering"), gn("trained", "ER", "clustering")],
         ["trained", "geometric", "same\ndegrees", "Erdős–\nRényi"], [RED, GREY, LIGHT, LIGHT],
         "average clustering", "Clustering vs null graphs", rng)
    axs[1].set_ylim(0, None)
    ax = axs[2]
    for x0, x1, c, lab in [(g("untrained", "Q"), g("trained", "Q"), RED, "co-activation graph"),
                           (gn("untrained", "geometric", "Q"), gn("trained", "geometric", "Q"), GREY, "geometric null")]:
        for a0, a1 in zip(x0, x1):
            ax.plot([0, 1], [a0, a1], color=c, lw=0.8, alpha=0.45)
        ax.plot([0, 1], [np.mean(x0), np.mean(x1)], color=c, lw=2.4, marker="o", ms=6)
        ax.text(1.06, np.mean(x1), lab, color=c, fontsize=10, va="center", fontweight="bold" if c == RED else None)
    ax.set_xticks([0, 1], ["untrained", "trained"])
    ax.set_xlim(-0.15, 1.75)
    ax.set_ylabel("modularity Q (Louvain)", color=GREY)
    ax.set_title("Training effect on Q", loc="left", fontweight="bold")
    ax.tick_params(length=3, labelsize=9)
    ax.set_ylim(0, None)
    fig.text(0.01, 0.01, f"MNIST, MLP 128-128, seeds {min(seeds)}–{max(seeds)} (one dot or thin line per seed; bar or "
             "thick line: mean). Co-activation graphs at density 10 %; null graphs with the same N and density.",
             fontsize=8, color=GREY)
    fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=2.5)
    fig.savefig(path, dpi=200)


def main() -> None:
    runs = load_seed_runs("degree_mnist.json", R)
    seeds = [r["seed"] for r in runs]
    print(f"{len(runs)} seeds: {seeds}")
    summary = summarise(runs)
    save_json(summary, f"{R}/degree_summary_mnist.json")
    print_table(summary)
    plot_summary(runs, seeds, f"{R}/figures/degree_summary_mnist.png")
    print(f"\nsaved {R}/degree_summary_mnist.json and {R}/figures/degree_summary_mnist.png")


if __name__ == "__main__":
    main()
