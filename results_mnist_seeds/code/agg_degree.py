"""Aggregate the degree check over seeds (run from the repo root after run_degree_seeds.sh):
    python results_mnist_seeds/code/agg_degree.py
Writes results_mnist_seeds/degree_summary_mnist.json, prints a table, and draws
results_mnist_seeds/figures/degree_summary_mnist.png.
"""
import glob, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager as fm

R = "results_mnist_seeds"
files = sorted(glob.glob(f"{R}/per_seed/seed*/degree_mnist.json"), key=lambda p: int(p.split("seed")[-1].split("/")[0]))
runs = [json.load(open(p)) for p in files]
seeds = [r["seed"] for r in runs]
print(f"{len(runs)} seeds: {seeds}")

M = ["mean_k", "cv_k", "k_max_over_mean", "kappa", "clustering", "path_length", "assortativity", "Q",
     "small_world_sigma", "ck_slope", "d_eff_participation_ratio"]
NM = ["cv_k", "k_max_over_mean", "clustering", "path_length", "assortativity", "Q"]
ms = lambda x: dict(mean=float(np.mean(x)), std=float(np.std(x, ddof=1)) if len(x) > 1 else 0.0)

summary = {"seeds": seeds}
for net in ["trained", "untrained"]:
    S = {m: ms([r[net][m] for r in runs]) for m in M}
    S["kappa_over_mean_k"] = ms([r[net]["kappa"] / r[net]["mean_k"] for r in runs])
    pl = [r[net]["power_law"] for r in runs if r[net]["power_law"] is not None]   # None: tail too small to test
    S["power_law"] = dict(
        alpha=ms([p["alpha"] for p in pl]), n_tail=ms([p["n_tail"] for p in pl]),
        k_min=ms([p["k_min"] for p in pl]),
        rejected_p_lt_0_1=int(sum(p["p_gof"] < 0.1 for p in pl)),
        exponential_better=int(sum(p["LR_vs_exponential"] < 0 and p["p_vs_exponential"] < 0.1 for p in pl)),
        lognormal_better=int(sum(p["LR_vs_lognormal"] < 0 and p["p_vs_lognormal"] < 0.1 for p in pl)),
        power_law_better=int(sum((p["LR_vs_exponential"] > 0 and p["p_vs_exponential"] < 0.1) or
                                 (p["LR_vs_lognormal"] > 0 and p["p_vs_lognormal"] < 0.1) for p in pl)),
        alpha_in_2_3=int(sum(2 < p["alpha"] < 3 for p in pl)), n=len(pl),
        p_gof=[p["p_gof"] for p in pl], alphas=[p["alpha"] for p in pl])
    S["nulls"] = {n: {m: ms([r[net]["nulls"][n][m]["mean"] for r in runs]) for m in NM}
                  for n in ["ER", "configuration", "geometric", "BA"]}
    summary[net] = S
# paired training effects, data vs geometric null
d = lambda f: [f(r["trained"]) - f(r["untrained"]) for r in runs]
summary["training_effect"] = {
    "Q_data": ms(d(lambda x: x["Q"])), "Q_geometric_null": ms(d(lambda x: x["nulls"]["geometric"]["Q"]["mean"])),
    "C_data": ms(d(lambda x: x["clustering"])), "C_geometric_null": ms(d(lambda x: x["nulls"]["geometric"]["clustering"]["mean"])),
    "d_eff": ms(d(lambda x: x["d_eff_participation_ratio"])),
    "share_of_Q_effect_from_geometry": ms([g / q for g, q in zip(d(lambda x: x["nulls"]["geometric"]["Q"]["mean"]),
                                                                 d(lambda x: x["Q"]))]),
    "seeds_Q_data_up": int(sum(v > 0 for v in d(lambda x: x["Q"]))),
    "seeds_Q_data_effect_larger_than_geometric": int(sum(a > b for a, b in zip(
        d(lambda x: x["Q"]), d(lambda x: x["nulls"]["geometric"]["Q"]["mean"])))),
}
json.dump(summary, open(f"{R}/degree_summary_mnist.json", "w"), indent=1)

f2 = lambda s: f"{s['mean']:.2f} ± {s['std']:.2f}"
for net in ["trained", "untrained"]:
    S = summary[net]
    print(f"\n== {net}")
    print("  data:", ", ".join(f"{m}={f2(S[m])}" for m in M), f"<k2>/<k>^2={f2(S['kappa_over_mean_k'])}")
    pl = S["power_law"]
    print(f"  power law: alpha={f2(pl['alpha'])}, tail={f2(pl['n_tail'])}; rejected (p<0.1) in {pl['rejected_p_lt_0_1']}/{pl['n']}; "
          f"exponential better {pl['exponential_better']}, log-normal better {pl['lognormal_better']}, "
          f"power law better {pl['power_law_better']}; alpha in (2,3): {pl['alpha_in_2_3']}")
    print("    p_gof:", [round(p, 3) for p in pl["p_gof"]])
    for n, v in S["nulls"].items():
        print(f"  {n:13s}", ", ".join(f"{m}={f2(v[m])}" for m in NM))
print("\n== training effect (trained - untrained, paired by seed)")
for k, v in summary["training_effect"].items():
    print(f"  {k}: {f2(v) if isinstance(v, dict) else v}")

# ------------------------------------------------------------------ figure, style of the report figures
FONT = next((f for f in ["Inter", "Helvetica Neue", "Helvetica", "Arial"]
             if any(e.name == f for e in fm.fontManager.ttflist)), "DejaVu Sans")
BG, INK, GREY, LIGHT, RED = "#F5F4F0", "#111111", "#7A7A7A", "#BDBDBA", "#D7261E"
plt.rcParams.update({"font.family": FONT, "font.size": 11, "axes.edgecolor": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "figure.facecolor": BG, "axes.facecolor": BG,
                     "savefig.facecolor": BG, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8})
os.makedirs(f"{R}/figures", exist_ok=True)
fig, axs = plt.subplots(1, 3, figsize=(13, 4.2))
rng = np.random.default_rng(0)


def dots(ax, cols, labels, colors, ylab, title, fmt="{:.2f}"):
    for i, (vals, c) in enumerate(zip(cols, colors)):
        v = np.asarray(vals)
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=22, color=c, alpha=0.75, lw=0, zorder=3)
        ax.plot([i - 0.25, i + 0.25], [v.mean()] * 2, color=INK, lw=1.6, zorder=4)
        ax.text(i + 0.3, v.mean(), fmt.format(v.mean()), fontsize=9, va="center", color=INK)
    ax.set_xticks(range(len(cols)), labels, fontsize=9)
    ax.set_xlim(-0.5, len(cols) - 0.2)
    ax.set_ylabel(ylab, color=GREY); ax.set_title(title, loc="left", fontweight="bold")
    ax.tick_params(length=3, labelsize=9)


g = lambda net, k: [r[net][k] for r in runs]
gn = lambda net, n, k: [r[net]["nulls"][n][k]["mean"] for r in runs]
dots(axs[0], [g("trained", "k_max_over_mean"), g("untrained", "k_max_over_mean"),
              gn("trained", "ER", "k_max_over_mean"), gn("trained", "BA", "k_max_over_mean")],
     ["trained", "untrained", "Erdős–\nRényi", "Barabási–\nAlbert"], [RED, INK, LIGHT, GREY],
     "largest degree / mean degree", "No hubs")
axs[0].set_ylim(0, None)
dots(axs[1], [g("trained", "clustering"), gn("trained", "geometric", "clustering"),
              gn("trained", "configuration", "clustering"), gn("trained", "ER", "clustering")],
     ["trained", "geometric", "same\ndegrees", "Erdős–\nRényi"], [RED, GREY, LIGHT, LIGHT],
     "average clustering", "Clustering vs null graphs")
axs[1].set_ylim(0, None)
ax = axs[2]
for x0, x1, c, lab in [(g("untrained", "Q"), g("trained", "Q"), RED, "co-activation graph"),
                       (gn("untrained", "geometric", "Q"), gn("trained", "geometric", "Q"), GREY, "geometric null")]:
    for a0, a1 in zip(x0, x1):
        ax.plot([0, 1], [a0, a1], color=c, lw=0.8, alpha=0.45)
    ax.plot([0, 1], [np.mean(x0), np.mean(x1)], color=c, lw=2.4, marker="o", ms=6)
    ax.text(1.06, np.mean(x1), lab, color=c, fontsize=10, va="center", fontweight="bold" if c == RED else None)
ax.set_xticks([0, 1], ["untrained", "trained"]); ax.set_xlim(-0.15, 1.75)
ax.set_ylabel("modularity Q (Louvain)", color=GREY); ax.set_title("Training effect on Q", loc="left", fontweight="bold")
ax.tick_params(length=3, labelsize=9); ax.set_ylim(0, None)
fig.text(0.01, 0.01, f"MNIST, MLP 128-128, seeds {min(seeds)}–{max(seeds)} (one dot or thin line per seed; bar or thick line: mean). "
         "Co-activation graphs at density 10 %; null graphs with the same N and density.", fontsize=8, color=GREY)
fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=2.5)
fig.savefig(f"{R}/figures/degree_summary_mnist.png", dpi=200)
print(f"\nsaved {R}/degree_summary_mnist.json and {R}/figures/degree_summary_mnist.png")
