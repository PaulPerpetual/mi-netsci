"""Aggregate the Pearson vs Spearman check (run from the repo root after spearman_check.py for all seeds):
    python results_mnist_seeds/code/agg_spearman.py
Writes results_mnist_seeds/spearman_summary_mnist.json, prints a table, draws
results_mnist_seeds/figures/spearman_check_mnist.png.
"""
import glob, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager as fm

R = "results_mnist_seeds"
files = sorted(glob.glob(f"{R}/per_seed/seed*/spearman_check.json"), key=lambda p: int(p.split("seed")[-1].split("/")[0]))
runs = [json.load(open(p)) for p in files]
seeds = [r["seed"] for r in runs]
print(f"{len(runs)} seeds: {seeds}")
ms = lambda x: dict(mean=float(np.mean(x)), std=float(np.std(x, ddof=1)))
f2 = lambda d: f"{d['mean']:.3f} ± {d['std']:.3f}"
METHODS = ["pearson", "spearman"]

S = {"seeds": seeds}
for net in ["trained", "untrained"]:
    S[net] = {"agreement": {k: ms([r[net]["agreement"][k] for r in runs]) for k in runs[0][net]["agreement"]}}
    for m in METHODS:
        keys = ["Q", "Q_null", "clustering", "n_communities", "NMI", "NMI_chance", "rho_strength_meanact"]
        if net == "trained":
            keys += ["top20_strength_drop", "top20_random_drop"]
        S[net][m] = {k: ms([r[net][m][k] for r in runs]) for k in keys}
        S[net][m]["Q_excess_over_null"] = ms([r[net][m]["Q"] - r[net][m]["Q_null"] for r in runs])
        if net == "trained":
            mods = [md for r in runs for md in r[net][m]["modules"]]
            S[net][m]["modules"] = dict(
                n=len(mods), size=ms([md["size"] for md in mods]),
                overall_drop=ms([md["overall_drop"] for md in mods]),
                rand_overall_drop=ms([md["rand_overall_mean"] for md in mods]),
                share_above_rand_p95=float(np.mean([md["overall_drop"] > md["rand_overall_p95"] for md in mods])),
                max_digit_drop=ms([md["max_digit_drop"] for md in mods]),
                rand_max_digit_drop=ms([md["rand_maxdigit_mean"] for md in mods]),
                share_maxdigit_above_rand_p95=float(np.mean([md["max_digit_drop"] > md["rand_maxdigit_p95"] for md in mods])))
# paired effects, per method
S["paired"] = {}
for m in METHODS:
    dq = [r["trained"][m]["Q"] - r["untrained"][m]["Q"] for r in runs]
    dn = [r["trained"][m]["NMI"] - r["untrained"][m]["NMI"] for r in runs]
    ratio = [r["trained"][m]["NMI"] / r["trained"][m]["NMI_chance"] for r in runs]
    S["paired"][m] = dict(dQ_trained_minus_untrained=ms(dq), seeds_dQ_pos=int(sum(v > 0 for v in dq)),
                          dNMI_trained_minus_untrained=ms(dn), seeds_dNMI_pos=int(sum(v > 0 for v in dn)),
                          NMI_over_chance_trained=ms(ratio),
                          seeds_NMI_above_chance_p95=int(sum(r["trained"][m]["NMI"] > r["trained"][m]["NMI_chance_p95"] for r in runs)))
dd = [r["trained"]["pearson"]["NMI"] - r["trained"]["spearman"]["NMI"] for r in runs]
S["paired"]["NMI_trained_pearson_minus_spearman"] = ms(dd)
S["paired"]["seeds_pearson_NMI_higher"] = int(sum(v > 0 for v in dd))
json.dump(S, open(f"{R}/spearman_summary_mnist.json", "w"), indent=1)

for net in ["trained", "untrained"]:
    print(f"\n== {net}   agreement:", ", ".join(f"{k}={f2(v)}" for k, v in S[net]["agreement"].items()))
    for m in METHODS:
        print(f"  {m:8s}", ", ".join(f"{k}={f2(v)}" for k, v in S[net][m].items() if k != "modules"))
        if "modules" in S[net][m]:
            md = S[net][m]["modules"]
            print(f"           modules n={md['n']}, size={f2(md['size'])}, overall drop={f2(md['overall_drop'])} vs random "
                  f"{f2(md['rand_overall_drop'])}, above random p95: {md['share_above_rand_p95']:.0%}; max-digit drop="
                  f"{f2(md['max_digit_drop'])} vs random {f2(md['rand_max_digit_drop'])}, above p95: {md['share_maxdigit_above_rand_p95']:.0%}")
print("\n== paired")
for k, v in S["paired"].items():
    print(f"  {k}: " + (", ".join(f"{a}={f2(b) if isinstance(b, dict) else b}" for a, b in v.items()) if isinstance(v, dict) and "mean" not in v
                        else (f2(v) if isinstance(v, dict) else str(v))))

# ------------------------------------------------------------------ figure, style of the report figures
FONT = next((f for f in ["Inter", "Helvetica Neue", "Helvetica", "Arial"]
             if any(e.name == f for e in fm.fontManager.ttflist)), "DejaVu Sans")
BG, INK, GREY, LIGHT, RED = "#F5F4F0", "#111111", "#7A7A7A", "#BDBDBA", "#D7261E"
plt.rcParams.update({"font.family": FONT, "font.size": 11, "axes.edgecolor": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "figure.facecolor": BG, "axes.facecolor": BG,
                     "savefig.facecolor": BG, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8})
fig, axs = plt.subplots(1, 3, figsize=(13, 4.2))
style = {"pearson": (RED, "Pearson (ours)", "bold"), "spearman": (INK, "Spearman (Horta et al.)", None)}


def paired(ax, key, title, ylab, chance=False):
    for m in METHODS:
        c, lab, fw = style[m]
        u = np.array([r["untrained"][m][key] for r in runs]); t = np.array([r["trained"][m][key] for r in runs])
        for a, b in zip(u, t):
            ax.plot([0, 1], [a, b], color=c, lw=0.8, alpha=0.35)
        ax.plot([0, 1], [u.mean(), t.mean()], color=c, lw=2.4, marker="o", ms=6)
        ax.text(1.06, t.mean(), lab, color=c, fontsize=9.5, va="center", fontweight=fw)
    if chance:
        ch = np.mean([[r[n][m]["NMI_chance"] for n in ["untrained", "trained"]] for r in runs for m in METHODS], axis=0)
        ax.plot([0, 1], ch, color=GREY, ls="--", lw=1.2)
        ax.text(1.06, ch[1], "chance", color=GREY, fontsize=9, va="center")
    ax.set_xticks([0, 1], ["untrained", "trained"]); ax.set_xlim(-0.15, 2.0); ax.set_ylim(0, None)
    ax.set_ylabel(ylab, color=GREY); ax.set_title(title, loc="left", fontweight="bold"); ax.tick_params(length=3, labelsize=9)


paired(axs[0], "Q", "H1  Modularity", "Q (Louvain, density 10 %)")
paired(axs[1], "NMI", "H2  Communities vs digits", "NMI", chance=True)
ax = axs[2]
for i, m in enumerate(METHODS):
    c, lab, fw = style[m]
    mods = [md for r in runs for md in r["trained"][m]["modules"]]
    o = np.array([md["overall_drop"] for md in mods]) * 100; rr = np.array([md["rand_overall_mean"] for md in mods]) * 100
    x0 = 2 * i
    ax.scatter(x0 + np.random.default_rng(0).uniform(-0.15, 0.15, len(o)), o, s=18, color=c, alpha=0.7, lw=0)
    ax.scatter(x0 + 0.8 + np.random.default_rng(1).uniform(-0.15, 0.15, len(rr)), rr, s=18, color=LIGHT, alpha=0.9, lw=0)
    for x, v in [(x0, o), (x0 + 0.8, rr)]:
        ax.plot([x - 0.25, x + 0.25], [v.mean()] * 2, color=INK, lw=1.6)
        ax.text(x + 0.3, v.mean(), f"{v.mean():.1f}", fontsize=9, va="center")
ax.set_xticks([0, 0.8, 2, 2.8], ["module", "random\nsame size", "module", "random\nsame size"], fontsize=9)
ax.text(0.4, -0.2, "Pearson", transform=ax.get_xaxis_transform(), ha="center", color=RED, fontsize=10, fontweight="bold")
ax.text(2.4, -0.2, "Spearman", transform=ax.get_xaxis_transform(), ha="center", color=INK, fontsize=10)
ax.set_ylabel("accuracy drop (pp), mean ablation", color=GREY); ax.set_ylim(0, None)
ax.set_title("H2  Removing one module", loc="left", fontweight="bold"); ax.tick_params(length=3, labelsize=9)
fig.text(0.01, 0.01, f"MNIST, MLP 128-128, seeds {min(seeds)}–{max(seeds)}; co-activation graphs at density 10 %, Louvain. "
         "Thin lines / dots: seeds or modules (≥ 10 neurons); thick lines: means.", fontsize=8, color=GREY)
fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=2.5)
os.makedirs(f"{R}/figures", exist_ok=True)
fig.savefig(f"{R}/figures/spearman_check_mnist.png", dpi=200)
print(f"\nsaved {R}/spearman_summary_mnist.json and {R}/figures/spearman_check_mnist.png")
