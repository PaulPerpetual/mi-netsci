"""Aggregate MNIST multi-seed results: mean ± std (n seeds) + error-bar figures."""
import json, glob, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNS, OUT = sys.argv[1], sys.argv[2]
os.makedirs(f"{OUT}/figures", exist_ok=True)
seeds = sorted(int(d.split("seed")[-1]) for d in glob.glob(f"{RUNS}/seed*")
               if os.path.exists(f"{d}/results/backdoor_mnist.json"))
M = [json.load(open(f"{RUNS}/seed{s}/results/main_mnist.json")) for s in seeds]
B = [json.load(open(f"{RUNS}/seed{s}/results/backdoor_mnist.json")) for s in seeds]
n = len(seeds)
BLUE, ORANGE, AQUA, GREY, RED, TXT = "#257de0", "#f47230", "#00b894", "#8c8c8c", "#ec4647", "#191919"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TXT,
                     "xtick.color": "#666666", "ytick.color": "#666666"})

def ms(x):
    x = np.asarray(x, float); return dict(mean=float(x.mean()), std=float(x.std(ddof=1)), values=x.round(4).tolist())

S = {"seeds": seeds, "n": n, "setup": "MNIST, MLP 128-128 (sklearn, ReLU, Adam), co-activation graph on 10k test images"}
S["test_accuracy"] = ms([m["test_accuracy"] for m in M])
for net in ["trained", "untrained"]:
    S[net] = {k: ms([m[net][k] for m in M]) for k in
              ["nodes", "n_communities", "clustering", "Q_weighted", "Q_unweighted", "Q_null_mean",
               "Q_excess_over_null", "NMI", "NMI_chance_mean", "NMI_chance_p95"]}
S["paired_diff_trained_minus_untrained"] = {k: ms([m["trained"][k] - m["untrained"][k] for m in M])
                                            for k in ["Q_unweighted", "Q_excess_over_null", "NMI"]}
S["tau_graph"] = {k: ms([m["trained_tau_graph"][k] for m in M]) for k in ["nodes", "edges", "n_communities", "Q"]}
taus = [r["tau"] for r in M[0]["threshold_sensitivity"]]
S["threshold_sensitivity"] = [{"tau": t, **{k: ms([[r for r in m["threshold_sensitivity"] if r["tau"] == t][0][k] for m in M])
                                for k in ["edges", "Q", "NMI", "NMI_chance"]}} for t in taus]
fr = np.array(M[0]["ablation"]["fractions"])
cents = ["strength", "betweenness", "pagerank", "random (mean of 10)"]
abl = {c: np.array([m["ablation"][c] for m in M]) for c in cents}
S["ablation"] = {"fractions": fr.tolist(), **{c: {"mean": abl[c].mean(0).tolist(), "std": abl[c].std(0, ddof=1).tolist()} for c in cents}}
S["ablation_auc_drop_vs_random"] = {c: ms([np.trapezoid(r - a, fr) / fr[-1] for a, r in zip(abl[c], abl["random (mean of 10)"])])
                                    for c in cents[:3]}
i30 = int(np.argmin(abs(fr - 0.3)))
S["ablation_acc_at_30pct"] = {c: ms(abl[c][:, i30]) for c in cents}
# community ablation: per community, max drop on one digit vs random same-size sets
ca = [(c["max_drop"], c["random_max_drop_mean"], c["size"]) for m in M for c in m["community_ablation"]]
ca_big = [x for x in ca if x[2] >= 10]
S["community_ablation"] = dict(n_communities_total=len(ca), n_size_ge10=len(ca_big),
    max_drop_community=ms([x[0] for x in ca_big]), max_drop_random_same_size=ms([x[1] for x in ca_big]),
    share_communities_max_drop_ge_80pp=float(np.mean([x[0] >= 0.8 for x in ca_big])),
    per_seed_mean_max_drop=ms([np.mean([c["max_drop"] for c in m["community_ablation"] if c["size"] >= 10]) for m in M]),
    per_seed_mean_random=ms([np.mean([c["random_max_drop_mean"] for c in m["community_ablation"] if c["size"] >= 10]) for m in M]))
# backdoor
S["backdoor"] = {f"{net}_{k}": ms([b[net][k] for b in B]) for net in ["clean", "backdoored"] for k in ["clean_acc", "attack_success"]}
ks = [c["k"] for c in B[0]["ablate_top_trigger_neurons"]]
bc = {k: np.array([[c[k] for c in b["ablate_top_trigger_neurons"]] for b in B]) for k in ["attack_success", "clean_acc"]}
S["backdoor"]["ablate_top_trigger_neurons"] = [{"k": k, "attack_success": ms(bc["attack_success"][:, i]), "clean_acc": ms(bc["clean_acc"][:, i])}
                                               for i, k in enumerate(ks)]
for key in ["ablate_trigger_community", "ablate_random_same_size"]:
    S["backdoor"][key] = {k: ms([b[key][k] for b in B]) for k in B[0][key]}
S["backdoor"]["top10_in_one_community"] = ms([b["top10_trigger_neurons_by_community(overlap,size,id)"][0][0] for b in B])
S["backdoor"]["silent_on_clean_active_with_trigger"] = ms([b["neurons_silent_on_clean_but_active_with_trigger"] for b in B])
for g in ["backdoored_cleaninput", "backdoored_mixedinput", "clean_cleaninput"]:
    S["backdoor"][f"Q_{g}"] = ms([b[g]["Q"] for b in B])
json.dump(S, open(f"{OUT}/summary_mnist.json", "w"), indent=1)

def style(ax):
    ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#eeeeee", lw=0.8); ax.set_axisbelow(True)
def bars(ax, groups, cols, labels):
    """groups: list of arrays (per-seed values); dots = seeds, bar = mean, whisker = ±1 SD"""
    rng = np.random.default_rng(0)
    for i, (v, c) in enumerate(zip(groups, cols)):
        v = np.asarray(v); ax.bar(i, v.mean(), 0.6, color=c, alpha=0.85, edgecolor="white", lw=2)
        ax.errorbar(i, v.mean(), v.std(ddof=1), color=TXT, capsize=4, lw=1.2)
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=10, color="white", edgecolor=TXT, lw=0.6, zorder=3)
        ax.text(i, max(v.max(), v.mean() + v.std(ddof=1)) + 0.02, f"{v.mean():.2f}±{v.std(ddof=1):.2f}", ha="center", fontsize=8, color=TXT)
    ax.set_xticks(range(len(groups)), labels); style(ax)

g = lambda net, k: [m[net][k] for m in M]
fig, axs = plt.subplots(1, 2, figsize=(8.5, 3.5))
bars(axs[0], [g("trained", "Q_unweighted"), g("trained", "Q_null_mean"), g("untrained", "Q_unweighted"), g("untrained", "Q_null_mean")],
     [BLUE, "#a9cdf5", ORANGE, "#f9c4a6"], ["trained", "trained\nnull", "untrained", "untrained\nnull"])
axs[0].set_ylabel("modularity Q (Louvain)"); axs[0].set_title("H1: modularity vs degree-preserving null", fontsize=10)
bars(axs[1], [g("trained", "NMI"), g("trained", "NMI_chance_mean"), g("untrained", "NMI"), g("untrained", "NMI_chance_mean")],
     [BLUE, "#cccccc", ORANGE, "#cccccc"], ["trained", "trained\nchance", "untrained", "untrained\nchance"])
axs[1].set_ylabel("NMI (communities vs preferred digit)"); axs[1].set_title("H2: communities vs digit classes", fontsize=10)
fig.suptitle(f"MNIST, MLP 128-128, density 10%, mean ± SD over {n} seeds (dots = seeds)", fontsize=9, color="#666666")
fig.tight_layout(); fig.savefig(f"{OUT}/figures/h1_h2_modularity_nmi_mnist.png", dpi=200); plt.close(fig)

fig, ax = plt.subplots(figsize=(5.8, 3.8))
for c, col, lab in zip(cents, [BLUE, ORANGE, AQUA, GREY], ["strength", "betweenness", "PageRank", "random"]):
    mu, sd = abl[c].mean(0) * 100, abl[c].std(0, ddof=1) * 100
    ax.plot(fr * 100, mu, color=col, lw=2, ls="--" if lab == "random" else "-", marker="o", ms=4, label=lab)
    ax.fill_between(fr * 100, mu - sd, mu + sd, color=col, alpha=0.18, lw=0)
ax.set_xlabel("% of neurons ablated (most central first)"); ax.set_ylabel("test accuracy (%)")
ax.set_title(f"H3: centrality-targeted vs random ablation (MNIST, {n} seeds, ±1 SD)", fontsize=10)
ax.legend(frameon=False, fontsize=8); style(ax); fig.tight_layout()
fig.savefig(f"{OUT}/figures/h3_ablation_mnist.png", dpi=200); plt.close(fig)

fig, ax = plt.subplots(figsize=(5.8, 3.8))
for k, col, lab in [("attack_success", RED, "attack success (trigger → 7)"), ("clean_acc", BLUE, "clean accuracy")]:
    mu, sd = bc[k].mean(0) * 100, bc[k].std(0, ddof=1) * 100
    ax.plot(ks, mu, color=col, lw=2, marker="o", ms=4, label=lab); ax.fill_between(ks, mu - sd, mu + sd, color=col, alpha=0.18, lw=0)
ax.set_xlabel("# top trigger neurons ablated"); ax.set_ylabel("%"); ax.set_ylim(0, 102)
ax.set_title(f"H5: removing the backdoor by ablation (MNIST, {n} seeds, ±1 SD)", fontsize=10)
ax.legend(frameon=False, fontsize=8); style(ax); fig.tight_layout()
fig.savefig(f"{OUT}/figures/h5_backdoor_ablation_mnist.png", dpi=200); plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(8.5, 3.5))
sb = S["backdoor"]
grp = lambda key, k: [b[key][k] for b in B]
for ax, k, title in [(axs[0], "attack_success", "attack success"), (axs[1], "clean_acc", "clean accuracy")]:
    bars(ax, [grp("ablate_trigger_community", k), grp("ablate_random_same_size", k)], [RED if k == "attack_success" else BLUE, GREY],
         ["trigger community", "random same size"])
    ax.set_ylim(0, 1.1); ax.set_title(f"{title} after ablation", fontsize=10)
fig.suptitle(f"Ablating the community holding the top-10 trigger neurons ({sb['ablate_trigger_community']['size']['mean']:.0f} of 256 neurons on average) vs random same-size sets (MNIST, {n} seeds)", fontsize=9, color="#666666")
fig.tight_layout(); fig.savefig(f"{OUT}/figures/h5_trigger_community_mnist.png", dpi=200); plt.close(fig)

fig, ax = plt.subplots(figsize=(4.5, 3.5))
bars(ax, [S["community_ablation"]["per_seed_mean_max_drop"]["values"], S["community_ablation"]["per_seed_mean_random"]["values"]],
     [BLUE, GREY], ["Louvain community", "random same size"])
ax.set_ylabel("largest drop on any single digit"); ax.set_ylim(0, 1.1)
ax.set_title(f"H2: community ablation is digit-specific\n(mean over communities ≥10 neurons, {n} seeds)", fontsize=10)
fig.tight_layout(); fig.savefig(f"{OUT}/figures/h2_community_ablation_mnist.png", dpi=200); plt.close(fig)
print("seeds", seeds)

# ---- extended backdoor curve (backdoor_ext.py): trigger-ranked vs random k, up to 80 neurons
E = [json.load(open(f"{RUNS}/seed{s}/backdoor_ext.json")) for s in seeds if os.path.exists(f"{RUNS}/seed{s}/backdoor_ext.json")]
if E:
    kx = E[0]["ks"]; arr = lambda key: np.array([[r[key] for r in e["rows"]] for e in E])
    S["backdoor_extended"] = {"n_seeds": len(E), "ks": kx, **{key: {"mean": arr(key).mean(0).tolist(), "std": arr(key).std(0, ddof=1).tolist()}
                              for key in ["trig_asr", "trig_clean", "rand_asr", "rand_clean"]},
                              "share_top20_in_layer2": ms([np.mean(np.array(e["layer_of_top20"]) == 2) for e in E])}
    json.dump(S, open(f"{OUT}/summary_mnist.json", "w"), indent=1)
    fig, axs = plt.subplots(1, 2, figsize=(8.8, 3.6), sharey=True)
    for ax, key, title in [(axs[0], "asr", "attack success (trigger → 7)"), (axs[1], "clean", "clean accuracy")]:
        for pre, col, lab, ls in [("trig", RED if key == "asr" else BLUE, "top-k trigger neurons", "-"), ("rand", GREY, "random k neurons", "--")]:
            mu, sd = arr(f"{pre}_{key}").mean(0) * 100, arr(f"{pre}_{key}").std(0, ddof=1) * 100
            ax.plot(kx, mu, color=col, lw=2, ls=ls, marker="o", ms=4, label=lab); ax.fill_between(kx, mu - sd, mu + sd, color=col, alpha=0.18, lw=0)
        ax.set_xlabel("# neurons ablated (of 256)"); ax.set_title(title, fontsize=10); ax.legend(frameon=False, fontsize=8); style(ax)
    axs[0].set_ylabel("%"); axs[0].set_ylim(0, 102)
    fig.suptitle(f"H5: backdoor removal needs ~40 targeted neurons on MNIST ({len(E)} seeds, ±1 SD)", fontsize=9, color="#666666")
    fig.tight_layout(); fig.savefig(f"{OUT}/figures/h5_backdoor_ablation_extended_mnist.png", dpi=200); plt.close(fig)
