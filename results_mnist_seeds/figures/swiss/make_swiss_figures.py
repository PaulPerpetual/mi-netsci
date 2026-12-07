import sys, json, glob, os
sys.path.insert(0, "/home/claude/mnistfig")
import numpy as np, networkx as nx
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in glob.glob("/home/claude/fonts/inter/extras/ttf/Inter-*.ttf"): fm.fontManager.addfont(f)
BG, INK, GREY, LIGHT, RED = "#F5F4F0", "#111111", "#7A7A7A", "#BDBDBA", "#D7261E"
plt.rcParams.update({"font.family": "Inter", "font.size": 13, "axes.edgecolor": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8})
OUT = "/home/claude/swissfig/out"; os.makedirs(OUT, exist_ok=True)
R = "/mnt/project-files/mi-netsci/results_mnist_seeds"
S = json.load(open(f"{R}/summary_mnist.json"))
DPI = 200
def fig(w, h, **k): return plt.subplots(figsize=(w / DPI * 2, h / DPI * 2), **k)  # saved at DPI -> 2x px

# H1/H2 bars
f, axs = fig(1056, 500, ncols=2)
def bars(ax, labels, vals, sds, cols, title, ylab):
    x = np.arange(len(vals))
    ax.bar(x, vals, color=cols, width=0.62, yerr=sds, error_kw=dict(ecolor=INK, lw=0.8, capsize=3))
    for i, v in enumerate(vals): ax.text(i, v + (sds[i] or 0) + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=12, fontweight="bold", color=INK)
    ax.set_xticks(x, labels); ax.set_title(title, loc="left", fontsize=14, fontweight="bold", pad=14)
    ax.set_ylabel(ylab, fontsize=11, color=GREY); ax.tick_params(length=3, labelsize=11)
t, u = S["trained"], S["untrained"]
bars(axs[0], ["trained", "untrained", "null"], [t["Q_unweighted"]["mean"], u["Q_unweighted"]["mean"], t["Q_null_mean"]["mean"]],
     [t["Q_unweighted"]["std"], u["Q_unweighted"]["std"], t["Q_null_mean"]["std"]], [RED, INK, LIGHT], "H1  Modularity Q", "Q (Louvain, density 10%)")
bars(axs[1], ["trained", "untrained", "chance"], [t["NMI"]["mean"], u["NMI"]["mean"], t["NMI_chance_mean"]["mean"]],
     [t["NMI"]["std"], u["NMI"]["std"], t["NMI_chance_mean"]["std"]], [RED, INK, LIGHT], "H2  Modules vs digits", "NMI")
axs[0].set_ylim(0, 0.6); axs[1].set_ylim(0, 0.7)
f.tight_layout(w_pad=3); f.savefig(f"{OUT}/h1h2.png", dpi=DPI); plt.close(f)

# H3 curves
A = S["ablation"]; fr = np.array(A["fractions"]) * 100
f, ax = fig(960, 600)
spec = [("random (mean of 10)", "random", GREY, "--", 1.6), ("betweenness", "betweenness", LIGHT, "-", 1.6),
        ("pagerank", "PageRank", INK, "-", 1.6), ("strength", "strength", RED, "-", 2.4)]
for k, lab, c, ls, lw in spec:
    m, s = np.array(A[k]["mean"]) * 100, np.array(A[k]["std"]) * 100
    ax.plot(fr, m, color=c, ls=ls, lw=lw)
    if k in ("strength", "random (mean of 10)"): ax.fill_between(fr, m - s, m + s, color=c, alpha=0.12, lw=0)
    ax.text(fr[-1] + 1, m[-1], lab, va="center", fontsize=11, color=INK if c != LIGHT else GREY)
ax.set_xlim(0, 60); ax.set_xticks([0, 10, 20, 30, 40, 50]); ax.set_ylim(40, 100)
ax.set_xlabel("% of neurons removed, most central first", fontsize=11, color=GREY); ax.set_ylabel("test accuracy (%)", fontsize=11, color=GREY)
ax.tick_params(length=3, labelsize=11); f.tight_layout(); f.savefig(f"{OUT}/h3.png", dpi=DPI); plt.close(f)

# backdoor curve
E = [json.load(open(p)) for p in sorted(glob.glob(f"{R}/per_seed/seed*/backdoor_ext.json"))]
ks = np.array(E[0]["ks"])
get = lambda key: np.array([[r[key] for r in e["rows"]] for e in E]) * 100
ta, ra, tc = get("trig_asr"), get("rand_asr"), get("trig_clean")
f, ax = fig(1000, 560)
ax.plot(ks, ra.mean(0), color=GREY, ls="--", lw=1.6); ax.text(ks[-1] + 2, ra.mean(0)[-1], "random neurons", va="center", fontsize=11, color=GREY)
ax.plot(ks, tc.mean(0), color=INK, lw=1.4); ax.text(ks[-1] + 2, tc.mean(0)[-1], "clean accuracy", va="center", fontsize=11)
m, s = ta.mean(0), ta.std(0, ddof=1)
ax.fill_between(ks, np.clip(m - s, 0, 100), np.minimum(m + s, 100), color=RED, alpha=0.12, lw=0)
ax.plot(ks, m, color=RED, lw=2.4); ax.text(32, 40, "trigger neurons", fontsize=11, color=RED, fontweight="bold")
ax.set_xlim(0, 105); ax.set_xticks([0, 20, 40, 60, 80]); ax.set_ylim(0, 104)
ax.set_xlabel("neurons removed (of 256)", fontsize=11, color=GREY); ax.set_ylabel("attack success (%)", fontsize=11, color=GREY)
ax.tick_params(length=3, labelsize=11); f.tight_layout(); f.savefig(f"{OUT}/backdoor.png", dpi=DPI); plt.close(f)

# trigger example + graph (seed 0)
from src.model import load_data, add_trigger, train_mlp, forward
from src.graphs import coactivation_graph, communities
Xtr, Xte, ytr, yte, side = load_data("mnist", 0)
i = int(np.where(yte == 3)[0][0])
pair = [Xte[i], add_trigger(Xte[i:i+1], side)[0]]
f, axs = fig(720, 400, ncols=2)
for ax, img, lab in zip(axs, pair, ["model says 3", "model says 7"]):
    ax.imshow(1 - img.reshape(28, 28), cmap="gray", vmin=0, vmax=1); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(True); sp.set_color(INK); sp.set_linewidth(0.8)
    ax.set_title(lab, fontsize=14, fontweight="bold", color=RED if "7" in lab else INK, loc="left", pad=10)
f.tight_layout(w_pad=3); f.savefig(f"{OUT}/trigger.png", dpi=DPI); plt.close(f)

params = train_mlp(Xtr, ytr, (128, 128), 0)
acts, _ = forward(params, Xte)
G = coactivation_graph(acts, 0.3)
comms, Q = communities(G, 0)
print("nodes", G.number_of_nodes(), "edges", G.number_of_edges(), "comms", len(comms), "Q", Q)
H = G.subgraph(max(nx.connected_components(G), key=len))
pos = nx.spring_layout(H, seed=1, weight="weight")
order = sorted(range(len(comms)), key=lambda k: -len(comms[k]))
shades = [RED, INK, "#4D4D4D", GREY, "#A3A3A0", LIGHT, "#D6D5D1", "#D6D5D1"]
lab = {v: shades[min(order.index(k), len(shades) - 1)] for k, c in enumerate(comms) for v in c}
f, ax = fig(760, 760)
nx.draw_networkx_edges(H, pos, alpha=0.05, edge_color=INK, width=0.5, ax=ax)
nx.draw_networkx_nodes(H, pos, node_size=16, node_color=[lab[v] for v in H], linewidths=0, ax=ax)
ax.axis("off"); f.tight_layout(pad=0.2); f.savefig(f"{OUT}/graph.png", dpi=DPI); plt.close(f)
