"""Safety extension: can network analysis find and remove a backdoor?

Trains a clean and a backdoored MLP (BadNets: white square -> "7"),
builds co-activation graphs on clean and on triggered inputs, looks for
"trigger neurons", and ablates them.

    python run_backdoor.py --data digits
"""
import argparse, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.model import (load_data, poison, add_trigger, train_mlp, forward,
                       accuracy, attack_success)
from src.graphs import coactivation_graph, communities

p = argparse.ArgumentParser()
p.add_argument("--data", default="digits")
p.add_argument("--hidden", type=int, nargs="+", default=[64, 64])
p.add_argument("--rate", type=float, default=0.1, help="share of poisoned training images")
p.add_argument("--tau", type=float, default=0.3)
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()
os.makedirs("results/figures", exist_ok=True)
T = 7
Xtr, Xte, ytr, yte, side = load_data(a.data, a.seed)
Xp, yp = poison(Xtr, ytr, side, T, a.rate, a.seed)
clean = train_mlp(Xtr, ytr, tuple(a.hidden), a.seed)
bad = train_mlp(Xp, yp, tuple(a.hidden), a.seed)

out = {}
for name, m in [("clean", clean), ("backdoored", bad)]:
    out[name] = dict(clean_acc=accuracy(m, Xte, yte), attack_success=attack_success(m, Xte, yte, side, T))
print(json.dumps(out, indent=1))

# ------------------------------------------- graphs: clean vs triggered input
mix = np.vstack([Xte, add_trigger(Xte, side)])          # half of the inputs carry the trigger
acts_clean, _ = forward(bad, Xte)
acts_mix, _ = forward(bad, mix)
for gname, acts in [("backdoored_cleaninput", acts_clean), ("backdoored_mixedinput", acts_mix),
                    ("clean_cleaninput", forward(clean, Xte)[0])]:
    G = coactivation_graph(acts, a.tau)
    comms, Q = communities(G, a.seed)
    out[gname] = dict(nodes=G.number_of_nodes(), edges=G.number_of_edges(), n_communities=len(comms), Q=Q)

# trigger neurons: how much more a neuron fires with the trigger than without
acts_trig, _ = forward(bad, add_trigger(Xte, side))
diff = (acts_trig.mean(0) - acts_clean.mean(0)) / (acts_clean.std(0) + acts_trig.std(0) + 1e-6)
order = np.argsort(-diff)
silent_on_clean = int(((acts_clean.max(0) < 1e-6) & (acts_trig.max(0) > 1e-6)).sum())
out["neurons_silent_on_clean_but_active_with_trigger"] = silent_on_clean

# which community of the mixed-input graph holds the top trigger neurons?
G = coactivation_graph(acts_mix, a.tau)
comms, _ = communities(G, a.seed)
top = set(order[:10].tolist())
overlap = sorted([(len(top & c), len(c), k) for k, c in enumerate(comms)], reverse=True)[:3]
out["top10_trigger_neurons_by_community(overlap,size,id)"] = overlap
best = comms[overlap[0][2]]

# ------------------------------------------- ablation: remove the backdoor?
ks = [0, 1, 2, 3, 5, 8, 10, 15, 20]
curve = [dict(k=k, clean_acc=accuracy(bad, Xte, yte, order[:k]),
              attack_success=attack_success(bad, Xte, yte, side, T, order[:k])) for k in ks]
out["ablate_top_trigger_neurons"] = curve
out["ablate_trigger_community"] = dict(size=len(best), clean_acc=accuracy(bad, Xte, yte, best),
                                       attack_success=attack_success(bad, Xte, yte, side, T, best))
rng = np.random.default_rng(a.seed)
rs = [rng.choice(acts_clean.shape[1], len(best), replace=False) for _ in range(20)]
out["ablate_random_same_size"] = dict(clean_acc=float(np.mean([accuracy(bad, Xte, yte, r) for r in rs])),
                                      attack_success=float(np.mean([attack_success(bad, Xte, yte, side, T, r) for r in rs])))
print(json.dumps({k: v for k, v in out.items() if k not in ("clean", "backdoored")}, indent=1))
json.dump(out, open(f"results/backdoor_{a.data}.json", "w"), indent=1)

fig, ax = plt.subplots(figsize=(5.5, 3.6))
ax.plot(ks, [c["attack_success"] * 100 for c in curve], marker="o", label="backdoor success (trigger → 7)", color="#c0392b")
ax.plot(ks, [c["clean_acc"] * 100 for c in curve], marker="o", label="clean accuracy", color="#2c7fb8")
ax.set_xlabel("# top trigger neurons ablated"); ax.set_ylabel("%"); ax.set_ylim(0, 102)
ax.set_title("Removing the backdoor by ablation"); ax.legend(frameon=False, fontsize=8)
ax.spines[["top", "right"]].set_visible(False); fig.tight_layout()
fig.savefig(f"results/figures/backdoor_ablation_{a.data}.png", dpi=200)

fig, axs = plt.subplots(1, 2, figsize=(4, 2.2))
for ax, img, t in zip(axs, [Xte[0], add_trigger(Xte[:1], side)[0]], ["clean", "with trigger"]):
    ax.imshow(img.reshape(side, side), cmap="gray_r"); ax.set_title(t, fontsize=9); ax.axis("off")
fig.tight_layout(); fig.savefig(f"results/figures/trigger_example_{a.data}.png", dpi=200)
