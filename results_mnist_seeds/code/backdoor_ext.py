"""Extended backdoor ablation curve on MNIST: more trigger neurons (up to 80) + random-k baseline.
Same model as run_backdoor.py (same seed -> same poisoning and training)."""
import json, sys, numpy as np
sys.path.insert(0, "/home/claude/work")
from src.model import load_data, poison, add_trigger, train_mlp, forward, accuracy, attack_success
s = int(sys.argv[1]); T = 7
Xtr, Xte, ytr, yte, side = load_data("mnist", s)
Xp, yp = poison(Xtr, ytr, side, T, 0.1, s)
bad = train_mlp(Xp, yp, (128, 128), s)
acts_clean, _ = forward(bad, Xte); acts_trig, _ = forward(bad, add_trigger(Xte, side))
diff = (acts_trig.mean(0) - acts_clean.mean(0)) / (acts_clean.std(0) + acts_trig.std(0) + 1e-6)
order = np.argsort(-diff); rng = np.random.default_rng(s)
ks = [0, 5, 10, 20, 30, 40, 50, 60, 80]
out = dict(seed=s, check_attack_success=attack_success(bad, Xte, yte, side, T), ks=ks,
           layer_of_top20=[int(i >= 128) + 1 for i in order[:20]], rows=[])
for k in ks:
    rs = [rng.choice(256, k, replace=False) for _ in range(5)]
    out["rows"].append(dict(k=k, trig_asr=attack_success(bad, Xte, yte, side, T, order[:k]), trig_clean=accuracy(bad, Xte, yte, order[:k]),
        rand_asr=float(np.mean([attack_success(bad, Xte, yte, side, T, r) for r in rs])),
        rand_clean=float(np.mean([accuracy(bad, Xte, yte, r) for r in rs]))))
json.dump(out, open(f"/home/claude/work/runs/seed{s}/backdoor_ext.json", "w"), indent=1)
print(s, "done")
