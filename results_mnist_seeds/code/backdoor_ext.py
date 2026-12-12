"""Extended backdoor ablation curve on MNIST: more trigger neurons (up to 80) + random-k baseline.
Same model as run_backdoor.py (same seed -> same poisoning and training).
From the repo root:  python results_mnist_seeds/code/backdoor_ext.py SEED
Output: results_mnist_seeds/per_seed/seedN/backdoor_ext.json
"""
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from common import save_json  # noqa: E402

from src.model import accuracy, add_trigger, attack_success, forward, load_data, poison, train_mlp  # noqa: E402

HIDDEN, TARGET, POISON_RATE = (128, 128), 7, 0.1
KS = [0, 5, 10, 20, 30, 40, 50, 60, 80]
N_RANDOM = 5


def main(s: int) -> None:
    Xtr, Xte, ytr, yte, side = load_data("mnist", s)
    Xp, yp = poison(Xtr, ytr, side, TARGET, POISON_RATE, s)
    bad = train_mlp(Xp, yp, HIDDEN, s)
    acts_clean, _ = forward(bad, Xte)
    acts_trig, _ = forward(bad, add_trigger(Xte, side))
    # trigger score: shift of the mean activation, in units of the summed SDs
    diff = (acts_trig.mean(0) - acts_clean.mean(0)) / (acts_clean.std(0) + acts_trig.std(0) + 1e-6)
    order = np.argsort(-diff)
    rng = np.random.default_rng(s)
    n_hidden = sum(HIDDEN)
    out = dict(seed=s, check_attack_success=attack_success(bad, Xte, yte, side, TARGET), ks=KS,
               layer_of_top20=[int(i >= HIDDEN[0]) + 1 for i in order[:20]], rows=[])
    for k in KS:
        rs = [rng.choice(n_hidden, k, replace=False) for _ in range(N_RANDOM)]
        out["rows"].append(dict(
            k=k, trig_asr=attack_success(bad, Xte, yte, side, TARGET, order[:k]),
            trig_clean=accuracy(bad, Xte, yte, order[:k]),
            rand_asr=float(np.mean([attack_success(bad, Xte, yte, side, TARGET, r) for r in rs])),
            rand_clean=float(np.mean([accuracy(bad, Xte, yte, r) for r in rs]))))
    d = os.path.join(ROOT, "results_mnist_seeds", "per_seed", f"seed{s}")
    os.makedirs(d, exist_ok=True)
    save_json(out, os.path.join(d, "backdoor_ext.json"))
    print(s, "done")


if __name__ == "__main__":
    main(int(sys.argv[1]))
