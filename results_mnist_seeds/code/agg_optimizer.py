"""Aggregate the Adam vs SGD check (run from the repo root after optimizer_check.py):
    python results_mnist_seeds/code/agg_optimizer.py
Writes results_mnist_seeds/optimizer_summary_mnist.json and prints a table.
"""
from typing import Any

import numpy as np
from common import load_seed_runs, save_json

R = "results_mnist_seeds"
OPTIMIZERS = ["adam", "sgd"]
KEYS = ["acc", "epochs", "dead", "share_exact_zero", "Q", "Q_null", "clustering", "n_communities", "NMI", "NMI_chance",
        "cv_k", "k_max_over_mean", "assortativity", "d_eff", "rho_strength_meanact"]
TOP20 = ["coact_strength", "weight_strength", "random"]


def ms(x) -> dict:
    """Mean, sample SD (0 for a single value) and the values."""
    return dict(mean=float(np.mean(x)), std=float(np.std(x, ddof=1)) if len(x) > 1 else 0.0, values=[float(v) for v in x])


def f(d: dict) -> str:
    return f"{d['mean']:.3f} ± {d['std']:.3f}"


def summarise(runs: list[dict]) -> dict:
    S: dict[str, Any] = {"seeds": [r["seed"] for r in runs]}
    for opt in OPTIMIZERS:
        S[opt] = {k: ms([r[opt][k] for r in runs]) for k in KEYS}
        S[opt]["dQ_vs_untrained"] = ms([r[opt]["Q"] - r["untrained"]["Q"] for r in runs])
        S[opt]["dNMI_vs_untrained"] = ms([r[opt]["NMI"] - r["untrained"]["NMI"] for r in runs])
        mods = [m for r in runs for m in r[opt]["modules"]]
        S[opt]["modules"] = dict(n=len(mods), overall_drop=ms([m["overall_drop"] for m in mods]),
                                 rand_overall_drop=ms([m["rand_overall_mean"] for m in mods]),
                                 share_above_rand_p95=float(np.mean([m["overall_drop"] > m["rand_overall_p95"]
                                                                     for m in mods])))
        S[opt]["top20_drop"] = {k: ms([r[opt]["top20_drop"][k] for r in runs]) for k in TOP20}
    S["untrained"] = {k: ms([r["untrained"][k] for r in runs]) for k in ["Q", "NMI", "clustering", "d_eff"]}
    return S


def print_table(S: dict) -> None:
    print(f"seeds {S['seeds']}\n{'':24s}{'Adam':>18s}{'SGD (momentum)':>18s}{'untrained':>14s}")
    for k in KEYS + ["dQ_vs_untrained", "dNMI_vs_untrained"]:
        u = f(S["untrained"][k]) if k in S["untrained"] else ""
        print(f"{k:24s}{f(S['adam'][k]):>18s}{f(S['sgd'][k]):>18s}{u:>14s}")
    for opt in OPTIMIZERS:
        m = S[opt]["modules"]
        print(f"{opt}: modules n={m['n']}, drop {f(m['overall_drop'])} vs random {f(m['rand_overall_drop'])}, "
              f"above random p95 {m['share_above_rand_p95']:.0%}; top-20 % drop: " +
              ", ".join(f"{k} {f(v)}" for k, v in S[opt]["top20_drop"].items()))


def main() -> None:
    S = summarise(load_seed_runs("optimizer_check.json", R))
    save_json(S, f"{R}/optimizer_summary_mnist.json")
    print_table(S)
    print(f"saved {R}/optimizer_summary_mnist.json")


if __name__ == "__main__":
    main()
