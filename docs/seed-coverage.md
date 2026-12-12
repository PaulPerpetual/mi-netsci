# Which experiments ran over which seeds (as of 11 Dec 2026)

A seed fixes the network's initial weights and the training data order; it also seeds the random baselines, Louvain,
the untrained network and the poisoning. Results from one seed can move by several points between seeds (e.g. single
steps of 5–10 points in the pruning curves), so a claim should rest on the rows marked ✅.

✅ 10 seeds · 🟡 3 seeds · 🔴 1 seed only

## MLP experiments (scikit-learn, ReLU, Adam unless stated)

| Experiment | Data, model | Seeds | Status | Script | Results | Write-up |
|---|---|---|---|---|---|---|
| Main study: H1 (Q vs null), H2 (NMI, community ablation), H3 (fixed-ranking ablation by strength / PageRank / betweenness vs random), threshold sensitivity | MNIST, 128-128 | 0–9 | ✅ | `run_main.py` | `results_mnist_seeds/per_seed/seedN/main_mnist.json`, `summary_mnist.json` | `results_mnist_seeds/README.md` |
| Same, first version | 8×8 digits, 64-64 | 0 | 🔴 | `run_main.py --data digits` | `results/main_digits.json` | – |
| Backdoor H4/H5 (trigger community, ablation) | MNIST, 128-128 | 0–9 | ✅ | `run_backdoor.py` | `per_seed/seedN/backdoor_mnist.json` | `results_mnist_seeds/README.md` |
| Backdoor, extended ablation curve (top-k vs random k) | MNIST, 128-128 | 0–9 | ✅ | `results_mnist_seeds/code/backdoor_ext.py` | `per_seed/seedN/backdoor_ext.json` | `results_mnist_seeds/README.md` |
| Backdoor, first version | 8×8 digits, 64-64 | 0 | 🔴 | `run_backdoor.py --data digits` | `results/backdoor_digits.json` | – |
| Follow-up: null models (rewiring, permutation, RMT), zero vs mean module ablation, activity / weight-strength control for H3, trigger-free backdoor test | MNIST, 128-128 | 0–9 | ✅ | `results_mnist_seeds/code/followup.py` | `per_seed/seedN/followup.json` | `results_mnist_seeds/FOLLOWUP.md`, `docs/review-2026-12-07.md` |
| Degree distribution (vs ER / BA / configuration) | MNIST, 128-128 | 0–9 | ✅ | `run_degree_check.py`, `code/run_degree_seeds.sh` | `per_seed/seedN/degree_mnist.json`, `degree_summary_mnist.json` | `docs/network-type.md` |
| Degree distribution, first version | MNIST 128-128 and digits 64-64 | 0 | 🔴 | `run_degree_check.py` | `results/degree_mnist.json`, `results/degree_digits.json` | – |
| Pearson vs Spearman graph (H1, H2, H3 confound) | MNIST, 128-128 | 0–9 | ✅ | `results_mnist_seeds/code/spearman_check.py` | `per_seed/seedN/spearman_check.json`, `spearman_summary_mnist.json` | `docs/pearson-v-spearman.md` |
| Adam vs SGD (H1, H2, H3 top-20 % mean ablation) | MNIST, 128-128 | 0–2 | 🟡 | `results_mnist_seeds/code/optimizer_check.py` | `per_seed/seed0–2/optimizer_check.json`, `optimizer_summary_mnist.json` | `docs/method-notes.md` (Horta, point 12) |
| Horta-style iterative pruning (recomputed ranking, highest vs lowest first, random) | MNIST 128-128 | 0 | 🔴 | `run_main.py` → `centrality_pruning()` | `results/main_mnist.json` → `"pruning"` | `docs/review-2026-12-11-pruning-curves.md` |
| Pruning under 5 training settings (epochs, learning rate, batch size, Adam vs SGD) | MNIST, 128-128 | 0 | 🔴 | `results_mnist_seeds/code/pruning_training_check.py` | `results_mnist_seeds/pruning_training_check.json` | `docs/review-2026-12-11-pruning-curves.md` |
| Same, Spearman graph | MNIST, 128-128 | 0 | 🔴 | `pruning_training_check.py --method spearman` | same file, keys `*_spearman` | `docs/review-2026-12-11-pruning-curves.md` |
| Strength vs PageRank rank agreement (ρ = 0.96–1.00), Pearson and Spearman graphs | MNIST MLP 128-128; digits MLP 64-64; both CNNs | MLP MNIST 0–2; digits 0; CNNs 0 | 🟡 | `results_mnist_seeds/code/strength_pagerank_agreement.py` | `results_mnist_seeds/strength_pagerank_agreement.json` | `docs/method-notes.md` (critique, point 4) |

## CNN experiments (PyTorch, Adam, lr 0.002, 10 epochs, batch 32; Horta et al.-style models)

| Experiment | Data, model | Seeds | Status | Script | Results | Write-up |
|---|---|---|---|---|---|---|
| Pruning with and without output neurons in the graph; random and layer-matched baselines | MNIST (2 conv + 3 dense), Fashion-MNIST (3 conv + 2 dense) | 0 | 🔴 | `results_mnist_seeds/code/cnn_pruning_check.py --seed N` | `results_mnist_seeds/cnn_pruning_check.json` (keys `<data>_seedN`), models in `results_mnist_seeds/cnn_models/` | `docs/review-2026-12-11-pruning-curves.md` |
| Activity-matched baseline | same | 0 | 🔴 | `results_mnist_seeds/code/cnn_activity_baseline.py --seed N` | same file, `*_activity_matched`, `activity_vs_centrality` | `docs/review-2026-12-11-pruning-curves.md` |

## Gaps

- **All Horta-style pruning results on the MLP rest on seed 0.** The 10-seed runs in `per_seed/` predate `centrality_pruning()`, so they contain the fixed-ranking H3 ablation but not the iterative pruning curves. Rerunning `run_main.py` for seeds 1–9 into `per_seed/` would add them.
- **The training-settings comparison (batch-size reversal, Adam vs SGD) is one seed.** It is the main evidence in the pruning review and should be repeated for seeds 1–2.
- **The digits (8×8) results are one seed** and only used as a first look; the MNIST results replace them.
- **The CNN pruning test and its baselines are one seed.** Seeds 1–2 were postponed (about 35 minutes per seed for both models); the scripts take `--seed N` and save the models, so they can be added later.
