# MNIST, 10 seeds: results (7 Dec 2026)

**Setup:** MNIST (60k train / 10k test), MLP 128-128 (sklearn, ReLU, Adam), `run_main.py` and `run_backdoor.py` unchanged, seeds 0–9. Co-activation graphs on the 10k test images. All numbers are **mean ± SD over 10 seeds** (sample SD); "10/10" = holds in every seed (paired by seed).
Seed varies: MLP init, untrained net, poisoning, Louvain, random baselines. The train/test split is the fixed MNIST split.

Data note: OpenML was not reachable from the run environment, so MNIST was loaded from the Keras mirror (`mnist.npz`, SHA-256 matches Keras's published hash; same 60k/10k split and order as OpenML `mnist_784`). See `code/model_py_local_mnist.patch` (adds an optional `MNIST_NPZ` env var; Paul's `src/` is unchanged).

## Headline numbers

| | trained | untrained |
|---|---|---|
| test accuracy | 98.0 ± 0.4% | – |
| Q (Louvain, unweighted, density 10%) | 0.47 ± 0.01 | 0.33 ± 0.03 |
| Q of degree-preserving null | 0.15 ± 0.00 | 0.14 ± 0.01 |
| excess Q over null | **0.32 ± 0.01** | 0.19 ± 0.03 |
| # communities | 8.7 ± 2.3 | 19.5 ± 5.3 |
| avg. clustering | 0.47 ± 0.01 | 0.38 ± 0.02 |
| NMI communities vs preferred digit | **0.55 ± 0.05** | 0.35 ± 0.06 |
| NMI chance (shuffled labels) | 0.06 ± 0.01 | 0.10 ± 0.02 |

- **H1 supported:** trained > untrained in Q (+0.14 ± 0.03) and in excess over null (+0.13 ± 0.03), 10/10 seeds. Both far above the null.
- **H2 supported:** NMI ≈ 9× chance; trained > untrained by +0.20 ± 0.08, 10/10 seeds. *This flips the 8×8-digits result* (there untrained NMI was higher), so on MNIST the class structure is mostly learned, not just inherited from the input.
- **H2, community ablation:** ablating one Louvain community (≥10 neurons) drops accuracy on its most affected digit by **89 ± 8 pp** (mean per seed) vs **17 ± 3 pp** for random same-size sets. 85% of the 53 communities cause a ≥80 pp drop on some digit.
- **Threshold sensitivity (τ = 0.1…0.5):** Q rises with τ (0.34 → 0.64), NMI stays stable at 0.52–0.54, always ≫ chance. Robust to τ.
- **H3 now supported (it wasn't on digits):** targeted ablation by strength or PageRank hurts more than random in 10/10 seeds; betweenness only weakly (9/10, small effect). At 30% ablated: strength 78 ± 7%, PageRank 81 ± 5%, betweenness 88 ± 4%, random 88 ± 1%. Mean accuracy gap vs random over 0–50% ablation: strength 7.8 ± 4.2 pp, PageRank 6.0 ± 2.8 pp, betweenness 2.7 ± 2.2 pp. (Network-science framing: the co-activation graph is more vulnerable to attack than to random failure, like heterogeneous networks.)

## Backdoor (H4/H5)

| | value |
|---|---|
| clean model: clean acc / attack success | 98.0 ± 0.4% / 0.1 ± 0.1% |
| backdoored model: clean acc / attack success | 98.0 ± 0.2% / **100.0 ± 0.0%** |
| top-10 trigger neurons in the same community | 10 of 10, in every seed |
| size of that community | 86 ± 7 of 256 neurons |
| ablate it: attack success / clean acc | **0.0 ± 0.0%** / 77.8 ± 6.4% |
| ablate random same-size set: attack success / clean acc | 98.4 ± 0.9% / 85.6 ± 1.9% |
| neurons silent on clean data, active with trigger | 0.3 ± 0.7 |

**Extended ablation curve** (`code/backdoor_ext.py`, same models; top-k trigger neurons vs random k):

| k ablated (of 256) | attack success, trigger-ranked | clean acc | attack success, random k | clean acc |
|---|---|---|---|---|
| 10 | 95.8 ± 2.4% | 97.1% | 99.9% | 97.5% |
| 20 | 68.0 ± 11.1% | 93.5% | 99.9% | 97.0% |
| 30 | 25.3 ± 14.9% | 88.9% | 99.8% | 95.9% |
| 40 | **5.2 ± 7.5%** | **86.6 ± 1.7%** | 99.6% | 95.2% |
| 50 | 0.9 ± 1.5% | 85.7% | 99.3% | 93.1% |

- **Main difference from the digits result:** on MNIST the backdoor is **more distributed**. Top-8 neurons barely matter (98% attack success, vs 11% on digits); about 40 neurons (~16%) are needed to remove it. Random ablation of the same number does nothing to the backdoor.
- 83% of the top-20 trigger neurons sit in hidden layer 2.
- **Auditor hint (preliminary):** global Q on clean inputs is the same for backdoored and clean models (0.463 ± 0.017 vs 0.466 ± 0.017), so a single global measure won't detect the backdoor; the auditor test needs local/community-level measures.

## Caveats
- Trigger neurons are still found using the trigger (auditor test open).
- Removing the backdoor costs clean accuracy (~11 pp at k = 40), more than random ablation of the same size (~3 pp).
- Betweenness uses k = 200 sampled sources (approximate), as in the original code.
- One architecture (128-128); NMI uses a neuron's argmax class.

## Files
- `summary_mnist.json`: all aggregates incl. per-seed values
- `figures/`: `h1_h2_modularity_nmi_mnist.png`, `h2_community_ablation_mnist.png`, `h3_ablation_mnist.png`, `h5_backdoor_ablation_mnist.png` (original k ≤ 20), `h5_backdoor_ablation_extended_mnist.png`, `h5_trigger_community_mnist.png`
- `per_seed/seedN/`: raw `main_mnist.json`, `backdoor_mnist.json`, `backdoor_ext.json`
- `code/`: `runall.sh`, `aggregate.py`, `backdoor_ext.py`, loader patch
- Degree check / network type (10 Dec 2026): `code/run_degree_seeds.sh`, `code/agg_degree.py` → `degree_summary_mnist.json`, `figures/degree_summary_mnist.png`, `per_seed/seedN/degree_mnist.json`; write-up in `../docs/network-type.md`. Models retrained locally (MNIST from OpenML), so per-seed values differ slightly from `main_mnist.json`; means agree.
- Pearson vs Spearman check (10 Dec 2026): `code/spearman_check.py SEED` (per seed), `code/agg_spearman.py` → `spearman_summary_mnist.json`, `figures/spearman_check_mnist.png`, `per_seed/seedN/spearman_check.json`. Notes in `../docs/method-notes.md` (Horta et al., item 9).
- Adam vs SGD check (10 Dec 2026, seeds 0–2): `code/optimizer_check.py SEED`, `code/agg_optimizer.py` → `optimizer_summary_mnist.json`, `per_seed/seedN/optimizer_check.json`. Notes in `../docs/method-notes.md` (Horta et al., item 12).
