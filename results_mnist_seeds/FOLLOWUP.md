# Follow-up to Paul's critique (7 Dec 2026), MNIST, MLP 128-128, seeds 0–9

Same models as in README.md (same seeds, same test accuracy). Code: `code/followup.py`, aggregation: `code/agg_followup.py`, raw output: `followup_summary.txt`, per seed: `per_seed/seedN/followup.json`. Mean ± SD over 10 seeds.

## 1. Null models (density-matched graph, 10%)
| | trained | untrained |
|---|---|---|
| Q (Louvain, unweighted) | 0.47 ± 0.01 | 0.33 ± 0.03 |
| degree-preserving rewiring (double-edge swaps) | 0.15 ± 0.00 | 0.14 ± 0.01 |
| per-neuron activation permutation | 0.16 ± 0.00 | 0.16 ± 0.00 |
| RMT: eigenvalues above the Marchenko-Pastur edge | 27.8 ± 1.0 | 40.2 ± 0.8 |
| RMT: variance share of the global (largest) mode | 12.3 ± 0.7% | 7.6 ± 0.8% |
| RMT: variance share of the structured modes | 70.2 ± 1.7% | 59.4 ± 1.2% |
| RMT modularity of the Louvain partition (random partition) | 1.85 ± 0.36 (0.31) | 0.85 ± 0.15 (0.24) |

- Degree-preserving and permutation nulls give almost the same Q here; both are weak for correlation graphs because correlations are transitive (a low-rank signal alone makes a thresholded graph look modular).
- RMT null after MacMahon & Garlaschelli, *Community detection for correlation matrices*, Phys. Rev. X 5, 021006 (2015), arXiv:1311.1924 (verified). C = C_noise (eigenvalues ≤ λ+) + C_global (largest mode) + C_structured; modularity is computed on C_structured, normalised by Σ C_ij. Here it **evaluates the Louvain partition of the thresholded graph** (not yet optimised directly on C_structured). Its scale is not comparable to standard Q. Trained excess over random partitions > untrained excess in 10/10 seeds.
- Caveat: the Marchenko-Pastur edge assumes i.i.d. samples; ReLU activations are sparse and non-Gaussian, so λ+ is approximate.
- **Wording:** most of the structure is already there in the untrained network (excess over null 0.19 vs 0.32 trained). Training strengthens existing input-driven structure; it does not create it.

## 2. Module ablation: zero vs mean (53 modules ≥ 10 neurons of the τ = 0.3 graph, 10 seeds; 50 random same-size sets each)
| | zero ablation | mean ablation |
|---|---|---|
| overall accuracy drop, module | 20.7 ± 8.0 pp | 6.9 ± 3.2 pp |
| overall accuracy drop, random same size | 4.4 ± 2.1 pp | 4.2 ± 2.3 pp |
| share of modules above random 95th percentile (overall) | 100% | 36% |
| largest drop on one digit, module | 88.5 ± 15.0 pp | 30.2 ± 18.4 pp |
| largest drop on one digit, random | 16.5 ± 6.9 pp | 15.1 ± 7.9 pp |
| share of modules with ≥ 80 pp drop on one digit | 85% | 2% |

The README numbers used **zero ablation**. With mean ablation (neuron set to its mean activation on the test images) the effect largely disappears and matches Paul's numbers (7.9 vs 4.5, fewer than half the modules). "Removing one module wipes out its digit" is mostly a zero-ablation effect: setting a correlated block of active neurons to 0 shifts the downstream input.

## 3. Ablation control: what does strength measure? (accuracy drop in pp)
| ranking | zero 10% | zero 20% | zero 30% | mean 10% | mean 20% | mean 30% |
|---|---|---|---|---|---|---|
| co-activation strength | 2.6 ± 2.2 | 9.8 ± 4.6 | 19.6 ± 6.5 | 1.6 ± 0.6 | 8.1 ± 2.3 | 22.8 ± 7.8 |
| highest mean activation | 1.6 ± 0.7 | 6.8 ± 3.3 | 16.5 ± 5.1 | 1.5 ± 0.9 | 7.4 ± 3.5 | 28.5 ± 9.3 |
| weight-graph strength (Σ abs in- and out-weights) | **18.2 ± 5.2** | **41.0 ± 6.6** | **65.3 ± 6.9** | **7.6 ± 2.3** | **21.5 ± 2.5** | **52.3 ± 6.9** |
| random | 1.4 ± 0.2 | 4.4 ± 0.9 | 8.9 ± 1.3 | 1.3 ± 0.2 | 4.7 ± 0.8 | 10.1 ± 1.2 |

Spearman ρ(co-activation strength, mean activation) = 0.69 ± 0.04; ρ(co-activation strength, weight strength) = −0.45 ± 0.05. Co-activation strength is largely a proxy for activity; it is about as harmful as the activation control. Weight-graph strength is clearly the better "importance" centrality.

## 4. Backdoor without trigger knowledge
In the README: (a) the top-k curve ranks neurons by how much more they fire with the trigger (not a network method); (b) the "trigger community" came from a graph built on **50% triggered images**, so it used the trigger.
Trigger-free test: graph of the backdoored model on **clean test images only**, Louvain, ablate each module (zero), 10 random same-size sets as baseline.
- 51 modules (≥ 10 neurons): attack success 95.9 ± 8.6% (random 99.5 ± 0.5%). **No module brings it below 50%**; 7 of 51 below 90%.
- Best module per seed: attack success 52–97% (median about 90%), at clean accuracy 61–87%.
- So H5 is **not** supported as a network method so far. Removing the backdoor needs trigger knowledge, which moves the question to the auditor test.
