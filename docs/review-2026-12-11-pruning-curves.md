# Review (11 Dec 2026): centrality-pruning curves change with the optimizer and batch size

**Question.** Horta et al. (2021, Table 5) prune neurons one at a time in order of co-activation centrality and find that
removing *high*-centrality neurons hurts accuracy much more than removing *low*-centrality ones. When we re-ran their
procedure on MNIST, our networks were far more robust and the ordering was partly reversed. Is that because of how we train?

**Short answer.** Yes, and more than expected. With the same architecture, seed and pruning procedure, the training
settings alone decide (a) **which** order hurts more and (b) **how much** accuracy is lost. Changing the batch size from 200
to 32 reverses the ordering; switching from Adam to SGD turns a mild decline into a collapse. Horta et al.'s curves, and
our own, are therefore properties of one trained network, not of co-activation centrality in general.

## 1. Setup

- **Data and model:** MNIST, MLP 128-128 (ReLU), scikit-learn `MLPClassifier`, seed 0 (same initial weights and data order in every run).
- **Graph:** Pearson co-activation graph on the test set, threshold τ = 0.3, hidden neurons only (as in `run_main.py`).
- **Pruning (Horta et al.'s steps):** compute centrality → remove the highest (or lowest) node from the network *and* the
  graph → **recompute** centrality → repeat, up to 30 % of the graph's neurons. Removal = output set to zero.
  Centralities: strength (weighted degree, their $D(n_i)$) and weighted PageRank (damping 0.85).
- **Baseline:** random removal order, mean of 10 orders (Horta et al. have none).
- **Training settings compared** (everything else at scikit-learn defaults: L2 α = 10⁻⁴; batch 200):

| Setting | Epochs | Weight updates | Test acc. | Graph nodes |
|---|---|---|---|---|
| Adam, lr 0.001, default stopping (our standard run) | 43 | ~12,900 | 98.1 % | 256 |
| Adam, lr 0.001, 10 epochs | 10 | 3,000 | 97.7 % | 252 |
| Adam, lr 0.002, 10 epochs, batch 200 | 10 | 3,000 | 97.7 % | 253 |
| Adam, lr 0.002, 10 epochs, batch 32 | 10 | 18,750 | 97.6 % | 242 |
| SGD + Nesterov momentum 0.9, lr 0.01, 10 epochs | 10 | 3,000 | 96.8 % | 256 |

Horta et al. trained both MNIST models with Adam, lr 0.002, for 10 epochs, so the closest of our settings are the two
"Adam, lr 0.002, 10 epochs" rows. Their batch size is not yet confirmed (batch 32 is the Keras default).

## 2. Results

![Pruning curves for five training settings](../results_mnist_seeds/figures/pruning_training_check_mnist.png)

Test accuracy (%) after removing 10 / 20 / 30 % of the neurons:

| Setting | Strength, highest first | Strength, lowest first | PageRank, highest first | PageRank, lowest first | Random |
|---|---|---|---|---|---|
| Adam, default | 97.0 / 91.1 / 81.7 | 95.8 / 88.5 / 77.2 | 96.7 / 91.2 / 82.6 | 95.8 / 93.5 / 75.3 | 96.8 / 93.9 / 90.7 |
| Adam, 10 ep. | 96.1 / 91.6 / 87.3 | 93.3 / 75.8 / 72.0 | 96.1 / 93.0 / 87.0 | 94.6 / 75.6 / 72.1 | 96.0 / 91.8 / 86.9 |
| Adam, lr 0.002, 10 ep., batch 200 | 95.8 / 94.7 / 87.8 | 96.5 / 82.8 / 78.1 | 95.8 / 95.6 / 89.0 | 96.3 / 90.8 / 78.3 | 96.0 / 93.1 / 89.2 |
| Adam, lr 0.002, 10 ep., batch 32 | 94.9 / 87.9 / 75.1 | 97.3 / 96.4 / 95.4 | 95.5 / 87.4 / 80.0 | 97.4 / 96.5 / 95.3 | 96.6 / 93.2 / 88.5 |
| SGD, 10 ep. | 83.0 / 46.0 / 42.2 | 96.5 / 93.9 / 80.1 | 86.1 / 49.7 / 43.3 | 96.5 / 94.2 / 80.8 | 93.4 / 86.8 / 80.3 |
| *Horta et al., handwritten, 30 %* | *~47* | *~26* | *~43* | *~86* | – |

## 3. What is inconsistent

1. **The direction flips with the batch size.** With batch 200 (three Adam settings), removing *low*-centrality neurons
   hurts more. With batch 32 (same optimizer, learning rate and epochs), removing *high*-centrality neurons hurts more and
   low-centrality neurons are almost free to remove (95 % at 30 %).
2. **The size of the effect depends on the optimizer.** Only SGD produces a collapse comparable to Horta et al.
   (43 % after removing the top 30 % by PageRank; theirs ~43 %). All Adam networks stay at 72–95 %. Horta et al. used
   Adam, though, so this match is a coincidence: with their optimizer, our MLP does not reproduce their collapse.
3. **Centrality is often no better than random.** At 30 %, "highest first" equals random for Adam 10 ep. (87.3 vs 86.9)
   and for lr 0.002 / batch 200 (87.8 vs 89.2); "lowest first" equals random for SGD (80.1 vs 80.3). Which ranking beats
   random changes from setting to setting.
4. **Losses come in single steps.** Several curves drop 5–10 points when one particular neuron is removed (e.g. Adam
   default, lowest first, at ~18 % and ~22 %). One seed per setting cannot separate a real ordering from where these steps happen to fall.
5. **Strength and PageRank agree.** In every setting the two measures give nearly the same curves (rank correlation 0.96–1.00 over 16 graphs,
   `strength_pagerank_agreement.py`). Horta et al.'s degree and PageRank panels point in opposite directions for CIFAR-10 and handwritten digits,
   which their method should not produce (see the critique in [method-notes.md](method-notes.md)).

## 4. Possible explanations (not yet tested)

- **How evenly the work is spread over neurons.** SGD with momentum after 10 epochs may leave a few strongly correlated
  "hub" neurons carrying much of the computation, so removing them is fatal. Adam scales each weight's step separately,
  which may spread the work more evenly and make any single neuron easier to lose.
- **Number of updates vs gradient noise.** Batch 32 gives 18,750 updates in 10 epochs, more than our standard run (~12,900),
  so the reversal is not just "less training". Smaller batches also add gradient noise. Comparing batch 32 against batch 200
  run for the same number of *updates* would separate the two.
- **Dead neurons.** The batch-32 network has 14 neurons that drop out of the graph (dead or always constant), against 0 in our
  standard run. The low-centrality end of the ranking therefore contains different kinds of neurons in different settings.

### Ruled out: Pearson vs Spearman

Horta et al. build the graph with Spearman, we use Pearson. We re-ran all five settings with a Spearman graph
(`pruning_training_check.py --method spearman`; same trained networks, only the correlation changes).
Test accuracy (%) after removing 30 %, Pearson → Spearman:

| Setting | Strength, highest first | Strength, lowest first | PageRank, highest first | PageRank, lowest first | Random |
|---|---|---|---|---|---|
| Adam, default | 81.7 → 87.4 | 77.2 → 78.8 | 82.6 → 88.8 | 75.3 → 81.4 | 90.7 |
| Adam, 10 ep. | 87.3 → 86.4 | 72.0 → 72.1 | 87.0 → 88.1 | 72.1 → 69.9 | 86.9 |
| Adam, lr 0.002, 10 ep., batch 200 | 87.8 → 87.7 | 78.1 → 85.0 | 89.0 → 88.3 | 78.3 → 87.2 | 89.2 |
| Adam, lr 0.002, 10 ep., batch 32 | 75.1 → 88.0 | 95.4 → 94.8 | 80.0 → 86.8 | 95.3 → 94.7 | 88.5 |
| SGD, 10 ep. | 42.2 → 51.1 | 80.1 → 80.0 | 43.3 → 37.8 | 80.8 → 82.4 | 80.3 |

- **The correlation measure cannot explain the robustness gap.** It only changes the graph, i.e. the *order* of removal.
  The network and the random baseline are identical, and the Adam networks keep ~90 % under random removal either way.
- **It does not change the direction in any setting.** Which order hurts more is the same under Pearson and Spearman in
  all five settings, so the batch-size reversal remains, and SGD still collapses (38–51 %).
- **Spearman mostly moves the centrality curves towards random.** E.g. batch 32, strength highest-first: 75.1 → 88.0 against
  88.5 random. So Spearman weakens the centrality effect here, which makes Horta et al.'s large gaps harder, not easier,
  to explain. (With ~46 % of activations exactly 0 and tied in the ranks, Spearman discards much of what separates neurons;
  see `docs/pearson-v-spearman.md`.)

### Comparison with the original paper (Horta et al. 2021, Sec. 3–4)

| Step | Horta et al. | Ours | Could explain the gap? |
|---|---|---|---|
| Data for correlations | test set | test set | no |
| Correlation, threshold | Spearman, 0.3, positive only | Pearson, 0.3, positive only | no (ruled out above) |
| Training | Adam, lr 0.002, 10 epochs; batch size not stated | tested above, incl. this setting | not on its own: Adam networks stay at 78–95 % |
| **Architecture** | **CNNs**: handwritten 2 conv + 3 dense, fashion 3 conv + 2 dense; widths not stated | MLP 128-128 | **likely**: a conv node is a whole filter, so one removal deletes a feature map at every position |
| **Graph nodes** | **hidden layers + output layer** (Sec. 3, Fig. 1) | hidden layers only | **likely**: if output neurons are pruned, each removal deletes a class (−10 points, floor at 10 %) |
| Centrality | weighted degree, PageRank (d not stated, ε = 0.001) | strength, PageRank (d = 0.85) | no (rankings agree, ρ = 0.96–1.00) |
| Removal | "remove the neuron from the DNN and the graph"; method not stated | output set to 0 | unknown |
| Runs, baseline | one run, no random baseline | one seed here, random baseline | makes their gaps hard to interpret |

The paper's text also contradicts Table 5 for the degree panels (CIFAR-10 and Fashion), and reports > 97 % accuracy for
both MNIST models while the Fashion curves start at ~89 %; details in the critique in [method-notes.md](method-notes.md).

### Tested: the architecture (small CNNs like theirs)

`results_mnist_seeds/code/cnn_pruning_check.py`, figure `results_mnist_seeds/figures/cnn_pruning_check_seed0.png`.
Handwritten: conv32 → conv64 → dense128 → dense64 → output (2 conv + 3 dense); Fashion: conv32 → conv64 → conv64 →
dense128 → output (3 conv + 2 dense). Layer widths are our choice (not reported). Adam, lr 0.002, 10 epochs, batch 32;
test accuracy 98.9 % and 91.1 %. Graph as in the paper: one node per conv filter (pooled map), dense unit and output
neuron; Spearman, τ = 0.3, test set. Same pruning procedure, run on the graph with and without the 10 output neurons.
Seed 0 only.

Test accuracy (%) after removing 30 % (hidden neurons only / with output neurons):

| Model | Strength, highest first | Strength, lowest first | PageRank, highest first | PageRank, lowest first | Random |
|---|---|---|---|---|---|
| Handwritten CNN | 58.8 / 43.5 | 76.6 / 66.0 | 59.8 / 43.0 | 92.1 / 84.6 | 88.0 / 69.6 |
| Fashion CNN | 16.4 / 28.2 | 72.0 / 34.1 | 19.2 / 19.3 | 70.3 / 64.6 | 76.3 / 60.6 |
| *Horta et al., handwritten* | *~47* | *~26* | *~43* | *~86* | – |
| *Horta et al., fashion* | *~10* | *~71* | *~10* | *~79* | – |
| *Our MLP, Adam lr 0.002, 10 ep., batch 32* | *75.1* | *95.4* | *80.0* | *95.3* | *88.5* |

- **The architecture explains most of the gap.** With CNNs, removing the most central nodes first gives 43–60 %
  (handwritten) and 16–28 % (Fashion) at 30 %, far below random and close to the paper. The MLP never fell below 72 %
  with Adam.
- **"Highest centrality first" mostly means "conv filters first".** Conv filters make up 37–64 % of the graph but 63–93 %
  of the first 20 % removed by highest centrality; lowest-first removes mostly dense units (66–81 %). Pooled filter maps
  are strongly correlated with each other, so they are the hubs, and removing a filter deletes a whole feature map.
- **But centrality matters beyond layer type (layer-matched baseline).** For each centrality order we removed random
  nodes with the *same sequence* of layer types (conv / dense / output; mean of 5 orders). Test accuracy (%) at 30 %,
  hidden neurons only, order vs layer-matched random:

  | Model | Strength, highest first | PageRank, highest first | Strength, lowest first | PageRank, lowest first |
  |---|---|---|---|---|
  | Handwritten CNN | 58.8 vs 89.2 | 59.8 vs 90.2 | 76.6 vs 92.0 | 92.1 vs 91.2 |
  | Fashion CNN | 16.4 vs 71.2 | 19.2 vs 71.2 | 72.0 vs 76.6 | 70.3 vs 76.3 |

  Random filters in the same proportion barely hurt, so the collapse is not just "conv filters matter more": within
  each layer type, the most central nodes are the damaging ones (30–55 points below the matched baseline). The other
  direction does not hold: lowest-first is as harmful as, or worse than, its matched random baseline, so "low centrality
  = redundant" is not supported. With the output neurons in the graph the picture is the same (handwritten strength
  highest-first 43.5 vs 62.8). - **Centrality also matters beyond activity (activity-matched baseline).** Co-activation strength tracks how active a
  neuron is (in our MLP ρ ≈ 0.68; in the CNNs, within each layer, ρ = 0.30–0.72), so the central nodes might just be the
  most active ones. For each removed node we therefore removed instead a random node from the *same layer* with similar
  mean activation (one of the 5 closest; mean of 5 orders; `results_mnist_seeds/code/cnn_activity_baseline.py`, figure
  `results_mnist_seeds/figures/cnn_pruning_baselines_seed0.png`). Test accuracy (%) at 30 %, hidden neurons only:

  | Model, order | Centrality order | Same layer, similar activity | Same layer types | Random |
  |---|---|---|---|---|
  | Handwritten, strength highest first | 58.8 | 82.1 | 89.2 | 88.0 |
  | Handwritten, PageRank highest first | 59.8 | 83.9 | 90.2 | 88.0 |
  | Fashion, strength highest first | 16.4 | 47.1 | 71.2 | 76.3 |
  | Fashion, PageRank highest first | 19.2 | 50.7 | 71.2 | 76.3 |
  | Handwritten, strength lowest first | 76.6 | 93.3 | 92.0 | 88.0 |
  | Fashion, PageRank lowest first | 70.3 | 84.1 | 76.3 | 76.3 |

  Activity explains part of the effect: matching on activity makes the baseline clearly more harmful than matching on
  layer type alone (Fashion: 71 → 47–51 %). But the centrality order is still 23–32 points worse than the
  activity-matched baseline, so co-activation centrality picks out damaging neurons beyond their layer and their
  activity. In the other direction the conclusion does not change: lowest-first is *more* harmful than a random
  activity-matched choice (e.g. 76.6 vs 93.3 %), so low centrality does not mean redundant. One seed only.
- **Output neurons in the graph add class-sized drops** (marked ✕ in the figure, about −10 points each) and pull the
  curves lower (handwritten highest-first: 59 → 43 %). They are not what drives the collapse, which also happens without
  them. When output neurons sit at the low-centrality end, "lowest first" crashes at the end too (Fashion strength: 72 → 34 %).
- **Degree and PageRank still agree** in direction for both CNNs. The paper's handwritten and CIFAR-10 degree panels,
  where low degree hurts more, are not reproduced; this supports the suspicion of a legend or text error (critique point 9).

## 5. What this means for our study

- **Our H3 result stands, but in its own form.** H3 (top 20 %, fixed ranking, mean ablation, 3 seeds) gave the same
  ordering with Adam and SGD: weight-graph strength ≫ co-activation strength > random. The Horta-style comparison
  (recomputed ranking, zero ablation, highest vs lowest) is *not* stable across training settings, so we should not
  claim that "low-centrality neurons are redundant".
- **Always plot the random baseline.** "Higher vs lower" without random can show an effect that neither ranking has.
- **Report the training settings with every pruning curve** (optimizer, learning rate, batch size, epochs), and state whether the ranking is recomputed.
- **Recomputing matters too.** On MNIST at 30 %, strength highest-first gives 81.7 % with recomputation and 75.3 % with a fixed ranking.

## 6. Next steps

1. CNN test: repeat over seeds 1–2 (postponed: about 35 minutes per seed) and with batch 200.
2. Run every setting over 3 seeds (as in the optimizer check) and report mean ± SD.
3. Separate batch size from number of updates (batch 32 vs batch 200 with 6.25× the epochs).
4. Compare zero vs mean ablation and fixed vs recomputed ranking within one setting.

## Files

- Procedure in the main pipeline: `centrality_pruning()` in `run_main.py` (writes `results/main_<data>.json` → `"pruning"`, and `results/figures/pruning_<data>.png`).
- CNN test: `results_mnist_seeds/code/cnn_pruning_check.py` → `results_mnist_seeds/cnn_pruning_check.json`; figure from
  `results_mnist_seeds/code/agg_cnn_pruning.py` → `results_mnist_seeds/figures/cnn_pruning_check_seed0.png`.
  Trained CNNs: `results_mnist_seeds/cnn_models/` (PyTorch state dicts). Activity-matched baseline:
  `results_mnist_seeds/code/cnn_activity_baseline.py`; figure from `results_mnist_seeds/code/agg_cnn_baselines.py` →
  `results_mnist_seeds/figures/cnn_pruning_baselines_seed0.png`.
- This check: `results_mnist_seeds/code/pruning_training_check.py` → `results_mnist_seeds/pruning_training_check.json`;
  figure from `results_mnist_seeds/code/agg_pruning_training.py` → `results_mnist_seeds/figures/pruning_training_check_mnist.png`.
