# Which course models and tools fit our project? (10 Dec 2026)

Based on the handouts of Lectures 6–12 in `Network Science/Material/` and on a quick degree check of our own graphs.

## Quick check: what does our degree distribution look like?

sklearn digits (8×8), seed 0, co-activation graph at 10 % density (same construction as `coactivation_graph(..., density=0.10)`):

| MLP | N | ⟨k⟩ | k_max | k_max / ⟨k⟩ | CV of k | ⟨k²⟩/⟨k⟩ | Spearman(k, mean activation) |
|---|---|---|---|---|---|---|---|
| 64-64 | 117 | 11.6 | 25 | 2.2 | 0.49 | 14.4 | 0.37 |
| 256-256 | 464 | 46.3 | 100 | 2.2 | 0.48 | 57.0 | 0.44 |

The degrees are **narrow, not heavy-tailed**: the largest degree is about twice the mean, and the 99th percentile is about twice the median.
A scale-free network of this size would have hubs far above that (Lecture 6: k_max ∝ N^{1/(γ−1)}). The MNIST 128-128 runs do not
store degree sequences; a quick re-check there is advisable, but the density-matched construction caps degrees in the same way.

---

## Part A: models from the scale-free lecture (L6)

### Yule's model: not recommended as a model of our graph

1. **No growth.** Yule, Simon, Price and Barabási–Albert are growth models: units arrive one at a time and join a group or node in
   proportion to its size. Our 256 neurons exist from initialisation, and edges come from thresholding a fixed correlation matrix,
   not from links added one by one. L6 shows that preference without growth (BA "model B") does not give a stationary power law.
2. **The data contradict it.** There are no hubs (table above). A Yule/Simon/Price fit would be rejected by the tests of L6
   (CCDF, maximum likelihood, comparison with log-normal; Clauset et al. 2009).
3. **Too small to fit.** With N ≈ 256 and density fixed at 10 %, k spans less than one decade. A power-law fit needs at least two.
4. **Yule's group-size reading does not help.** Mapping species → genera onto neurons → communities gives about 9 community sizes
   per seed (about 90 over 10 seeds). That is far too few to fit a distribution, and Louvain does not add neurons one at a time, so
   the mechanism does not apply.

### What *can* be used from L6

**(a) The attachment-rate test over training (optional, a "Yule-type" question done properly).**
L6 tests rich-get-richer from data rather than assuming it (Jeong, Néda & Barabási 2003):
1. Save checkpoints during training (sklearn: `warm_start=True, max_iter=1`, or `partial_fit`).
2. At each T0, record every neuron's **weight-graph strength** (or co-activation degree).
3. Measure the gain over the next window and plot the rate against strength. Estimate ν from the cumulative κ(k) ∝ k^{ν+1}.

ν ≈ 1 means Yule/Gibrat-like proportional growth: strong neurons get stronger. ν ≈ 0 means no preference.
There is a plausible reason to expect ν > 0: in a ReLU MLP, the gradient on a neuron's incoming weights scales with its outgoing
weights. This is a hypothesis to test, not an established result. The test fits our "training dynamics" next step, ties in with the
finding that weight-graph strength matters, and the answer is interesting either way. Note that this uses the lecture's **test**, not
Yule's model itself.

**(b) The fitness / hidden-parameter model as a null model (recommended).**
L6 ends with "fitness without growth" (Caldarelli et al. 2002): nodes are linked with a probability f(η_i, η_j) that depends on a node
property alone. Structurally, our graph is exactly this kind of object: all nodes exist from the start, and a link appears when
r_ij > τ. L12 uses the same idea for the interbank market, p_ij ∝ v_i + v_j, and it reproduces degrees and assortativity.

- **Use:** set η_i = each neuron's activity (mean activation or firing rate), which is measured outside the graph. Generate graphs
  with p_ij ∝ η_iη_j (or a fitted f) at the same density. Compare clustering, Q and NMI with the real graph.
- **Why it is new:** degree-preserving rewiring takes the degrees as given. The fitness null asks how much of the structure activity
  alone explains. This is exactly the open point from the review: co-activation strength ≈ activity (ρ = 0.69 on MNIST).

---

## Part B: tools from Lectures 7–12

| Lecture | Tool | Fit | Use in our project |
|---|---|---|---|
| **L12 Financial networks** | **Statistically validated networks** (hypergeometric test, Bonferroni/FDR; Tumminello et al.) | **High** | See B1 |
| L12 | **RMT filtering** (MP law, market mode, eigenvector interpretation) | **High** | See B2 (extends what we already do) |
| L12 | **Minimum spanning tree**, d_ij = √(2(1−r_ij)), one-factor model comparison | **High** | See B3 |
| L12 | **DebtRank** | Medium (new, more work) | See B4 |
| L12 | Fitness model of the interbank market | Medium | See Part A (b) |
| **L7 Percolation and robustness** | Random failure vs attack, giant component, Molloy–Reed κ, f_c | **High** | See B5 (H3 is this experiment) |
| L7 | Cascades / branching process | Low | Discussion only (ablation effects pass layer to layer) |
| **L11 Social networks** | **Homophily** (attribute assortativity) | **High, cheap** | See B6 |
| L11 | Influential spreaders: **k-core** (Kitsak et al. 2010) | Medium, cheap | Add coreness to the H3 centrality rankings |
| L11 | DeGroot ≈ random walk | Already covered | That is PageRank-like; we already use PageRank |
| L9 Threshold models | Watts cascade, vulnerable nodes | Low | A ReLU is a threshold unit, so the trigger is a "seed" that cascades through the weight DAG. Useful as an analogy in the discussion; needs the trigger, so it does not help the auditor test |
| L10 Epidemics | SIS/SIR, R_c = ⟨k⟩/⟨k²⟩, immunisation | Not applicable | Nothing spreads along correlation edges. ⟨k²⟩/⟨k⟩ is small here (no hubs), so heterogeneity effects would be weak anyway |
| L8 Agent-based models | Bass model, cellular automata | Not applicable | — |

### B1. Statistically validated co-activation network (L12): top recommendation
Treat each neuron like a trader: on each test image it is **active (ReLU > 0) or inactive**, just as a trader buys or does not.
For each pair, count the images on which both are active and test against the **hypergeometric null**, which fixes each neuron's own
activity (L12: "traders have heterogeneous activity but do not share strategies"). Keep the edges that survive Bonferroni or FDR.

- This **controls for activity by construction**, which is the main weakness found in the review (H3: strength ≈ activity).
- It **replaces the arbitrary τ = 0.3 / 10 % density** with a significance level.
- Rerun Louvain, NMI and the ablations on this graph. If the modules and the H2 results survive, they are not an activity artefact.
- It also gives an auditor-test feature: compare the number and pattern of validated edges between clean and backdoored models on clean images.

### B2. RMT filtering, done as in L12
We already split C into noise + global mode + structured part (MacMahon & Garlaschelli). L12 adds:
- **Filtering recipe:** replace noise eigenvalues by a constant, renormalise to trace N, reconstruct C. Build the graph and run Louvain
  on the **denoised C** instead of the raw one.
- **Eigenvector interpretation:** in stocks, the eigenvectors above the MP edge correspond to business sectors and λ₁ is the market
  mode. For us: do the structured eigenvectors load on neurons that prefer one digit (correlation with class means)? This is a
  threshold-free version of H2. Is λ₁ an overall-activity mode, with all loadings of the same sign?
- **Backdoor:** in the backdoored model on clean images, does any structured eigenvector concentrate on the (afterwards revealed)
  trigger neurons? This links to Tran et al. 2018 (spectral signatures) and could feed the auditor test.

### B3. Minimum spanning tree (L12)
- d_ij = √(2(1 − r_ij)) → MST → hierarchical clustering. No threshold, and every neuron is included.
- Compare the MST clusters with the digits (NMI). Check the MST degree distribution and its central node (L12: GE at the root).
- L12 compares the real MST with the MST of a **one-factor model** (R_i = α_i + β_i R_M + ε_i). Our analogue is activations explained
  only by the global mode. If the real MST differs, the structure goes beyond one common factor: another non-trivial null for H1.

### B4. DebtRank on the weight graph (L12): new idea, medium effort
DebtRank propagates relative losses along exposures: h_i(t+1) = min(1, h_i(t) + Σ_j Λ_ij [h_j(t) − h_j(t−1)]).
- Analogue: Λ_ij = the share of neuron i's typical input that comes from neuron j (|w_ji| · mean activation of j, normalised).
  Shock neuron j (h_j = 1, as in ablation) and propagate through the layers. The DebtRank of j is the total downstream loss.
- This is a **network-based importance measure that accounts for propagation**, where weight-graph strength looks only at direct
  neighbours. Test it the way we tested the centralities: Spearman with the actual ablation drop, and top-x % ablation curves.
- Caveat: it is linear and ignores the sign of weights and the ReLU nonlinearity. That is fine as long as we validate it against real ablation.

### B5. Percolation view of H3 (L7)
H3 is the random-failure-vs-attack experiment of L7, so measure it the network way too:
- Plot the **giant-component size S(f)** under random and targeted removal next to the accuracy curve.
- Molloy–Reed: f_c = 1 − 1/(κ − 1) with κ = ⟨k²⟩/⟨k⟩. On digits κ ≈ 14 (64-64) and 57 (256-256), so f_c ≈ 0.93 and 0.98: the
  co-activation graph should stay connected long after accuracy has collapsed. That would be a clear finding in itself:
  **graph connectivity is not computational function**. It also fits the absence of hubs (L7: attack vs failure differs strongly only for γ < 3).
- Do the same on the **weight graph** (layered and directed): track the share of input→output paths left after removal. Its collapse
  should follow accuracy much more closely, consistent with weight-graph strength being the better importance measure.

### B6. Homophily by preferred digit, and k-core (L11)
- **Attribute assortativity** of the co-activation graph by preferred digit (`nx.attribute_assortativity_coefficient`), with the same
  shuffled-label baseline as for NMI. This is the L11 measure of homophily and a partition-free complement to NMI, because it does
  not depend on Louvain. Compare trained and untrained networks.
- **k-core number** (`nx.core_number`) as one more centrality for the H3 rankings; L11 shows the core predicts spreading better than
  degree. Cheap to add, though given ρ(k, activity) it will probably also track activity.

---

## Suggested priority
1. B1 Statistically validated network: addresses the activity confound and the threshold choice at once.
2. B2 + B3 RMT filtering with eigenvector–digit alignment, and the MST: small extensions of code we already have.
3. B5 Percolation curves + Molloy–Reed: cheap, and central to the course.
4. B6 Assortativity by digit + k-core: very cheap.
5. Part A (b) Fitness null with η = activity.
6. B4 DebtRank on the weight graph; Part A (a) attachment-rate test over training: both new, and worth doing if time allows.

Not recommended: fitting Yule/Simon/Price/BA to our graphs, and the L8, L9 and L10 models (no process in our setting spreads along edges).
