# Mechanistic Interpretability of Neural Networks — a network science approach

Network Science (UZH) final project. We train small neural networks (MLPs) on handwritten digits,
turn them into **co-activation graphs** and test whether network-science methods reveal how they compute,
and whether they can find a planted **backdoor** (safety extension).

## The graph
- **Nodes:** hidden neurons of the MLP (both hidden layers; dead neurons dropped)
- **Edges:** undirected, between two neurons whose activations over the test images correlate with Pearson r > τ (default τ = 0.3, positive correlations only)
- **Weights:** the correlation r
- Why not the weight graph: an MLP is a layered DAG (no triangles, no reciprocity, equal degrees per layer), so many course measures are trivial there.

## Hypotheses
- **H1** Training makes the co-activation graph more modular than an untrained network and a degree-preserving null model.
- **H2** Communities correspond to digit classes (NMI vs a shuffled-label baseline) and are functionally specific (community ablation hits specific digits).
- **H3** Ablating high-centrality neurons hurts accuracy more than ablating random ones.
- **H4** A backdoor (white square → "7") shows up in the network structure.
- **H5** Ablating the backdoor structure removes the backdoor while keeping clean accuracy.
- **Auditor test (to do):** detect a backdoored model from graph measures on clean data only.

## Run
```bash
pip install -r requirements.txt
python run_main.py --data digits          # ~5 s, offline (sklearn 8x8 digits)
python run_backdoor.py --data digits
python run_main.py --data mnist --hidden 128 128      # MNIST via OpenML (downloads once)
python run_backdoor.py --data mnist --hidden 128 128
python run_degree_check.py --data digits  # is the graph scale-free? what is it instead?
python run_degree_check.py --data mnist --hidden 128 128
```
Results go to `results/*.json`, figures to `results/figures/`.

## Code
- `src/model.py` — data (digits / MNIST), backdoor trigger and poisoning, MLP training (scikit-learn), numpy forward pass with neuron ablation
- `src/graphs.py` — co-activation graph (Pearson by default, `method="spearman"` optional), Louvain communities, degree-preserving null model, preferred class + NMI with shuffle baseline, centrality rankings
- `run_main.py` — H1–H3, threshold sensitivity, per-community ablation
- `run_backdoor.py` — H4–H5
- `run_degree_check.py` — degree distribution and network type: power-law test (Clauset et al. 2009, tail ≥ 50 nodes), comparison with Erdős–Rényi, configuration-model, random-geometric and Barabási–Albert graphs of the same size; `results/degree_<data>.json`, `results/figures/degree_<data>.png`

## Preliminary results (sklearn digits, 8x8, MLP 64-64, seed 0)
These are a first run on the small offline dataset; MNIST and multiple seeds are next.

| | trained | untrained |
|---|---|---|
| test accuracy | 97.0% | – |
| Q (Louvain, density-matched 10%) | 0.51 | 0.43 |
| Q of degree-preserving null | 0.22 | 0.21 |
| NMI communities vs preferred digit | 0.41 (chance 0.11) | 0.47 (chance 0.16) |

- **H1:** both graphs are far more modular than the null model; trained slightly more than untrained (excess Q 0.29 vs 0.22). Caveat: even a random network has structure because the inputs are structured → the untrained baseline is essential.
- **H2:** NMI is ~4× chance, but an untrained network also scores high → class structure partly comes from the input data, not learning. **Community ablation is strongly digit-specific:** e.g. ablating an 18-neuron community destroys digits 1, 4, 7 (≈90–100 pp drop) and leaves the rest almost intact, while random 18-neuron sets cause at most ≈30 pp drop on any digit.
- **H3:** so far *not* supported: centrality-based ablation (strength, betweenness, PageRank) is about as harmful as random ablation.
- **Backdoor:** poisoning 10% of training images gives 95% attack success with almost unchanged clean accuracy (96.5% vs 97.0%). Ranking neurons by how much more they fire with the trigger, ablating the top 8 drops attack success to 11% (clean accuracy 90%), top 10 → 2% (84%). The community of the mixed-input graph containing 8 of the top-10 trigger neurons (26 neurons): ablating it → 0% attack success (clean 75%); random 26 neurons → 80% attack success (clean 80%). Note: finding these neurons used knowledge of the trigger; the auditor test without the trigger is still open. The backdoor neurons are mostly *not* silent on clean data (only 1 is).

## Review notes
- [docs/review-2026-12-07.md](docs/review-2026-12-07.md): detailed answers on null model, ablation, centrality control and backdoor (MNIST, 10 seeds).

## Open questions / next steps
- MNIST (28x28) and 5+ seeds with error bars; larger hidden layers
- Better null models (weighted rewiring, shuffled-label training)
- Auditor test: compare graph measures of clean vs backdoored models across seeds without using the trigger
- Training dynamics: Q and NMI over checkpoints
- Questions for TAs: correlation network as main object OK? ablation as robustness part OK? backdoor extension in scope?
