# What kind of network is the co-activation graph? (10 Dec 2026)

**Setup:** MNIST, MLP 128-128, seeds 0–9, co-activation graph at density 10 % (as in `run_main.py`). Mean ± SD over the 10 seeds.
**Code:** `run_degree_check.py`; all seeds with `bash results_mnist_seeds/code/run_degree_seeds.sh` (about 4 min), aggregate with
`python results_mnist_seeds/code/agg_degree.py`.
**Data:** `results_mnist_seeds/degree_summary_mnist.json`; per seed `results_mnist_seeds/per_seed/seedN/degree_mnist.json` and `.../seedN/figures/degree_mnist.png`.
**Figures for the report:** `results_mnist_seeds/figures/degree_summary_mnist.png` (10 seeds) and `results_mnist_seeds/per_seed/seed0/figures/degree_mnist.png` (the distributions of one seed).

**Note:** these models were retrained on this machine with MNIST from OpenML. Per-seed values differ slightly from `main_mnist.json`
(e.g. seed 0, clustering 0.486 vs 0.469), but the means match the earlier results (Q 0.47 ± 0.02 trained, 0.33 ± 0.03 untrained).

## Numbers

| | trained | untrained | Erdős–Rényi | same degrees (configuration) | geometric (random points, d = d_eff) | Barabási–Albert |
|---|---|---|---|---|---|---|
| CV of degree | 0.46 ± 0.02 | 0.67 ± 0.07 | 0.19 | = data | 0.19 | 0.62 |
| k_max / ⟨k⟩ | **2.03 ± 0.08** | 2.80 ± 0.30 | 1.55 | = data | 1.56 | **3.98** |
| ⟨k²⟩/⟨k⟩² | 1.21 ± 0.02 | 1.46 ± 0.10 | | | | |
| clustering C | **0.47 ± 0.01** | 0.38 ± 0.02 | 0.10 | 0.14 | 0.26 | 0.18 |
| mean path length L | 2.39 ± 0.02 | 2.27 ± 0.04 | 1.97 | 2.04 | 2.12 | 2.00 |
| degree assortativity r | **+0.17 ± 0.04** | +0.27 ± 0.06 | 0.00 | −0.02 | +0.16 | −0.04 |
| modularity Q (Louvain, unweighted) | 0.47 ± 0.02 | 0.33 ± 0.03 | 0.16 | 0.15 | 0.28 | 0.15 |
| small-world σ = (C/C_ER)/(L/L_ER) | 3.9 ± 0.1 | 3.3 ± 0.1 | | | | |
| slope of log C(k) vs log k | −0.12 ± 0.02 | −0.05 ± 0.08 | | | | |
| effective dimension d_eff (participation ratio) | 17.9 ± 1.0 | 46.7 ± 2.6 | | | | |

The null columns give the trained network's nulls (SD across seeds ≤ 0.03 everywhere). The untrained network's nulls are similar.
The geometric null draws as many random samples as the data has test images (10,000), so its correlations carry the same sampling
noise as the data's (fixed 11 Dec 2026; before, it used 200 samples, which put its C and Q about 0.02–0.03 too high).
⟨k⟩ = 25.3 in every graph (density 10 %, N ≈ 256).

## Power-law test (Clauset, Shalizi & Newman 2009; tail of at least 50 nodes as in Broido & Clauset 2019)

| | α | tail nodes | power law rejected (bootstrap p < 0.1) | exponential fits better | log-normal fits better | power law fits better | α in (2, 3) |
|---|---|---|---|---|---|---|---|
| trained | 8.5 ± 1.3 | 64 ± 9 | 4 / 10 | 8 / 10 | 5 / 10 | **0 / 10** | **0 / 10** |
| untrained | 4.5 ± 1.0 | 94 ± 29 | 10 / 10 | 10 / 10 | 10 / 10 | **0 / 10** | 1 / 10 |

("Fits better" means a likelihood-ratio test with p < 0.1.)

How to read the trained row: in 6 of 10 seeds the bootstrap does not reject a power law. That happens because the fitted tail is
short (the top 25 % of neurons, spanning less than a factor of 2 in k), and on such a short range almost any decreasing shape passes.
The likelihood-ratio tests, which compare the alternatives directly, favour the exponential in 8 of 10 seeds and the power law in none.
The exponent is about 8.5, never in the scale-free range 2 < γ < 3 required by the "strong" criterion of Broido & Clauset, and in
which the hub effects of Lectures 6, 7 and 10 occur.

## Classification

**Not scale-free.** There are no hubs: the largest degree is 2.0 × ⟨k⟩, against 4.0 × in a Barabási–Albert graph of the same size and
mean degree, and ⟨k²⟩/⟨k⟩² = 1.2. No seed gives an exponent in 2 < γ < 3, and no seed favours the power law over the alternatives.
In the classes of Amaral et al. (2000) it is a **single-scale** network: its degree distribution has a fast-decaying tail. It is wider
than Erdős–Rényi (CV 0.46 vs 0.19) because neurons differ in activity (degree correlates with mean activation). This is a fitness or
hidden-variable effect (L4, L6), not a growth effect, so the growth models of L6 (Yule, Simon, Price, Barabási–Albert) do not apply.

**What it is instead: a dense, assortative, highly clustered, modular small-world network, generated as a geometric (similarity) graph.**
- *Small world:* C is 4.7× the Erdős–Rényi value at a path length only 20 % longer (σ = 3.9 ± 0.1, every seed). Caveat: at 10 %
  density short paths are nearly automatic, so the claim rests on the clustering.
- *The clustering is not a degree effect:* the configuration model keeps every degree, and C falls to 0.14.
- *Assortative* (r = +0.17 ± 0.04, while every random null is ≤ 0): high-degree neurons link to each other, as in social and geometric
  networks and unlike Barabási–Albert graphs.
- *Not hierarchical:* C(k) is almost flat (slope −0.12). The hierarchical model of Ravasz & Barabási predicts −1.
- *Geometric by construction:* an edge means that the correlation, i.e. the cosine similarity of two neurons' centred activation
  vectors, exceeds a threshold. That is a (soft) random geometric graph in activation space, and the triangle inequality of that
  space produces the clustering and the transitivity noted by Zalesky et al. (2012). Random points in the same effective dimension,
  thresholded the same way, reproduce the positive assortativity (+0.16) and part of the clustering (0.26 of 0.47) and modularity
  (0.28 of 0.47). The rest is structure beyond isotropic geometry: neurons form *clusters* in activation space (the communities), and
  differ in activity (the broader degrees). A model with both ingredients, a hidden degree (fitness) plus a similarity space, is the
  S¹ model of Serrano, Krioukov & Boguñá (2008).

## Consequence for H1: training compresses the representation, and Q rises beyond that
Training lowers the effective dimension of the activations from 46.7 to 17.9 (−28.8 ± 2.1). In a geometric graph a lower dimension
alone raises modularity. Paired by seed:

| trained − untrained | data | geometric null |
|---|---|---|
| ΔQ | +0.14 ± 0.04 (10/10 seeds > 0) | +0.06 ± 0.00 |
| ΔC | +0.09 ± 0.03 | +0.07 ± 0.01 |

The dimension effect accounts for **43 ± 11 %** of the rise in Q. The data's rise exceeds the geometric null's in **10/10 seeds**.
H1 therefore survives this null, with a sharper wording: training compresses the representation, which raises modularity by about
0.06, and it also groups the neurons into clusters, which adds about another 0.08.

## Report-ready paragraph (draft)
> The co-activation graph is not scale-free (10 seeds). Its largest degree is 2.0 ± 0.1 times the mean (4.0 in a Barabási–Albert graph
> of the same size and mean degree). Fitted to the tail after Clauset et al. (2009), the exponent is γ = 8.5 ± 1.3, never in the
> scale-free range 2 < γ < 3, and likelihood-ratio tests favour an exponential tail in 8 of 10 seeds and a power law in none. The
> degree distribution is single-scale (Amaral et al., 2000), wider than Erdős–Rényi because neurons differ in activity. The graph is a
> dense, assortative (r = 0.17 ± 0.04) and highly clustered small-world network: C = 0.47 ± 0.01 against 0.10 for Erdős–Rényi and 0.14
> for a degree-preserving null, at a similar path length (σ = 3.9 ± 0.1). This follows from its construction: thresholding correlations
> links neurons whose activation vectors are close, so the graph is a geometric (similarity) graph. A random geometric graph of the same
> effective dimension reproduces its assortativity and 55–60 % of its clustering and modularity. Because training lowers the
> effective dimension (47 → 18), we use this geometric graph as an additional null for H1: it accounts for 43 ± 11 % of the rise in Q,
> and the observed rise exceeds it in every seed.

## References for this section
- A. Clauset, C. R. Shalizi, M. E. J. Newman, Power-law distributions in empirical data, SIAM Review 51, 2009 (L6).
- A. D. Broido, A. Clauset, Scale-free networks are rare, Nature Communications 10, 2019 (L6).
- L. A. N. Amaral, A. Scala, M. Barthélémy, H. E. Stanley, Classes of small-world networks, PNAS 97, 11149, 2000.
- D. J. Watts, S. H. Strogatz, Collective dynamics of 'small-world' networks, Nature 393, 1998.
- E. Ravasz, A.-L. Barabási, Hierarchical organization in complex networks, Phys. Rev. E 67, 026112, 2003.
- M. Á. Serrano, D. Krioukov, M. Boguñá, Self-similarity of complex networks and hidden metric spaces, PRL 100, 078701, 2008.
- A. Zalesky, A. Fornito, E. Bullmore, On the use of correlation as a measure of network connectivity, NeuroImage 60, 2012.
