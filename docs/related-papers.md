# Papers that extend our methods (collected 10 Dec 2026)

Grouped by the part of the project each paper extends. Each entry says **what it adds** relative to what we do now
(co-activation graph → Louvain → nulls → NMI → zero/mean ablation → backdoor localisation → auditor test).
✓ = title, authors and venue/ID checked online on 10 Dec 2026; the others are standard references cited from memory.

---

## 1. Neuron graphs and modularity in neural networks (H1, H2)

| Paper | What it adds to our method |
|---|---|
| ✓ Horta, Tiddi, Little & Mileo (2021). *Extracting knowledge from deep neural networks through graph analysis.* Future Generation Computer Systems. [doi:10.1016/j.future.2021.02.009](https://doi.org/10.1016/j.future.2021.02.009) | **Closest precedent for our graph:** neurons as nodes, edges = correlation of activations, then centrality and community detection related to classes. Good to cite as prior work, and a check that our setup is standard. |
| ✓ Hod, Filan, Casper, Critch & Russell (2022). *Quantifying local specialization in deep neural networks.* [arXiv:2110.08058](https://arxiv.org/abs/2110.08058) | Clusters neurons by **weights or activation correlations** (spectral clustering), then scores each cluster by **importance** (lesion effect vs random sets) and **coherence** (consistent link to input features). This is a more rigorous version of our H2 module ablation, with a ready-made statistical test. Code is public. |
| ✓ Filan, Casper, Hod, Wild, Critch & Russell (2021). *Clusterability in neural networks.* [arXiv:2103.03386](https://arxiv.org/abs/2103.03386) | Modularity on the **weight graph**, with a **shuffled-weights null** that keeps each layer's weight distribution. Trained networks are more clusterable than at init: the weight-graph counterpart of H1. Relevant because our weight-graph strength beat co-activation centrality. |
| ✓ Lange, Rolnick & Kording (2022). *Clustering units in neural networks: upstream vs downstream information.* TMLR. [arXiv:2203.11815](https://arxiv.org/abs/2203.11815) | Our co-activation graph is an **"upstream"** (input-driven) similarity. They show that modules from upstream similarity differ from modules from **"downstream"** similarity (effect on outputs). This may explain why our modules match digits (NMI) but mean-ablating them does little. Suggests building a second graph from output gradients or ablation effects. |
| ✓ Patil, Michael & Dovrolis (2023). *Neural Sculpting: uncovering hierarchically modular task structure in neural networks through pruning and network analysis.* NeurIPS. [arXiv:2305.18402](https://arxiv.org/abs/2305.18402) | Prunes units and edges first, then runs network analysis to recover **hierarchical** modules; tested on MNIST-based tasks. An extension from flat Louvain communities to a module hierarchy. |
| ✓ Csordás, van Steenkiste & Schmidhuber (2021). *Are neural nets modular? Inspecting functional modularity through differentiable weight masks.* ICLR. [arXiv:2010.02066](https://arxiv.org/abs/2010.02066) | Learns binary masks to find the subnetwork **needed** for each function (e.g. per digit). A causal definition of a "module" to compare against our correlational communities. |
| ✓ Zhang, Zeng, et al. (2023). *Emergent modularity in pre-trained transformers.* Findings of ACL. [arXiv:2305.18390](https://arxiv.org/abs/2305.18390) | Groups neurons into functional modules in transformers, perturbs them, and tracks them over training: **modules stabilise before individual neurons do**. A template for our "Q and NMI over checkpoints" next step. |
| Liu, Gan & Tegmark (2023). *Seeing is believing: brain-inspired modular training for mechanistic interpretability.* [arXiv:2305.08746](https://arxiv.org/abs/2305.08746) | Trains with a wiring-length penalty so that modules become visible in the weight graph. An intervention version of H1: does more modular training make modules more functional? |
| ✓ La Malfa, La Malfa, Nicosia & Latora (2021). *Characterizing learning dynamics of deep neural networks via complex networks.* ICTAI. [arXiv:2110.02628](https://arxiv.org/abs/2110.02628) | Node strength and layer-level metrics on the **weight graph across training**; these separate good from bad networks. A direct extension for training dynamics and weight-graph centrality. |
| ✓ Scabini & Bruno (2023). *Structure and performance of fully connected neural networks: emerging complex network properties.* Physica A 615. [arXiv:2107.14062](https://arxiv.org/abs/2107.14062) | About 4,000 MLPs as weighted graphs: **neuron centrality in the weight graph predicts performance**. Independent support for our H3 finding that weight-graph strength matters more than co-activation strength. |
| ✓ Corneanu, Madadi, Escalera & Martínez (2019). *What does it mean to learn in deep networks? And, how does one detect adversarial attacks?* CVPR. [doi:10.1109/CVPR.2019.00489](https://doi.org/10.1109/CVPR.2019.00489) | Builds functional graphs from neuron activation correlations and studies their **topology** (persistent homology) during learning and under adversarial inputs. Extends our graph measures from modularity to topological ones. |

## 2. Null models and graph construction for correlation matrices (H1 null-model critique)

| Paper | What it adds to our method |
|---|---|
| MacMahon & Garlaschelli (2015). *Community detection for correlation matrices.* PRX 5, 021006. [arXiv:1311.1924](https://arxiv.org/abs/1311.1924) | Already used. **Next step from the same paper:** optimise communities directly on C_structured instead of only scoring the Louvain partition of the thresholded graph. |
| ✓ Almog, Buijink, …, Garlaschelli (2019). *Uncovering functional signature in neural systems via random matrix theory.* PLoS Comput Biol 15(5). [doi:10.1371/journal.pcbi.1006934](https://doi.org/10.1371/journal.pcbi.1006934) | Applies the RMT null to (biological) neurons, **keeps negative correlations**, and finds modules that are positive within and negative between. We currently drop negative r. No threshold needed. |
| ✓ Masuda, Kojaku & Sano (2018). *Configuration model for correlation matrices preserving the node strength.* PRE 98, 012312. [doi:10.1103/PhysRevE.98.012312](https://doi.org/10.1103/PhysRevE.98.012312) | A **strength-preserving null for correlation matrices** (not for thresholded graphs). This is the "weighted rewiring" from our next-steps list, done in a principled way; MATLAB code is available. |
| ✓ Kojaku & Masuda (2019). *Constructing networks by filtering correlation matrices: a null model approach.* [arXiv:1903.10805](https://arxiv.org/abs/1903.10805) | Uses that null to decide **which edges are significant**, instead of a fixed τ = 0.3 or 10 % density. Replaces our threshold-sensitivity sweep with a single principled graph. |
| ✓ Zalesky, Fornito & Bullmore (2012). *On the use of correlation as a measure of network connectivity.* NeuroImage 60(4). [doi:10.1016/j.neuroimage.2012.02.001](https://doi.org/10.1016/j.neuroimage.2012.02.001) | Shows that **correlation networks are more clustered than random by construction** and that rewiring nulls are therefore wrong. This is the citation for the transitivity argument in our review note. |
| ✓ Bun, Bouchaud & Potters (2017). *Cleaning large correlation matrices: tools from random matrix theory.* Physics Reports 666. [arXiv:1610.08104](https://arxiv.org/abs/1610.08104) | Review of RMT cleaning beyond the Marchenko–Pastur cut (rotationally invariant estimators). Speaks to our caveat that the MP edge is only approximate for sparse ReLU activations. |
| Laloux, Cizeau, Bouchaud & Potters (1999). *Noise dressing of financial correlation matrices.* PRL 83, 1467. | The origin of the MP-edge filtering we use. Useful to cite, and it fits the finance angle. |
| Tumminello, Aste, Di Matteo & Mantegna (2005). *A tool for filtering information in complex systems.* PNAS 102, 10421. | Planar maximally filtered graph: a **threshold-free** sparse graph from a correlation matrix. An alternative graph construction for a robustness check. |
| Friedman, Hastie & Tibshirani (2008). *Sparse inverse covariance estimation with the graphical lasso.* Biostatistics 9(3). | **Partial-correlation** graph: keeps only direct dependencies between neurons and removes the transitivity problem. Zalesky et al. show that partial-correlation graphs are *less* clustered than random, so they give a conservative bound. |
| Rubinov & Sporns (2011). *Weight-conserving characterization of complex functional brain networks.* NeuroImage 56(4). | Modularity for **signed, weighted** networks, if we keep negative correlations. |

## 3. Community detection: robustness and model selection

| Paper | What it adds |
|---|---|
| Traag, Waltman & van Eck (2019). *From Louvain to Leiden: guaranteeing well-connected communities.* Sci Rep 9, 5233. [arXiv:1810.08473](https://arxiv.org/abs/1810.08473) | Louvain can return badly connected or disconnected communities; Leiden fixes this. It is a drop-in replacement (`leidenalg`). |
| Lancichinetti & Fortunato (2012). *Consensus clustering in complex networks.* Sci Rep 2, 336. | Combine many Louvain runs into one stable partition. Louvain is stochastic, and our module-ablation results depend on the partition. |
| Peixoto (2014). *Hierarchical block structures and high-resolution model selection in large networks.* PRX 4, 011047. | Stochastic block model with model selection: it **does not find modules in noise**, so it works as a built-in null model. It also gives a hierarchy (`graph-tool`). |
| Mucha, Richardson, Macon, Porter & Onnela (2010). *Community structure in time-dependent, multiscale, and multiplex networks.* Science 328, 876. | **Multilayer modularity**: tracks communities consistently across training checkpoints or across seeds, instead of matching separate partitions after the fact. |

## 4. Ablation methodology (H2 module ablation, H3 centrality)

| Paper | What it adds |
|---|---|
| Morcos, Barrett, Rabinowitz & Botvinick (2018). *On the importance of single directions for generalization.* ICLR. [arXiv:1803.06959](https://arxiv.org/abs/1803.06959) | Single-neuron ablation; **class selectivity predicts importance poorly**. Matches our finding that co-activation centrality mostly tracks activity. |
| Leavitt & Morcos (2021). *Selectivity considered harmful: evaluating the causal impact of class selectivity in DNNs.* ICLR. [arXiv:2003.01262](https://arxiv.org/abs/2003.01262) | Regularises selectivity up or down and measures the effect on accuracy. Relevant to our "preferred digit" (argmax) labels behind NMI. |
| Zhang & Nanda (2024). *Towards best practices of activation patching in language models: metrics and methods.* ICLR. [arXiv:2309.16042](https://arxiv.org/abs/2309.16042) | Systematic comparison of **zero vs mean vs resample ablation**; results depend on the choice, as we found. Resample ablation is the natural third option for us. |
| ✓ Li & Janson (2024). *Optimal ablation for interpretability.* NeurIPS. [arXiv:2409.09951](https://arxiv.org/abs/2409.09951) | **Optimal ablation:** set the component to the constant that minimises loss. This removes the "shift downstream input" artefact we saw with zero ablation and gives a cleaner measure of how much a module matters. |
| Molchanov, Mallya, Tyree, Frosio & Kautz (2019). *Importance estimation for neural network pruning.* CVPR. [arXiv:1906.10771](https://arxiv.org/abs/1906.10771) | Gradient-based (Taylor) neuron importance. A stronger baseline than weight-graph strength for H3. |
| Albert, Jeong & Barabási (2000). *Error and attack tolerance of complex networks.* Nature 406, 378. | The framing for H3 (targeted attack vs random failure). Foundational rather than an extension, but the right citation for that curve. |

## 5. From neuron graphs to circuits (mechanistic interpretability)

| Paper | What it adds |
|---|---|
| Conmy, Mavor-Parker, Lynch, Heimersheim & Garriga-Alonso (2023). *Towards automated circuit discovery for mechanistic interpretability* (ACDC). NeurIPS. [arXiv:2304.14997](https://arxiv.org/abs/2304.14997) | Finds the **causal** computational subgraph by pruning edges whose ablation does not change outputs. This is a directed, causal graph, where ours is correlational. |
| Ameisen, Lindsey, et al. (2025). *Circuit tracing: revealing computational graphs in language models.* [transformer-circuits.pub](https://transformer-circuits.pub/2025/attribution-graphs/methods.html) | **Attribution graphs:** nodes are interpretable features, edges are linear attributions, per input. This is the current state of the art in "network of a neural network", and graph pruning and clustering are central to it. |
| Elhage et al. (2022). *Toy models of superposition.* [arXiv:2209.10652](https://arxiv.org/abs/2209.10652) | Neurons can be **polysemantic**, so assigning each neuron one preferred digit (argmax) loses information. Motivates soft or overlapping communities. |
| Bricken et al. (2023). *Towards monosemanticity: decomposing language models with dictionary learning.* [transformer-circuits.pub](https://transformer-circuits.pub/2023/monosemantic-features) | Sparse autoencoder **features as nodes** instead of raw neurons. A possible extension: build the co-activation graph on SAE features. |

## 6. Backdoor localisation and trigger-free auditing (H4, H5, auditor test)

| Paper | What it adds |
|---|---|
| Gu, Dolan-Gavitt & Garg (2017). *BadNets.* [arXiv:1708.06733](https://arxiv.org/abs/1708.06733) | The patch-trigger attack we plant. Cite it as the threat model. |
| Liu, Dolan-Gavitt & Garg (2018). *Fine-Pruning: defending against backdooring attacks on deep neural networks.* RAID. [arXiv:1805.12185](https://arxiv.org/abs/1805.12185) | Prunes neurons that are **dormant on clean data**, then fine-tunes. Our result (only 0.3 ± 0.7 neurons are silent on clean data) suggests that pruning alone would fail here, which is a good contrast to discuss. |
| Chen et al. (2018). *Detecting backdoor attacks on deep neural networks by activation clustering.* [arXiv:1811.03728](https://arxiv.org/abs/1811.03728) | Clusters **activations of training samples** per class; poisoned samples form their own cluster. A trigger-free method that works on samples rather than neurons. |
| Tran, Li & Madry (2018). *Spectral signatures in backdoor attacks.* NeurIPS. [arXiv:1811.00636](https://arxiv.org/abs/1811.00636) | Poisoned samples show up along the **top singular vector** of the representations. Spectrally close to our RMT decomposition: check whether the backdoor sits in one of the structured eigenmodes. |
| Wang et al. (2019). *Neural Cleanse: identifying and mitigating backdoor attacks in neural networks.* IEEE S&P. | Reconstructs a minimal trigger for each class and flags outliers. The standard trigger-free baseline for our auditor test. |
| ✓ Wu & Wang (2021). *Adversarial neuron pruning purifies backdoored deep models.* NeurIPS. [arXiv:2110.14430](https://arxiv.org/abs/2110.14430) | Finds backdoor neurons as those **most sensitive to adversarial neuron perturbation**, using only a little clean data and no trigger. A trigger-free ranking to compare with our graph-based ranking (H5). |
| ✓ Zheng, Tang, Li & Liu (2022). *Data-free backdoor removal based on channel Lipschitzness.* ECCV. [arXiv:2208.03111](https://arxiv.org/abs/2208.03111) | Flags backdoor units from **weights alone** (upper bound on each unit's Lipschitz constant). Fits our finding that the weight graph is more informative than the co-activation graph. |
| ✓ Kolouri, Saha, Pirsiavash & Hoffmann (2020). *Universal Litmus Patterns: revealing backdoor attacks in CNNs.* CVPR. [arXiv:1906.10842](https://arxiv.org/abs/1906.10842) | **Model-level detection** trained on many clean and backdoored models. This is the auditor-test setup; our 10 seeds × {clean, backdoored} is a small version of it. |
| ✓ Xu, Wang, Li, Borisov, Gunter & Li (2021). *Detecting AI Trojans using meta neural analysis* (MNTD). IEEE S&P. [arXiv:1910.03137](https://arxiv.org/abs/1910.03137) | Meta-classifier over **shadow models**. We could train a classifier on graph features (per-community Q, spectra, strength distributions) the same way. |
| ✓ Zheng, Zhang, Wagner, Goswami & Chen (2021). *Topological detection of trojaned neural networks.* NeurIPS. [arXiv:2106.06469](https://arxiv.org/abs/2106.06469) | **Closest network-science auditor:** persistent homology of neuron-correlation structure. Trojaned models show "shortcut" structure from input to output layers. Code is public (TopoXLab/TopoTrojDetection). |
| Goldwasser, Kim, Vaikuntanathan & Zamir (2022). *Planting undetectable backdoors in machine learning models.* FOCS. [arXiv:2204.06974](https://arxiv.org/abs/2204.06974) | Theoretical limit: some backdoors cannot be detected. Useful for framing a negative auditor result. |

## 7. Comparing seeds and training dynamics

| Paper | What it adds |
|---|---|
| Li, Yosinski, Clune, Lipson & Hopcroft (2016). *Convergent learning: do different neural networks learn the same representations?* ICLR. [arXiv:1511.07543](https://arxiv.org/abs/1511.07543) | Matches neurons **across seeds** via activation correlations. This would let us ask whether the same communities appear in every seed, not just whether Q is similar. |
| Kornblith, Norouzi, Lee & Hinton (2019). *Similarity of neural network representations revisited* (CKA). ICML. [arXiv:1905.00414](https://arxiv.org/abs/1905.00414) | Compares representations across seeds, layers and checkpoints, for example to measure how far the untrained and trained networks differ. |
| Martin & Mahoney (2021). *Implicit self-regularization in deep neural networks: evidence from random matrix theory.* JMLR 22. [arXiv:1810.01075](https://arxiv.org/abs/1810.01075) | Applies RMT to **weight matrices** (heavy-tailed spectra as training progresses). It complements our RMT analysis of activation correlations and links it to the weight graph. |

---

## Suggested reading order (highest payoff for the open points)
1. **Hod et al. 2022**: same graph types, with an importance/coherence test that fixes the weak H2 ablation design.
2. **Masuda et al. 2018 + Kojaku & Masuda 2019**: the weighted null model and a threshold-free graph.
3. **Lange et al. 2022**: explains why correlation modules ≠ causal modules; suggests a downstream graph.
4. **Zhang & Nanda 2024 / Li & Janson 2024**: ablation choice (zero/mean/resample/optimal).
5. **Zheng et al. 2021 (topological trojan detection) + Wu & Wang 2021 (ANP)**: templates for the trigger-free auditor test.
