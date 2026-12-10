# Notes on each Method Paper

## Horta, Tiddi, Little & Mileo (2021)

✓ *Extracting knowledge from deep neural networks through graph analysis.* Future Generation Computer Systems. [doi:10.1016/j.future.2021.02.009](https://doi.org/10.1016/j.future.2021.02.009)

1. "Classes with high numbers of shared neurons are responsible for most of the mistakes in the DNN. This is an evidence that overlapping nodes in the graph might indicate which neurons in the DNN should be considered for a **fine-tuning process** to better differentiate the overlapping classes."
2. Discusses combining "a graph representation of embedding vectors" with co-activation graphs, where the **embedding vectors approach** is concerned with "connecting input instances to neurons in the hidden layers" and the co-activation graph with "exploring relationships between pairs of neurons in the hidden layers and the output layer".
3. Raises *limitation of measuring the contribution of input variables*, or – in an extended version – the contribution of neurons in hidden layers to the output layer as a means to provide explanations for the model. Alas, this strategy **cannot** be used on modern networks due to their complex nature (e.g. CNNs or RNNs).
4. Raises the issue that **decompositional rule extraction models** (REM) cannot be used on CNNs.
5. **Pedagocial REMs** do not depend on the DNN structure and consequently cannot explain the inner workings of hidden layers. They use the DNN as a black box.
6. Current works on **eclectic REMs** – the combination of _decompositional_ and _pedagogical_ REMs – apply the technique only on top of fully-connected layers.
7. Mentions the link to **neuroscience**.
8. Doubles down on the **essence** of our research question: "The key idea behind the notion of the co-activation graph is that it can be used to extract and represent knowledge from trained Deep Neural Networks (DNNs) and use it to better understand how the hidden part of the model works." and "The main idea of the co-activation graph is to create a relation between pairs of neurons in any depth of the hidden layers and neurons in the output classes, since the latter are more comprehensible for humans."
9. They define the co-activation graph:
    - Undirected weighted graph: $G = (V, E)$ 
    - Set of neurons: $V = \{v_0, v_1, \ldots, v_n\}$
    - Weighted relationships: $e_{ij} = (v_i, v_j, w)$
    - Statistical correlation between the activation values of $v_i$ and $v_j$: $w_ij$.
    - Computing $w_{ij}$: given a data sample $S$, feed the DNN with $S$. Then extract the sets of activation values $A(v_i, S) = \{a_{i0}, a_{i1}, \ldots, a_{in}\}$ and $A(v_j, S) = \{a_{j0}, a_{j1}, \ldots, a_{jn}\}$, where $a_{i0}$ is a single activation value of neuron $v_i$ for a single data input $s_0 \in S$. The weight $w_{ij}$ is then obtained by applying a statistical correlation to $A(v_i, S)$ and $A(v_j, S)$, as in Eq. (1):

      $$w_{ij} = \mathrm{\rho}\big(A(v_i, S),\, A(v_j, S)\big) \tag{1}$$

    - **Their reason for Spearman** (Sec. 3, p. 111, the only justification in the paper): "We chose to use Spearman coefficient since we do not expect linear relationships between neurons' activation values." Pearson and Kendall are not discussed, and the choice is not tested. Spearman captures any *monotone* relation, not only linear ones. Their graphs are built on CNNs, with each convolutional filter's activation map averaged to one value (average pooling), so they have far fewer exact zeros than our ReLU MLP.
    - **Their threshold:** 0.3, "chosen empirically aiming to maintain only connections with a significant positive correlation and without partitioning the graph into multiple components" (Sec. 4.1.1). Our τ = 0.3 matches it; it has no stronger justification, so we rely on the threshold-sensitivity sweep.
    - **Our project uses Pearson instead of Spearman** (`np.corrcoef` in `src/graphs.py`). Pearson keeps the magnitudes of the activations, which is what a downstream neuron receives through its weights. It also makes the co-activation graph a geometric graph: Pearson's $r$ is the cosine of the angle between two centred activation vectors (see `docs/network-type.md`).

    $$w_{ij} = \mathrm{r}\big(A(v_i, S),\, A(v_j, S)\big) \tag{1}$$


    - **Pearson vs Spearman, tested** (MNIST 128-128, seeds 0–9, density 10 %, mean ± SD; `results_mnist_seeds/code/spearman_check.py`, summary in `results_mnist_seeds/spearman_summary_mnist.json`, figure `results_mnist_seeds/figures/spearman_check_mnist.png`):
        - *The correlations barely differ* ($r$ vs $\rho$ over all neuron pairs: 0.965 ± 0.004 trained, 0.977 ± 0.001 untrained), *but the graphs do:* only 69 ± 2 % of edges are shared (trained), and the Louvain partitions agree only moderately (NMI 0.56 ± 0.06). About 46 % of activations are exactly 0 (ReLU), all tied in the ranks.
        - *H1 holds with both.* Q trained/untrained: Pearson 0.47 / 0.33, Spearman 0.43 / 0.34. The rise with training is smaller under Spearman (+0.09 ± 0.03 vs +0.14 ± 0.04) but positive in 10/10 seeds with both.
        - *H2 (NMI) is weaker under Spearman.* NMI of the trained network: 0.53 ± 0.06 (Pearson) vs 0.38 ± 0.05 (Spearman), higher with Pearson in 10/10 seeds. It is still 6.5× chance with Spearman (9× with Pearson). The training effect on NMI shrinks from +0.18 ± 0.06 (10/10 seeds) to +0.07 ± 0.05 (9/10 seeds). So "class structure is mostly learned" depends partly on the choice of Pearson.
        - *H2 (removing one module, mean ablation) is weak with both and weaker with Spearman:* overall drop 6.5 vs 3.8 pp random (Pearson; 43 % of modules above the random 95th percentile) vs 6.2 vs 4.1 pp (Spearman; 21 %).
        - *H3 confound unchanged:* co-activation strength tracks mean activation equally under both (Spearman ρ 0.68 vs 0.69).
        - Possible reason for the NMI gap: "preferred digit" is defined by mean activation, a magnitude, which Pearson uses and Spearman discards. *Report:* keep Pearson as the main measure (magnitudes are what the next layer sums), and give Spearman as a robustness check: H1 is robust, H2 is weaker.
10. They use average pooling to extract a single value for convolutional filters: "Filters in convolutional layers will output multiple values since they have different activation values for each region in the input."


