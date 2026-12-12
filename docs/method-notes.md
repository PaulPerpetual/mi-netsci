# Notes on each Method Paper

## Horta, Tiddi, Little & Mileo (2021)

✓ *Extracting knowledge from deep neural networks through graph analysis.* Future Generation Computer Systems. [doi:10.1016/j.future.2021.02.009](https://doi.org/10.1016/j.future.2021.02.009)

### Overview and Inspirations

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


10. They use average pooling to extract a single value for convolutional filters: "Filters in convolutional layers will output multiple values since they have different activation values for each **region** in the input."

    - **Local average pooling** (window $k \times k$, stride $s$) on a feature map $X$ with $C$ channels, height $H$ and width $W$:

      $$Y_{c,i,j}=\frac{1}{k^2}\sum_{m=0}^{k-1}\sum_{n=0}^{k-1}X_{c,\; is+m,\; js+n},$$

      where $Y_{c,i,j}$ is the output in channel $c$ at position $(i, j)$, and $X_{c,\, is+m,\, js+n}$ are the $k^2$ input values in its window. The output positions run over $i \in \{0, \ldots, H_\text{out}-1\}$ and $j \in \{0, \ldots, W_\text{out}-1\}$ with $H_\text{out} = \lfloor (H-k)/s \rfloor + 1$ and $W_\text{out} = \lfloor (W-k)/s \rfloor + 1$.
    - **Global average pooling**, which is what Horta et al. need ("a single activation value for each filter"): the window is the whole map, $k = H = W$, so each filter $c$ gives one number per input image:

      $$y_c = \frac{1}{HW}\sum_{h=0}^{H-1}\sum_{w=0}^{W-1}X_{c,h,w}.$$

      This $y_c$ is the activation value $a_{ih}$ of filter $v_i = c$ for input $s_h$ that enters Eq. (1).
    - **Example** (one channel, $4 \times 4$ feature map):

      ```text
      Input feature map (4×4)       local: 2×2 window, stride 2      global: whole map
      ┌────┬────┬────┬────┐
      │  2 │  4 │  1 │  3 │         ┌─────┬─────┐
      ├────┼────┼────┼────┤         │ 3.0 │ 2.0 │                   ┌──────┐
      │  1 │  5 │  0 │  4 │  ────►  ├─────┼─────┤        ────►      │ 3.25 │
      ├────┼────┼────┼────┤         │ 3.0 │ 5.0 │                   └──────┘
      │  6 │  2 │  8 │  4 │         └─────┴─────┘
      ├────┼────┼────┼────┤
      │  0 │  4 │  2 │  6 │         top-left: (2+4+1+5)/4 = 3.0     (sum of all 16 values) / 16
      └────┴────┴────┴────┘                                          = 52 / 16 = 3.25
      ```

      Global pooling gives the same result as averaging the four local outputs: (3.0 + 2.0 + 3.0 + 5.0) / 4 = 3.25. The spatial information (*where* in the image the filter fired) is lost, as the paper notes; only *how strongly on average* remains.

    The **drawback** of average pooling is that _all the elements in a pooling region are considered_, even if many have low magnitude. It weighs down the strong activations because it combines many sparse elements on average.
11. They define a threshold (our $\tau$) to remove relationships with small weights. They validate their approach by conducting experiments on models and datasets with different levels of complexity.
12. They perform community and centrality analysis over a deeper model on more complex data sets. Next to **MNIST _handwritten digits_** they use, **MNIST _fashion_** and **CIFAR-10**. For both MNIST datasets they use two _shallow_ DNNs, whereas for CIFAR-10, they use a state-of-the-art model.
    - MNIST Datasets: Contain 60,000 _training images_ and _10,000_ test images (the usual split), both use the ADAM optimizer. Wilson et al. (NeurIPS 2017, "The marginal value of adaptive gradient methods in machine learning") show that Adam and SGD can reach solutions that differ in how well they generalise. Hence, solutions are different. Rolnick & Kording (2022, from our paper list) found that dropout increases modularity dramatically, while other regularisation has more modest effects. Hence, training choices are known to change modularity. We should test whether the optimizer has an effect on our Q and NMI. Additionally, some of our measures depend directly on the weight magnitudes, for example weight-graph strength in H3. We need to examine **Q and NMI over training checkpoint** to create
        + _Handwritten digits_: **Two convolutional layers** and **three fully connected layers**.
        + _Fashion_: **Three convolutional layers** and **two fully connected layers**.
    - **Adam vs SGD, tested** (MNIST 128-128, seeds 0–2, 10 Dec 2026; `results_mnist_seeds/code/optimizer_check.py`, summary in `results_mnist_seeds/optimizer_summary_mnist.json`). Same initial weights and batch order; only the update rule differs. Adam = sklearn default (lr 0.001); SGD = Nesterov momentum 0.9, lr 0.01 (not tuned). Mean ± SD over 3 seeds:
        + *Accuracy is the same:* 98.1 % (Adam, about 44 epochs) vs 97.9 % (SGD, about 78 epochs).
        + *H1 holds with both:* Q 0.47 vs 0.45 (untrained 0.33). The rise with training is positive in 3/3 seeds with both: Adam +0.15 ± 0.03, SGD +0.12 ± 0.05.
        + *H2 (NMI) is again the sensitive measure:* NMI 0.53 vs 0.45 (chance 0.07 vs 0.08). The rise with training halves: Adam +0.17 ± 0.02, SGD +0.09 ± 0.06 (seed 0 only +0.03).
        + *H3 ordering unchanged:* top-20 % mean ablation, weight-graph strength ≫ co-activation strength > random with both (Adam 26 / 8 / 5 pp; SGD 41 / 16 / 9 pp). Co-activation strength tracks activity equally (ρ 0.68 vs 0.69). SGD networks are more fragile overall: random removal hurts twice as much.
        + *The graph looks somewhat different:* SGD has fewer exact zeros (35 % vs 45 %), more communities (15 vs 10), broader degrees (CV 0.55 vs 0.48) and twice the assortativity (0.32 vs 0.15). The effective dimension is similar (17 vs 18).
        + *Conclusion:* the optimizer is not irrelevant, but the qualitative conclusions survive. H1 and the H3 ordering are robust; the size of the NMI effect (H2) depends on the optimizer, just as it depends on Pearson vs Spearman. Report: "trained with Adam (scikit-learn default); an SGD check (3 seeds) gives the same qualitative results, with a weaker NMI effect."
    - CIFAR-10 Dataset:
        + Contains 10 classes: Dog; Cat; Horse; Frog; Bird; Deer; Airplane; Ship; Truck; Automobile
        + 50,000 training images and 10,000 testing images.
        + DNN: _MobileNetV2_, designd to achieve state-of-the-art results on the challenging _ImageNet_ dataset. Content in order:
            1. Initial convolutional layer,
            2. 19 residual **bottleneck layers**,
            3. Convolutional layer,
            4. Fully connected layer.
        + Bottleneck layer method: Collect the ReLU activation values from the last pointwise convolution, since this is the last transformation that is performed on each bottleneck layer.

            ![MobileNetV2 bottleneck block (inverted residual, linear bottleneck)](figures/mobilenetv2-bottleneck.png)

            Note, during training we favorably average gradients over a batch as this produces more stable weight updates than updating on noisy individual images. Layers like _Batch Normalization_ rely on batch statistics. Deep learning framework (like PyTorch) prepend the **Batch** as the first axis, creating a 4D tensor.

            Example values: output of MobileNetV2's first convolution (32 filters, 3×3, stride 2) on a batch of 64 CIFAR-10 images (32×32×3), i.e. a tensor of shape (64, 32, 16, 16).

            | Axis | Name | Meaning | Example Value |
            |---|---|---|---|
            | 0 | Batch (N) | Which image in the batch you are looking at (e.g., image 0 through 63). | 64 |
            | 1 | C_out | Which filter's output channel/feature map you are looking at. | 32 |
            | 2 | H | Vertical row position (height) inside that feature map. | 16 |
            | 3 | W | Horizontal column position (width) inside that feature map. | 16 |

            Note: the stride is 2, so the filter moves 2 pixels at a time and the 32×32 input is halved to a 16×16 feature map.

            Example of a filter (3×3 vertical-edge detector):

            ```text
            Input Patch (3×3)       Filter Weights (3×3)        Output Cell
            ┌─────┬─────┬─────┐     ┌──────┬──────┬──────┐
            │ 10  │ 10  │  0  │     │  1   │  0   │ -1   │      (10×1 + 10×0 + 0×-1)
            ├─────┼─────┼─────┤     ├──────┼──────┼──────┤    + (10×1 + 10×0 + 0×-1)
            │ 10  │ 10  │  0  │  ×  │  1   │  0   │ -1   │  = + (10×1 + 10×0 + 0×-1)
            ├─────┼─────┼─────┤     ├──────┼──────┼──────┤      ─────────────────────
            │ 10  │ 10  │  0  │     │  1   │  0   │ -1   │      =  30  (Strong vertical edge!)
            └─────┴─────┴─────┘     └──────┴──────┴──────┘
            ```
13. **Communities**: They show that for the **MNIST** _fashion_ and **CIFAR-10** dataset communities semantically align. For community detection they use the **Louvain** algorithm as it – next to label propagation – is one of the cheaper algorithms regarding time complexity (Lovain: $N\log(N)$, Label Propagation: $N$). Both Louvain and (asynchronous) label propagation are **non-deterministic**: results depend on the random node order. We therefore run them over several seeds and report the mean and spread of Q and NMI. This captures the algorithm's own variability. Uncertainty across networks comes from separate training seeds. Also Horta et al. (2021) mention that the Louvain community detection method "outputs a modularity coefficient that can be used to check how the community structure differs from random graphs". They set the resolution to the default value 1.0.

    Example of how the resolution influences explainability (MobileNetV2 on CIFAR-10):

    *Table 2. Communities on MobileNetV2 for CIFAR-10 with default resolution.*

    | Community | Classes |
    |---|---|
    | C1 | Deer; Dog; Horse |
    | C2 | Frog; Bird; Cat |
    | C3 | Airplane; Ship; Truck; Automobile |
    | Modularity | 0.489 |

    *Table 3. Communities on MobileNetV2 for CIFAR-10 with increased resolution.*

    | Community | Classes |
    |---|---|
    | C1 | Deer; Dog; Horse; Frog; Bird; Cat |
    | C2 | Airplane; Ship; Truck; Automobile |
    | Modularity | 0.489 |

    With the coarser partition the communities read as a clean animals vs. vehicles split; at the default resolution the animals split into two groups that are harder to label semantically.

    Note on the resolution direction: in networkx's `louvain_communities`, a resolution > 1 favours more, smaller communities and a resolution < 1 favours fewer, larger ones. The paper defines resolution the other way around: its "increased resolution" (Table 3) means coarser communities, i.e. fewer of them, which corresponds to a networkx resolution < 1. When we vary the resolution, we state the parameter value explicitly rather than "increased/decreased".

    Note on the identical modularity: both tables report Q = 0.489, although the partitions differ (3 vs. 2 communities). Two different partitions rarely give exactly the same Q, and because the resolution enters the modularity formula, Q values computed at different resolutions are not directly comparable. Most likely the paper reports Q at the default resolution for both, or repeated the value. We therefore do not read the equal values as evidence that both partitions are equally good; when we compare partitions, we compute Q for each at the same resolution (1.0).

    Note on **semantie meaning**:
    - Mistakes are more likely to occur between classes that are semantically similar.
    - If we consider that neurons in convolutional layers work as feature extractors, it is plausible to expect that neurons for extracing animal parts are more likely to be found in $C_1$, while vehicle parts are in $C_2$. This claim would require more **rigorous** evaluation.
14. **Centrality**: Identical to our approach. They define a specific neuron as "redundant or less important if we can remove it from the DNN without having a significant **accuracy drop**". Like us they use degree-centrality and PageRank centrality. They also mention that "in the case of a co-activation graph, a node with a high degree corresponds to a neuron that **correlates strongly** with many other neurons" and  "the PageRank centrality of a node indicates its importance by leveraging not only its direct relationships but also the **importance of its neighbours**".
    - Degree Centrality:

    $$D(n_i) = \sum_{j=0}^{N-1}A_{ij}$$

    - PageRank Centrality:

    $$PR(n_i) = \frac{1-d}{N} + d \sum_{n_j\in S_{n_i}}A_{ij}\frac{PR(n_j)}{D(n_j)},$$

    where the "PageRank of each node is first intitialized with value 1". Then, "it is iteratively updated with [the equation above], where $N$ is the total number of nodes in the graph, $S_{n_i}$ a set containing all the neighbors of $n_i$, $A_{ij}$ is the edge weight between two nodes, $d$ is the **damping factor** that control how often one randomly jumps to another node, and $D(n_j)$ is the degree of node $n_j$. This iterative process ends when the PageRank of each node from the previous iteration differs from the current iteration by less than a predefined epsilon, which was set to **0.001** in our experiments."
    They used the following step-process to test whether centrality and importance correlate:
    1. Calculate node centrality in the co-activation graph
    2. Pick the node with the highest (or lowest) centrality
    3. Remove the respective neuron from the DNN and from the co-activation graph
    4. Check the accuracy loss
    5. Repeat
15. They provide a **guide about how to visualize a co-activation graph**. They suggest that output layer nodes at the border of communities could not actually be assigned to a community but may be 1-component super-classes after all.
    1. Differentiate nodes in the hidden layer with nodes in output layer (e.g. by assigning text values in corresondence to the output layer nodes).
    2. Indicate communities (e.g. by assigningn node colors).
    3. Represent notes w.r.t. their respective centrality measure (e.g. by assigning a relative size value).

16. Discussion:
    - **Limitations**:
        + Threshold $\tau$ biases the community and centrality analysis. They allude to a better understanding of the graph distribution to choose $\tau$
        + Spatial pooling (average pooling) lead to information loss. They argue that using multiple nodes to represent all possible slices covered by each convolutional filter could be a remediative factor.
    - **Intricacies**: 
        + Combination of methods: **visualisation** or **embedding vectors**.
        + Combination of knowledge found by DNNs with external knowledge (validation).
        + Check whether connecting the input layer to the co-activation graph which is important with contextualised images as in CoCo or ImageNet.
    


### Critique

Their centrality-pruning result (Table 5: removing high-centrality neurons hurts more than removing low-centrality ones) is the part of the paper closest to our H3, so we re-ran their procedure on MNIST (MLP 128-128, seed 0; `run_main.py` → `centrality_pruning()`, and `results_mnist_seeds/code/pruning_training_check.py`). Full write-up: [review-2026-12-11-pruning-curves.md](review-2026-12-11-pruning-curves.md).

1. **The curves depend on how the network was trained, not only on the graph.** Same architecture, same seed, same pruning procedure; only the training settings change. Test accuracy (%) after removing 30 % of the neurons:

    | Training | Strength: highest first | Strength: lowest first | PageRank: highest first | PageRank: lowest first | Random |
    |---|---|---|---|---|---|
    | Adam, lr 0.001, ~43 epochs (our default) | 81.7 | 77.2 | 82.6 | 75.3 | 90.7 |
    | Adam, lr 0.001, 10 epochs | 87.3 | 72.0 | 87.0 | 72.1 | 86.9 |
    | Adam, lr 0.002, 10 epochs, batch 200 | 87.8 | 78.1 | 89.0 | 78.3 | 89.2 |
    | Adam, lr 0.002, 10 epochs, batch 32 | 75.1 | 95.4 | 80.0 | 95.3 | 88.5 |
    | SGD + momentum, lr 0.01, 10 epochs | 42.2 | 80.1 | 43.3 | 80.8 | 80.3 |
    | *Horta et al., handwritten digits (read off their plot)* | ~47 | ~26 | ~43 | ~86 | – |

    Changing only the **batch size** (200 → 32) reverses which order hurts more. Changing the **optimizer** (Adam → SGD) decides whether the network collapses (42 %) or barely notices (75–95 %). Their training is only partly reported (Adam, learning rate 0.002, 10 epochs; batch size, layer widths, filter counts and dropout are not stated, Sec. 4.1.1, p. 112), so their curves describe one training run, not a property of co-activation centrality. Since they used Adam, the close match of our *SGD* run to their numbers is a coincidence; our Adam MLPs with their settings stay at 75–95 %, so the gap must come from somewhere else (architecture, point 8).

2. **No random baseline.** They compare "higher" with "lower" centrality only. Without a random-order curve one cannot tell whether either ranking finds important neurons. In our runs the random curve often lies between or on top of the two orders: with SGD, "lowest first" is *the same as* random (80.1 vs 80.3); with Adam for 10 epochs, "highest first" is the same as random (87.3 vs 86.9). "Low centrality = redundant" is then not supported, only "high centrality is worse than random", and only for some training settings.

3. **One run, no seeds, no spread.** Each panel is a single network. Our curves jump by 5–10 points in single steps (one critical neuron removed), which is the same size as many of the gaps they interpret.

4. **Degree and PageRank should almost agree, but in their plots they do not.** On an undirected weighted graph, PageRank is close to proportional to strength (exactly proportional without the random jumps). On our graphs the two rankings have Spearman ρ = 0.96–1.00, with 83–96 % of the top 20 % shared, across 16 graphs: MLP on MNIST (seeds 0–2) and digits, both CNNs with and without output neurons, Pearson and Spearman (`results_mnist_seeds/code/strength_pagerank_agreement.py`). The strength and PageRank curves look alike in every configuration. In Horta et al. they point in **opposite directions** for CIFAR-10 (low degree hurts more, high PageRank hurts more) and for handwritten digits (same pattern). Even *unweighted* degree agrees with PageRank on our graphs (ρ = 0.93–0.99), so an unweighted degree on their side would not explain it either. Either their graph differs from the undirected graph defined in the paper, the legends are mixed up (point 9), or the curves are dominated by run-to-run noise. The paper does not discuss this. (Also, the legend of the handwritten-digits *PageRank* panel reads "Higher Degree / Lower Degree", so that panel may be mislabelled.)

5. **Are output neurons pruned?** Their co-activation graph includes the output-layer neurons (Sec. 3: it "connects every pair of neurons of any type (fully connected or convolutional) and located in any layer"; Fig. 1 shows the 10 class nodes), and the pruning steps (Sec. 4.3) do not exclude them. Several curves fall in steps of ~10 points and end at exactly 10 % (chance for 10 classes), e.g. CIFAR-10 PageRank "higher" collapses to 0.10 after ~1 % of the neurons. That is what one would see if output neurons are removed, since each one deletes a class. If so, those curves measure class deletion rather than the importance of hidden neurons. The paper does not say whether output nodes are excluded from pruning.

6. **Unclear x-axis.** "Percentage of removed neurons" runs to ~5 % for CIFAR-10 but ~31 % for MNIST, and it is not stated whether it counts all neurons, only graph nodes (alive, above the threshold), or only hidden ones.

7. **Smaller method details.** Their PageRank starts every node at 1 (not 1/N) and stops at ε = 0.001; networkx starts at 1/N with a tolerance of 10⁻⁶·N. The value of the damping factor $d$ is not reported. This should not change the rankings much (point 4), but it should be stated when we compare with them. Their "degree" formula $D(n_i)=\sum_j A_{ij}$ is the weighted degree, i.e. our *strength*.

8. **Different architecture: the main reason their networks are so fragile.** Their MNIST models are small **CNNs** (handwritten: two convolutional + three fully connected layers; fashion: three convolutional + two fully connected; Sec. 4.1.1), ours is an MLP 128-128. In a CNN, each conv *filter* is one node (its feature map average-pooled to one value, Sec. 3), so removing one node deletes a whole feature map at every image position. How a neuron is "removed" (output zeroed? weights deleted?) is not stated. **Tested** (review, "Tested: the architecture"): small CNNs like theirs, trained with their settings, collapse as in Table 5 (highest-first at 30 %: 43–60 % handwritten, 16–28 % Fashion; random 70–88 %). But the most central nodes are mostly conv filters (63–93 % of the first 20 % removed), which raised the question whether the curves only show that conv filters matter more than dense units. A **layer-matched random baseline** (random nodes with the same sequence of layer types) answers it: it stays at 71–90 % where highest-first falls to 16–60 % (hidden neurons only, 30 %), so within each layer type the most central nodes are the damaging ones. Their "low centrality = redundant" reading is not supported: lowest-first is as harmful as, or worse than, its matched baseline. An **activity-matched baseline** (random nodes from the same layer with similar mean activation) explains part of the effect but not all: highest-first is still 23–32 points worse (e.g. Fashion 16 % vs 47 %), so centrality carries information beyond layer type and activity. Seed 0 only.

9. **The text contradicts the figure.** Sec. 4.3 says that "for CIFAR-10 nodes with high degree have a high impact when removed from the DNN. However, for MNIST-fashion, the opposite behaviour is observed." Table 5 shows the reverse: for CIFAR-10 the *lower*-degree curve collapses (to 10 % at ~2.5 %), for Fashion the *higher*-degree curve collapses (to 10 % at ~13 %). Either the degree legends are swapped or the text is wrong. In addition, Sec. 4.1.1 states that both MNIST models reach "an accuracy greater than 97%", but the Fashion curves in Table 5 start at ~89 %. And the paper's explanation for degree and PageRank disagreeing ("a node with a low degree might still have a high PageRank") does not hold on an undirected weighted graph (point 4); their own Fig. 3 inset shows the highest-PageRank node also has the highest degree (19.05), and in our CNNs the two measures agree in direction. Taken together, the direction of the degree results in Table 5 should not be relied on.

**What we take from this:** report pruning curves over several seeds and at least two training settings (Adam and SGD), always with a random-order baseline, and only claim a centrality effect if its *direction* holds across settings. Also state whether centrality is recomputed after each removal: in our runs, recomputing makes "highest first" less harmful than a fixed ranking (MNIST at 30 %, strength: 81.7 % vs 75.3 %).

99. Conclusion: We need to examine **Q and NMI over training checkpoint** to make an _innovation_ over the **Horta** paper. We need to use their argument about mispredictions to support **H2** as this would link _graph structure_ to behaviour, which is waht H2 currently lack with mean ablation. We need to refine our community analysis to look at semantic alignment. To innovate over Horta et al., we need to find whether neurons that extract features w.r.t. $X$ are more likely to be found in community $C_1$ and neurons that extract features w.r.t $Y$ are more likely to be found in $C_2$, where $X$ and $Y$ are animals and vehicles, for example. We should also perform robustness checks on the damping factor as well as the iterative process bound of the PageRank algorithm. We should try to combine **embedding vector approach** and the **co-actiovation graph approach** (c.f. point 2). We should discuss whether a combination of **visualization methods** and the **co-activation graph technique**. We should explore whether **co-activation graphs my be used to integrate the knowledge acquired by DNNs with external knowledge**.



