# Effect of Synaptic Heterogeneity on Working Memory in Plastic Neural Networks

## Background

Hebbian Plastic Networks (HPNs) update their synaptic weights online during inference according to a Hebbian rule of the form:

```
M(t+1) = λ · M(t) + η · post · preᵀ
```

where λ controls how quickly old memories decay and η controls the learning rate. In the simplest (uniform) case, λ and η are shared scalars across all synapses. A key theoretical result (Proposition 2.2) shows that this constraint limits the network to sustaining activity along at most a single direction in representational space — no matter how diverse the inputs, all stored patterns collapse toward a single dominant axis. Heterogeneous HPNs, where each synapse has its own λᵢⱼ and ηᵢⱼ (implemented as learned matrices), can by contrast place eigenvalues of the transition matrix arbitrarily (Proposition 2.4), enabling simultaneous maintenance of multiple independent representations.

We designed an experiment to test whether this theoretical distinction produces measurable behavioral differences, and to situate HPN performance relative to the Multiplicative Plasticity Network (MPN), a related architecture that augments the Hebbian state with a fixed trained base weight matrix W1.

---

## Task

We trained networks on **Context-Dependent Delayed Discrimination (contextdelaydm1)**, a working memory task adapted from the NeuroGym suite. On each trial:

1. Stimulus 1 is presented — a bump of activity across 32 input units encoding a random location on a circular ring, with a random coherence (signal strength).
2. A blank delay period follows (up to 1600ms), during which no input is present.
3. Stimulus 2 is presented at a different ring location with its own coherence.
4. The network must report the ring location of whichever stimulus had higher coherence.

Both stimuli are drawn from two sensory modalities, but contextdelaydm1 holds the attended modality fixed (modality 1) across all trials. The task requires the network to (a) hold a precise analog representation of stimulus 1's location and strength across the delay, and (b) compare it to stimulus 2 upon its arrival. A network that ignores the delay entirely and integrates both stimuli simultaneously achieves at most 75% accuracy; a network at random chance across 32 ring positions scores ~3%.

This task was chosen specifically because its core demand — maintaining distinct, graded representations across time — is precisely what the eigenvalue analysis predicts uniform HPN cannot do.

---

## Models and Conditions

Three conditions were compared, all using 100 hidden units, 66 inputs, and 33 outputs:

| Condition | Architecture | λ | η | Approx. params in plastic/base layer |
|---|---|---|---|---|
| HPN uniform | HPN (no fixed W1) | scalar | scalar | 2 |
| HPN het-η | HPN (no fixed W1) | scalar | 66×100 matrix | 6,601 |
| MPN uniform | MPN (fixed W1: 66×100) | scalar | scalar | 6,602 |

HPN het-η and MPN uniform are approximately parameter-matched (~6,600 parameters in the plastic/base layer), but those parameters serve structurally different roles: in HPN het-η they govern per-synapse learning rates; in MPN uniform they define a fixed base weight that plasticity then modulates.

All networks were trained with cross-entropy loss, L1 regularization (λ=1e-8), gradient clipping (max norm 10), and early stopping based on validation loss saturation. Learning rate was initialized at 1e-3 with decay. Each condition was run for 5 independent random seeds (1003–1007).

---

## Results

| Condition | Mean Acc | Std | Individual runs |
|---|---|---|---|
| HPN uniform | 0.044 | 0.020 | 0.031, 0.054, 0.024, 0.080, 0.032 |
| HPN het-η | 0.533 | 0.148 | 0.372, 0.486, 0.598, 0.422, 0.788 |
| MPN uniform | 0.638 | 0.098 | 0.495, 0.746, 0.560, 0.735, 0.652 |

Pairwise Welch t-tests (n=5):

| Comparison | t | p | |
|---|---|---|---|
| HPN uniform vs HPN het-η | −6.55 | 0.0025 | ** |
| HPN uniform vs MPN uniform | −11.89 | 0.0002 | *** |
| HPN het-η vs MPN uniform | −1.18 | 0.277 | ns |

**HPN uniform** performed at approximately random chance across all seeds (mean 0.044, theoretical chance ~0.031), with tight variance. This is consistent with the theoretical prediction: a single shared plasticity direction cannot encode the analog ring positions required by the task.

**HPN het-η** improved dramatically over uniform (p = 0.0025), demonstrating that per-synapse heterogeneity in η alone confers meaningful representational capacity. Performance was highly variable across seeds (std = 0.148, range 0.372–0.788).

**MPN uniform** achieved the highest mean accuracy (0.638) with lower variance (std = 0.098), suggesting the fixed base weight W1 provides a stable computational scaffold that reduces sensitivity to initialization.

---

## Key Takeaway

**The difference between HPN het-η and MPN uniform is not statistically significant (p = 0.277, n=5).** Despite their different architectures — one achieving flexibility through per-synapse learning rates, the other through a fixed learned weight matrix — the two approaches yield comparable task performance. This suggests that the structural form of the additional degrees of freedom matters less than their presence: both het-η and a fixed backbone are sufficient to break out of the representational bottleneck imposed by a scalar plasticity rule.

Observed differences worth noting:
- MPN uniform has a higher point estimate (0.638 vs 0.533), which may reflect a real advantage or simply the smaller variance in MPN's training dynamics.
- HPN het-η shows substantially higher run-to-run variance (std 0.148 vs 0.098), suggesting its optimization landscape is less stable — the plastic-only architecture without a fixed backbone appears more sensitive to initialization. However, an F-test for equality of variances (sample variances 0.0274 vs 0.0120, F = 2.29, df = 4,4) is not significant at α=0.05 (critical F ≈ 9.6, p ≈ 0.39). With n=5 per condition, this ~2x variance difference is within the range expected by chance and should be treated as a qualitative observation, not a confirmed effect.
- One HPN het-η seed reached 0.788, exceeding MPN's best run of 0.746, indicating its ceiling may be at least as high.

The non-significance result should be interpreted cautiously given n=5 — the comparison is underpowered, particularly given het-η's high variance.

---

## Limitations and Next Steps

- **Sample size**: n=5 is insufficient to reliably resolve the HPN het-η vs MPN uniform comparison. A target of n=10–15 seeds is recommended.
- **Convergence**: Most runs across both models did not exceed the 75% context-ignoring baseline, suggesting training may be stopping before full convergence. Extending the training budget or tuning early stopping criteria could improve performance and reduce variance.
- **Architectural confound**: MPN's advantage (to the extent it exists) could reflect either the fixed backbone architecture or a more favorable optimization landscape. Running **MPN het-η** would disentangle these factors — if het-η further improves MPN, the heterogeneity effect is additive across architecture types.
- **Single task**: Results are from contextdelaydm1 only. Replication on contextdelaydm2 and other working memory tasks would strengthen generalizability.
