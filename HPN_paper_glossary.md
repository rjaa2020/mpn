# Glossary — "An Integrated Framework for Understanding Feedforward Memory Networks"

A term-by-term reference for the draft paper. Organized by category rather than
alphabetically, since most terms only make sense next to their neighbors. Where
it helps, I've tied things back to RL/RNN concepts you already know.

---

## 1. The Model Family (who's related to whom)

**Feedforward Memory Network (FMN)**
The umbrella category for all the models in the paper. Structurally it's just a
two-layer feedforward net (Eq. 1.1): input → hidden layer (with nonlinearity) →
linear output. The twist is that the *input-layer weights themselves change
over time* as a function of the incoming data stream — that's what lets a
"feedforward" net have memory at all. Think of it like an RNN, but instead of
a recurrent hidden state carrying information forward, the *weights* are the
carrier of memory.

**HebbFF**
A specific FMN (Tyulmankov et al., 2022) where the input weights update via a
single scalar decay (λ) and scalar plasticity (η) applied uniformly to the
whole weight matrix. The paper proves HebbFF is a special case of HPN with
uniform λ and η (Section 2.1).

**MPN**
A specific FMN (Aitken & Mihalas, 2023) that also uses scalar λ, η, but
multiplies the Hebbian update by the *baseline* weight matrix `W_base`
elementwise (Eq. 2.5). The paper's contribution here is showing this is
mathematically equivalent to giving each synapse its own effective plasticity
rate `η · W_base[i,j]` — i.e., MPN was "secretly" doing heterogeneous
plasticity without describing it that way (Section 2.2). Note: the acronym
itself isn't spelled out in this draft.

**HPN (Hetero-Plasticity Network)**
The paper's proposed generalization. Instead of one λ and one η for the whole
network, HPN gives **every individual synapse its own decay rate λ_ij and
plasticity rate η_ij** (Eq. 2.1). HebbFF and MPN both fall out as special
(constrained) cases. The central empirical claim of the paper is that this
per-synapse heterogeneity — not the specific update rule — is what drives
good task performance.

**"Scalar" vs. "matrix" (as used in Figures 2–4)**
Shorthand for whether λ / η is a single shared number ("scalar" = uniform,
same as "homogeneous") or a full matrix with one value per synapse ("matrix" =
heterogeneous). These are used interchangeably with "uniform" / "heterogeneous"
in the text — the authors flag this inconsistency themselves in an inline
comment.

---

## 2. Core Variables & Notation (Eq. 1.1 and 2.1)

| Symbol | Meaning | RL/Gym analogy |
|---|---|---|
| `x_t` | Input at time t (the paper calls this the "query") | The observation returned by `env.step()` |
| `h_t` | Hidden layer activations at time t | Hidden state in an RNN policy — but here it's *recomputed fresh* each step from `x_t`, not carried recurrently |
| `o_t` | Network output at time t | The action / output head of a policy network |
| `W_inp` | Input-layer (first-layer) weights — **this is where all the memory lives** | — |
| `W_out` | Output-layer weights — fixed, doesn't change with the data stream | — |
| `F(·)` | Nonlinearity applied at the hidden layer, e.g. `tanh` | Same role as an activation function anywhere else |
| `λ` (lambda) | Decay rate — how much of the *previous* weight state is retained each step | Like a forgetting/discount factor, but applied to weights instead of value estimates |
| `η` (eta) | Plasticity rate — how strongly a new Hebbian update gets written into the weights | Like a learning rate, but for the *online*, within-episode weight update, not the outer training loop |
| `W_base` | The "resting" weight value that `W_inp` decays toward when there's no input | A fixed prior/anchor point for the weights |
| `w_i` | A single row of `W_inp` — i.e., the "stored pattern" for hidden unit i | — |

**Hebbian update / Hebbian term**
The `η · h_t · x_t^T` piece of Eq. 2.1. "Hebbian" = the classic
neuroscience rule "neurons that fire together wire together" — the weight
change is proportional to the product of pre- and post-synaptic activity
(here, input `x_t` and hidden activity `h_t`).

---

## 3. Memory & Neuroscience Concepts

**Working memory (WM)**
The brain's capacity to hold and manipulate recently-seen information over
short timescales (seconds), as opposed to long-term memory. This is the
cognitive phenomenon the whole paper is trying to build a mechanistic model
of.

**Persistent neural activity**
One classical hypothesis for how WM works: neurons keep firing continuously
to "hold" a memory active (like a sustained signal). Contrasted with the next
term.

**Activity-silent synaptic weights / synaptic trace**
The alternative (and the one this paper adopts): memory is stored in
*temporarily modified synaptic weights* rather than ongoing spiking. No
neuron needs to keep firing — the information sits latent in the connection
strengths until it's read out. This is exactly what `W_inp` does in the
model: it's the "trace."

**Content-addressable memory**
A memory system where you retrieve a stored item by supplying a partial or
noisy version of it (a "cue"), rather than an explicit address/index — like
querying by similarity instead of by key lookup in an array. Classical
Hopfield networks are the textbook example.

**Attractor / attractor dynamics**
In a Hopfield-style network, the system's state evolves over time and
settles ("relaxes") into one of several stable fixed points — the
"attractors." Each attractor corresponds to a stored memory pattern.
Retrieval = start near a pattern, let the dynamics converge to it.

**Hebbian synaptic plasticity**
The general biological principle (see Hebbian update above) that synaptic
strength changes based on correlated pre/post neural activity. Governs how
`W_inp` updates in every model in this paper.

**STDP (Spike-Timing-Dependent Plasticity)**
A biologically-observed refinement of Hebbian plasticity where the *precise
timing* of pre- vs. post-synaptic spikes (not just co-activity) determines
whether a synapse strengthens or weakens. Appendix A frames Eq. 2.1 as a
rate-based, coarse-grained limit of STDP.

**Short-term facilitation / depression (Tsodyks–Markram model)**
Biological phenomena where a synapse's effective strength temporarily
increases (facilitation) or decreases (depression) with repeated use, then
relaxes back. Appendix A shows this maps onto the λ, η parameters: small λ
(fast decay) ≈ depression, λ near 1 (slow decay) ≈ facilitation.

**LTP / LTD (Long-Term Potentiation / Depression)**
Longer-lasting strengthening (LTP) or weakening (LTD) of a synapse. The sign
of η_ij in HPN determines which one is in effect for that synapse.

**Neuromodulatory gating (dopaminergic/cholinergic)**
Global chemical signals (dopamine, acetylcholine, etc.) that can scale
plasticity up or down without changing the underlying decay dynamics. Noted
in Appendix A as a possible biological mechanism for time-varying η.

---

## 4. Hopfield Network & Attention Concepts

**Classical Hopfield network**
The original 1982 model (Hopfield): a fully recurrent network with
*symmetric* weights that stores patterns as attractors and retrieves them via
energy minimization. Limited storage capacity and requires symmetric
connections — both of which modern variants try to fix.

**Modern Hopfield network**
A newer formulation (Ramsauer et al. 2020; Krotov & Hopfield 2016) with much
higher storage capacity, shown to be mathematically equivalent to the
attention mechanism used in transformers. This is the theoretical bridge the
whole paper leans on: *if FMNs can be shown equivalent to modern Hopfield
retrieval, then FMN behavior can be explained using this well-developed
theory.*

**Feature neurons vs. memory neurons**
In the biological formulation of the modern Hopfield network (Appendix B):
feature neurons (`v_i`) respond to sensory input; memory neurons (`h_μ`,
also called "conjunctive neurons") are hidden units whose connections to
feature neurons store the memory patterns. Roughly: feature neurons ≈ your
`x_t`, memory neurons ≈ your `h_t`.

**Energy function**
A scalar function of the network's state that provably *decreases* over the
network's dynamics until it hits a minimum (an attractor). This is the
mathematical device that guarantees the network settles down into a stored
pattern rather than oscillating forever. Same idea as a Lyapunov function if
you've seen those in control/RL stability proofs.

**Lagrangian function (L_v, L_h)**
A helper function whose *derivative* defines the neuron's output nonlinearity
(Eq. B.3). This is a trick borrowed from physics: instead of picking an
activation function directly, you pick a convex Lagrangian and differentiate
it, which automatically guarantees the energy function behaves correctly.

**Softmax attention**
Appendix B.3 shows that if you choose a *particular* Lagrangian (log-sum-exp),
the resulting neuron output becomes exactly a softmax — which is the
retrieval rule used in transformer attention. This is the key derivation
connecting Hopfield networks to attention.

**Cross-attention mechanism**
The transformer operation `softmax(QK^T/√d) V`, where queries come from one
sequence and keys/values from another (as opposed to self-attention, where
Q, K, V all come from the same sequence). Appendix B.5 shows FMNs implement
this with `x_t` as the query and the (evolving) `W_inp` playing the role of
keys/values.

**Key-Value cache (KV cache)**
In transformers, the stored keys and values from past tokens that get reused
at each generation step. The paper's Figure 1 draws the three-way analogy:
*synaptic weights* (FMN) ≈ *attractors* (Hopfield) ≈ *KV cache* (transformer)
— three different vocabularies for "the stored memory patterns."

**Retrieval / retrieved pattern**
The output of querying a Hopfield network with `x_t` — i.e., which stored
pattern(s) get activated. Proposition B.2 shows the FMN's output `o_t` is
just a linear projection of this retrieval.

---

## 5. Math Tools (Section 2.3 and Appendix C)

This is the section that's probably the most unfamiliar — it's control-theory
and linear-algebra machinery being used to characterize *how many distinct
memory patterns the network can actually learn.*

**DPR1 matrix (Diagonal Plus Rank-1)**
A matrix of the form `diag(λ) + η·x·x^T` — a diagonal matrix plus a
rank-one outer-product term. This is exactly the shape of the weight update's
transition matrix (Eq. 2.10–2.13). DPR1 matrices have well-understood
eigenstructure, which is why the authors can prove clean results about them
instead of treating the update as an opaque black box.

**Eigenvalue / eigenvector**
Standard linear algebra: for a matrix `A`, an eigenvector `v` satisfies
`Av = μv` for some scalar `μ` (the eigenvalue) — i.e., `A` just *scales* `v`
without changing its direction. Here, the eigenvector with the
largest-magnitude eigenvalue tells you the direction the stored pattern
`w_t` converges to as `t → ∞` (like finding the dominant mode of a repeated
linear transformation — similar in spirit to how the dominant eigenvalue of
a transition matrix governs long-run behavior in a Markov chain).

**Geometric multiplicity**
How many independent eigenvectors share the same eigenvalue. Lemma 2.1 notes
that eigenvalue `λ` has multiplicity `d_inp − 1` — meaning almost the entire
space collapses toward that one eigenvalue's directions, leaving only *one*
special direction (`x`) that behaves differently. This is the mathematical
root of the "only two possible stored directions" result for uniform λ, η.

**Symmetric vs. non-symmetric transition matrix**
When both λ and η are uniform or only λ is heterogeneous, the transition
matrix is symmetric (Eq. 2.10, 2.11) — nicer to analyze, but more
restrictive. When η is heterogeneous, the matrix becomes non-symmetric
(Eq. 2.12, 2.13), which is precisely what unlocks richer behavior (left and
right eigenvectors differ, more flexible eigenvalue placement).

**Bunch–Nielsen–Sorensen formula**
A known closed-form formula for the eigenvectors of a rank-one-updated
diagonal matrix (used right after Proposition 2.3 to write down the
eigenvector explicitly).

**Weyl's inequalities**
A classical theorem bounding how much the eigenvalues of a matrix can shift
when you add a perturbation (here, the rank-1 term) to it. Used to prove
Proposition 2.3 — i.e., to show that adding the plasticity term can only
create *one* large eigenvalue, no matter how you tune λ.

**Vandermonde matrix**
A matrix built from powers of a set of numbers; it's invertible (nonzero
determinant) exactly when those numbers are all distinct. Used in the proof
of Proposition 2.4 to show a controllability matrix has full rank whenever
the λ_i's are all different from each other.

**Controllability (control theory)**
A system `(A, b)` is "controllable" if, loosely, you can steer its state to
*any* point in the space by choosing inputs appropriately — formally, the
matrix `[b, Ab, A²b, ...]` has full rank. This is a standard concept from
linear control theory (think: can you place a system's poles/eigenvalues
wherever you want by choosing feedback gains?).

**Pole placement**
A control-theory technique: given a controllable system, you can choose a
feedback gain `k` so that the closed-loop system `A + bk` has *any* desired
set of eigenvalues ("poles"). Proposition 2.4 borrows this exact theorem to
prove that heterogeneous η can make the weight-update matrix have an
essentially arbitrary eigenvalue spectrum — which is the formal reason
heterogeneous plasticity allows much richer memory patterns than uniform
plasticity.

---

## 6. Empirical / Experimental Terms

**NeuroGym**
An open-source package (Molano-Mazón et al., 2022) of standardized
neuroscience decision-making tasks, built explicitly in the style of OpenAI
Gym — same idea, but the tasks are neuroscience paradigms (e.g., delayed
match-to-sample, perceptual decision-making) rather than control/game
environments. This is the paper's benchmark suite (Section 3, Appendix D)
and is a very direct analog to the Gym environments you're used to.

**The 16 NeuroGym tasks (Table 1)**
Each row is a different cognitive task (e.g., *Context Decision-Making*,
*Delay Match Sample*, *Go/No-go*, *Probabilistic Reasoning*). All inputs are
passed through the same fixed random linear projection to a common
dimensionality (10) before being fed to the network, so all FMN variants see
inputs of the same shape regardless of the task's native observation size.

**η scalar/matrix × λ scalar/matrix (legend in Figs. 2–4)**
Shorthand labeling for which heterogeneity setting is being tested — e.g.
"η matrix λ scalar" = heterogeneous plasticity rates with uniform decay
rates. These are the four conditions from Section 2.3 (uniform/uniform,
hetero-λ/uniform-η, uniform-λ/hetero-η, hetero/hetero), run empirically.

---

## Quick "why does this term matter" map

If you want the one-paragraph version of how these categories connect:

The paper takes a family of biologically-motivated memory models (**FMN**,
**HebbFF**, **MPN**) and shows they're all secretly doing the same thing —
retrieving from a **modern Hopfield network** — which itself is secretly the
same computation as **cross-attention** in transformers. That's Section 1 /
Appendix B, and the payoff is Figure 1's three-column equivalence. Then,
because *how well* that retrieval works depends entirely on the diversity of
the **stored patterns** (`w_i`) learned in `W_inp`, Section 2 asks: what
governs that diversity? The answer, worked out via **eigenvalue analysis**
of the update's **DPR1** transition matrix and a **pole-placement** argument
from control theory, is that heterogeneous **plasticity rates (η)** — much
more than heterogeneous **decay rates (λ)** — are what let the network store
more than just two possible directions. Section 3 then confirms this
prediction on **NeuroGym** tasks.
