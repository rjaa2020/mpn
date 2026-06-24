# Architectures and Parameter Counts: HebbFF, MPN, HPN

## 1. Conceptual overview

All three architectures share a hidden ("plastic") layer that maintains a
Hebbian state `A` (or `M` for HPN), updated every timestep as:

```
A(t+1) = λ ⊙ A(t) + η ⊙ (post · preᵀ)
```

`λ` controls how fast the stored trace decays; `η` controls how fast new
co-activity is written in. They differ in how this plastic state combines
with a learned weight matrix to produce the effective synaptic weight used
in the forward pass:

| Architecture | Effective weight | Code |
|---|---|---|
| **HebbFF** | `W_eff = W1 + A(t)` (additive) | [plastic_base.py](plastic_base.py), [HebbFF.py](HebbFF.py) |
| **MPN** | `W_eff = W1 ⊙ (1 + A(t))` (multiplicative) | [plastic_base.py](plastic_base.py), [MPN.py](MPN.py) |
| **HPN** | `W_eff = M(t)` (no fixed backbone) | [FreeNet.py](FreeNet.py) |

HebbFF and MPN both keep a trained, fixed base weight `W1` — plasticity sits
on top of it, either by addition or multiplicative gating. HPN drops `W1`
entirely: the "weight" *is* the plastic state, so there is no static
backbone to fall back on if plasticity is weak.

Each architecture can be configured along two independent axes:

- **η (eta)** — "uniform" (one scalar shared by every synapse) or
  "heterogeneous" (a full `Nh × Nx` matrix, one value per synapse)
- **λ (lambda)** — same choice, uniform scalar or heterogeneous matrix

This gives **4 configurations per architecture**, named here the way
[results_contextdelaydm.md](results_contextdelaydm.md) names them:

1. **uniform** — scalar η, scalar λ
2. **het-η** — matrix η, scalar λ
3. **het-λ** — scalar η, matrix λ
4. **het-η/het-λ** — matrix η, matrix λ

(Code also supports `pre_vector`/`post_vector` η or λ — a vector over inputs
or over hidden units, respectively — but those aren't used in the
experiments referenced here, so they're omitted below for clarity.)

---

## 2. Where the parameters come from

For a layer mapping `Nx` inputs → `Nh` hidden units, the relevant code is
`init_hebb()` in [plastic_base.py:205-262](plastic_base.py#L205-L262) (for
HebbFF/MPN) and `init_sm_matrix()` in
[FreeNet.py:220-260](FreeNet.py#L220-L260) (for HPN). Both register `_eta`
and `_lam` as `nn.Parameter`s whose shape depends on `etaType`/`lamType`:

| Type | Shape | Count |
|---|---|---|
| `scalar` | `(1, 1, 1)` | 1 |
| `matrix` | `(1, Nh, Nx)` | Nh × Nx |

**Trainable components per architecture** (hidden layer only):

| Component | HebbFF | MPN | HPN |
|---|---|---|---|
| `w1` (base weight) | Nh×Nx | Nh×Nx | — *(none — no backbone)* |
| `b1` (bias, default on) | Nh | Nh | Nh |
| `A0` / `M0` (initial plastic state) | Nh×Nx, but `requires_grad=False` by default → **0 trainable** | same → **0** | same → **0** |
| `_eta` | per config (see below) | per config | per config |
| `_lam` | per config | per config | per config |

The crucial line is `plastic_base.py:165-167` / `FreeNet.py:161-163`:

```python
self.A0 = nn.Parameter(torch.tensor(W2[0], ...), requires_grad=False)
```

`A0`/`M0` is *initialized* with a random weight draw but is **not trained**
unless `trainableState0=True` is explicitly passed. So by default it
contributes 0 to the trainable parameter count, even though it occupies an
`Nh × Nx`-shaped buffer.

This is why HPN has **no `w1`** — its `_eta` matrix is the only thing that
fills the role `w1` plays in HebbFF/MPN, and `M0` itself stays untrained.

---

## 3. Parameter counts by configuration

Let `Nh×Nx` = the hidden-layer matrix size (e.g. 100×66 = 6,600 in the
contextdelaydm experiments). Counts below are for the **hidden/plastic
layer only** (no bias, no readout) — matching the "plastic/base layer"
column convention used in [results_contextdelaydm.md](results_contextdelaydm.md).

### HebbFF and MPN (identical parameter counts — they only differ in the `+`/`⊙` forward-pass formula)

| Configuration | η | λ | Formula | Count (Nh=100, Nx=66) |
|---|---|---|---|---|
| uniform | scalar | scalar | Nh×Nx + 2 | 6,602 |
| het-η | matrix | scalar | Nh×Nx + Nh×Nx + 1 | 13,201 |
| het-λ | scalar | matrix | Nh×Nx + 1 + Nh×Nx | 13,201 |
| het-η/het-λ | matrix | matrix | Nh×Nx + 2×Nh×Nx | 19,800 |

(The Nh×Nx in every row is `w1`; the rest is η/λ.)

### HPN (no `w1` — the plastic matrix has no fixed backbone)

| Configuration | η | λ | Formula | Count (Nh=100, Nx=66) |
|---|---|---|---|---|
| uniform | scalar | scalar | 1 + 1 | **2** |
| het-η | matrix | scalar | Nh×Nx + 1 | **6,601** |
| het-λ | scalar | matrix | 1 + Nh×Nx | **6,601** |
| het-η/het-λ | matrix | matrix | 2×Nh×Nx | **13,200** |

These four rows are exactly what's described in the user's question:
uniform/uniform HPN (2 params), heterogeneous-η/uniform-λ HPN (6,601),
uniform-η/heterogeneous-λ HPN (6,601, symmetric to the above), and
heterogeneous-η/heterogeneous-λ HPN (13,200).

---

## 4. Side-by-side comparison (hidden layer only)

| Config | HebbFF / MPN | HPN | Gap |
|---|---|---|---|
| uniform | 6,602 | 2 | 6,600 (= Nh×Nx, the missing `w1`) |
| het-η | 13,201 | 6,601 | 6,600 |
| het-λ | 13,201 | 6,601 | 6,600 |
| het-η/het-λ | 19,800 | 13,200 | 6,600 |

The gap is constant across configurations: **HPN is always exactly one
Nh×Nx block lighter than HebbFF/MPN**, because it never instantiates a
trainable `w1`. This is also why, to roughly parameter-match HPN against
MPN/HebbFF, you pair **HPN het-η (6,601)** against **MPN/HebbFF uniform
(6,602)** — the one extra parameter on the MPN/HebbFF side is the lone
scalar λ that HPN also has, plus the scalar η that MPN/HebbFF carries on
top of its full `w1` (see the earlier discussion: MPN uniform = Nh×Nx + 2,
HPN het-η = Nh×Nx + 1 — a difference of exactly 1).

---

## 5. Including bias and readout (full-network totals)

Adding the default bias (`Nh`, on by default for all three) and a single
linear readout `Nh → Ny` with bias (`Nh×Ny + Ny`), with Nx=66, Nh=100,
Ny=33 (as in the contextdelaydm experiments):

Readout: 100×33 + 33 = **3,333** (same for every configuration/architecture).

| Architecture | Config | Hidden layer | + bias (Nh=100) | + readout (3,333) | **Total** |
|---|---|---|---|---|---|
| HebbFF / MPN | uniform | 6,602 | 6,702 | — | **10,035** |
| HebbFF / MPN | het-η | 13,201 | 13,301 | — | **16,634** |
| HebbFF / MPN | het-λ | 13,201 | 13,301 | — | **16,634** |
| HebbFF / MPN | het-η/het-λ | 19,800 | 19,900 | — | **23,233** |
| HPN | uniform | 2 | 102 | — | **3,435** |
| HPN | het-η | 6,601 | 6,701 | — | **10,034** |
| HPN | het-λ | 6,601 | 6,701 | — | **10,034** |
| HPN | het-η/het-λ | 13,200 | 13,300 | — | **16,633** |

---

## 6. Summary

- **HebbFF vs MPN**: identical parameter counts in every configuration —
  the only difference is whether plasticity adds to or multiplies the base
  weight. Comparing them is a clean test of the additive-vs-multiplicative
  hypothesis with no confound from parameter count.
- **HPN vs HebbFF/MPN**: HPN is always short by exactly one `Nh×Nx` block
  (no `w1`), because its `_eta`/`_lam` matrices are the *only* learned
  structure — there's no fixed backbone underneath them.
- **Initial states (`A0`/`M0`) don't add trainable parameters** by default
  — they're randomly initialized but frozen (`requires_grad=False`) unless
  `trainableState0=True` is set, which none of the experiments referenced
  here use.
- Within an architecture, going from uniform → het-η (or het-λ) adds one
  `Nh×Nx` block; going to het-η/het-λ adds two such blocks relative to
  uniform.
