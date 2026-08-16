# Phase 1: Recurrent Latent Thinking for a Small GPT-2

## Goal

Modify the existing GPT-2-style language model so that it can spend a variable amount of **latent recurrent computation** before producing token predictions.

The purpose of Phase 1 is not to build the most sophisticated reasoning architecture. It is to answer one narrow experimental question:

> Can a small autoregressive Transformer learn to use repeated latent computation, with shared weights, such that increasing the number of recurrent steps at inference improves performance?

The design should therefore remain as close as possible to the current trainer and use only the standard next-token language-modeling objective.

No chain-of-thought supervision, reinforcement learning, auxiliary reasoning loss, learned halting mechanism, or explicit anti-identity regularization will be used in Phase 1.

---

## 1. Core hypothesis

A standard GPT applies a fixed sequence of Transformer blocks:

$$
x \rightarrow B_1 \rightarrow B_2 \rightarrow \cdots \rightarrow B_L \rightarrow \text{LM head}.
$$

Phase 1 replaces part of that fixed-depth stack with a recurrent core:

$$
x
\rightarrow
P
\rightarrow
e
\rightarrow
R^T
\rightarrow
C
\rightarrow
\text{LM head}.
$$

Where:

- $P$ is the **prelude**.
- $e$ is the representation of the original input produced by the prelude.
- $R$ is the **recurrent reasoning core**.
- $T$ is the number of recurrent iterations.
- $C$ is the **coda**.
- The parameters of $R$ are shared across every recurrent iteration.

The recurrent update is:

$$
h_{t+1} = R_\theta(e, h_t).
$$

The model receives the same original representation $e$ at every iteration while maintaining a separate evolving latent state $h_t$.

No explicit representation of the iteration number $t$ is provided.

---

## 2. Design principles

### 2.1 Keep the experiment minimal

The first version should change as little as possible relative to the existing GPT-2 trainer.

Retain:

- tokenizer
- causal language modeling
- context window
- optimizer
- learning-rate schedule
- batching
- gradient accumulation
- mixed precision
- dataset pipeline
- standard cross-entropy next-token loss

Only the model architecture and recurrence sampling need to change.

### 2.2 Recurrent computation must share weights

All recurrent iterations use the same parameters:

$$
R_\theta, R_\theta, R_\theta, \ldots
$$

This distinguishes recurrent computation from merely adding additional independently parameterized Transformer layers.

### 2.3 Preserve the original input representation

Compute:

$$
e = P(x)
$$

once.

Do not overwrite it during recurrence.

Each recurrent step receives both:

$$
(e, h_t).
$$

Interpretation:

- $e$: the problem/context being solved
- $h_t$: the model's current computational state

### 2.4 Do not provide the recurrence index

Do not add:

- step embeddings
- iteration embeddings
- learned depth embeddings
- sinusoidal recurrence-position encodings

The recurrent core should implement:

$$
h_{t+1} = R_\theta(e,h_t)
$$

rather than:

$$
h_{t+1} = R_\theta(e,h_t,t).
$$

The current latent state should contain all information needed to determine the next update.

This encourages the model to learn an iterative state transition rather than a fixed-depth sequence of different behaviors.

### 2.5 Do not force states to change

Do not introduce losses such as:

$$
\|h_{t+1}-h_t\|
$$

or explicit penalties against identity mappings.

A useful iterative process may legitimately converge:

$$
h_{t+1} \approx h_t.
$$

The desired property is not that every state changes substantially. The desired property is that extra recurrence improves prediction when useful.

---

## 3. Proposed Phase 1 architecture

For the current 124M GPT-2-sized model, start with a small prelude, a recurrent core, and a small coda.

A reasonable initial decomposition is:

$$
P = 2 \text{ Transformer blocks}
$$

$$
R = 4 \text{ Transformer blocks}
$$

$$
C = 2 \text{ Transformer blocks}
$$

giving 8 physically parameterized blocks, with the 4-block recurrent core applied multiple times.

Conceptually:

```text
token embedding
    |
    v
Prelude: 2 blocks
    |
    +--------> e ----------------------------------+
    |                                              |
    v                                              |
initialize h_0                                     |
    |                                              |
    v                                              |
+--------------------------------------------------+
|              Recurrent Core R                    |
|                                                  |
|              inputs: h_t, e                      |
|              output: h_{t+1}                     |
+--------------------------------------------------+
    |
    | repeat T times with shared weights
    v
Coda: 2 blocks
    |
    v
final layer norm
    |
    v
LM head
    |
    v
next-token logits
```

This exact 2/4/2 split is not sacred. It is simply a clean baseline.

The important architectural property is:

$$
\text{non-recurrent encoder}
+
\text{shared recurrent core}
+
\text{non-recurrent decoder}.
$$

---

## 4. Representation shapes

Assume:

- batch size: $B$
- sequence length: $S$
- model width: $D$

Then:

$$
e \in \mathbb{R}^{B \times S \times D}
$$

and:

$$
h_t \in \mathbb{R}^{B \times S \times D}.
$$

The recurrent computation should remain token-aligned. There is no need for special latent tokens in Phase 1.

The model is still causally masked exactly as a normal GPT.

---

## 5. Initial recurrent state

The first implementation needs an initial state:

$$
h_0.
$$

Use the simplest stable option first:

$$
h_0 = e.
$$

This makes the first recurrent iteration an iterative refinement of the prelude representation.

So:

$$
h_1 = R(e,e).
$$

This avoids introducing another learned or random state mechanism before verifying that recurrence itself works.

Possible later ablations:

$$
h_0 = 0
$$

or:

$$
h_0 \sim \mathcal{N}(0,\sigma^2 I).
$$

But these should not be part of the first baseline.

---

## 6. How to inject `e` into the recurrent core

The recurrent block must receive both $h_t$ and $e$.

For Phase 1, use a simple learned projection of their concatenation:

$$
u_t = W_{\text{in}}[h_t ; e].
$$

Where:

$$
[h_t;e] \in \mathbb{R}^{B \times S \times 2D}
$$

and:

$$
W_{\text{in}} : \mathbb{R}^{2D}\rightarrow\mathbb{R}^{D}.
$$

Then:

$$
h_{t+1} = R_\theta(u_t).
$$

In code, conceptually:

```python
u = state_input_proj(torch.cat([h, e], dim=-1))
h = recurrent_core(u)
```

This is preferable for the first implementation to inventing a more specialized cross-attention or gating mechanism.

An alternative simple formulation is additive injection:

$$
u_t = h_t + W_e e.
$$

Concatenation plus projection is slightly more expressive and makes the distinction between state and original representation explicit.

The projection parameters are shared across recurrent iterations.

---

## 7. Residual state update

The recurrent core should operate as a residual refinement.

Use:

$$
\tilde h_{t+1}=R_\theta(u_t)
$$

followed by:

$$
h_{t+1}=h_t+\alpha\tilde h_{t+1}.
$$

Initially set:

$$
\alpha = 1.
$$

If repeated recurrence proves unstable, make $\alpha$ a small fixed value or learned scalar.

Do not add this complexity unless needed.

The existing Transformer blocks already contain internal residual connections, so an outer recurrent residual may or may not be necessary. Implement it in a way that can be enabled or disabled through configuration.

Recommended initial configuration:

```text
outer_recurrent_residual = true
alpha = 1.0
```

---

## 8. Recurrent depth during training

Do not train at one fixed recurrence depth.

For every training batch, sample:

$$
T \sim p(T).
$$

For the first experiment use:

$$
T \sim \operatorname{Uniform}\{1,2,3,4,5,6,7,8\}.
$$

Conceptually:

```python
T = random.randint(1, max_train_recurrence)

for _ in range(T):
  h = recurrent_step(h, e)
```

This means the recurrent core never knows how many iterations it will receive.

It cannot rely on behavior such as:

> iteration 8 is where I finally construct the prediction.

Instead, useful intermediate states are encouraged because training can terminate after any iteration.

No explicit intermediate loss is necessary initially.

---

## 9. Loss

Use exactly the same autoregressive cross-entropy objective as the baseline GPT:

$$
\mathcal{L}
=
-\sum_i
\log p_\theta(x_{i+1}\mid x_{\le i}).
$$

The loss is applied only after the final sampled recurrent iteration:

$$
h_T
\rightarrow
C
\rightarrow
\text{LM head}.
$$

Do not initially apply losses to:

$$
h_1,h_2,\ldots,h_{T-1}.
$$

This keeps the experiment clean.

---

## 10. Training pseudocode

The high-level forward pass should look approximately like this:

```python
def forward(tokens, targets=None, recurrence_steps=None):
  x = token_embedding(tokens)
  x = x + position_embedding(tokens)

  e = prelude(x)

  h = e

  if recurrence_steps is None:
    recurrence_steps = sample_recurrence_steps()

  for _ in range(recurrence_steps):
    u = state_input_proj(torch.cat([h, e], dim=-1))
    delta = recurrent_core(u)
    h = h + delta

  h = coda(h)
  h = final_norm(h)
  logits = lm_head(h)

  if targets is None:
    return logits

  loss = cross_entropy(logits, targets)
  return logits, loss
```

The actual implementation should preserve the current GPT code structure rather than rewriting the trainer unnecessarily.

---

## 11. Configuration parameters

Add explicit configuration fields:

```python
n_prelude_layers = 2
n_recurrent_layers = 4
n_coda_layers = 2

min_train_recurrence = 1
max_train_recurrence = 8

recurrent_input_mode = "concat_projection"

outer_recurrent_residual = True
recurrent_residual_scale = 1.0

use_recurrence_step_embedding = False
```

Also expose a fixed inference parameter:

```python
eval_recurrence_steps
```

so the same checkpoint can be evaluated at arbitrary recurrence depths.

---

## 12. Parameter-count accounting

Track physical parameters separately from effective computation depth.

If the architecture has:

- 2 prelude blocks
- 4 recurrent blocks
- 2 coda blocks

then the physical network contains 8 Transformer blocks.

At:

$$
T=1,
$$

the effective number of block applications is approximately:

$$
2 + 4 + 2 = 8.
$$

At:

$$
T=4,
$$

it becomes:

$$
2 + 4(4) + 2 = 20.
$$

At:

$$
T=8,
$$

it becomes:

$$
2 + 4(8) + 2 = 36.
$$

But the parameter count remains essentially that of the 8 physical blocks plus the recurrent input projection.

This is the central tradeoff being studied:

$$
\text{fixed parameters}
\quad\text{vs.}\quad
\text{variable inference compute}.
$$

---

## 13. Baseline comparison

Train or retain a conventional GPT checkpoint for comparison.

At minimum compare:

### Baseline A

Standard GPT-2-style model.

```text
fixed Transformer depth
no recurrence
```

### Model B

Phase 1 recurrent model.

```text
prelude
recurrent core
coda
variable T
```

Record:

- parameter count
- training tokens
- total training FLOPs
- validation loss
- perplexity
- inference FLOPs
- downstream task accuracy

The most important comparison is not simply recurrent vs. baseline at equal wall-clock time.

Report both:

1. equal parameter count
2. equal inference compute

This separates benefits from additional computation from benefits caused by parameterization differences.

---

## 14. Evaluation protocol

The central evaluation is to take one trained recurrent checkpoint and vary only $T$.

Evaluate:

$$
T \in \{1,2,4,8,16,32\}.
$$

Even though training only used:

$$
T\leq8,
$$

evaluate beyond the training range.

Measure:

$$
L(T)
$$

where $L$ is validation cross entropy.

The ideal signal is:

$$
L(1) > L(2) > L(4) > L(8).
$$

Even more interesting would be continued improvement at:

$$
T=16
$$

despite never training at that recurrence depth.

That would suggest that the learned transition behaves as an iterative algorithm rather than merely memorizing a finite sequence of layer-depth behaviors.

---

## 15. Dataset-specific evaluation

Do not rely only on aggregate validation loss.

Maintain validation subsets for different domains:

- Wikipedia / factual prose
- FineWeb-Edu / educational text
- code
- mathematics
- algorithmic or symbolic tasks

Plot:

$$
L_{\text{domain}}(T)
$$

for each domain.

Expected qualitative behavior:

- ordinary prose may saturate at small $T$
- code may benefit from more recurrence
- mathematics may benefit from more recurrence
- algorithmic tasks may show the clearest dependence on recurrence depth

This is important because aggregate language-model loss could hide useful reasoning behavior occurring on a relatively small fraction of tokens.

---

## 16. Synthetic reasoning probes

Add a small evaluation-only suite of tasks where deeper computation should plausibly matter.

Examples:

- multi-digit addition
- subtraction
- simple multiplication
- parity
- sorting short sequences
- graph reachability
- copying with transformations
- nested parentheses
- code execution traces
- variable assignment tracking
- multi-step arithmetic expressions

These do not need to dominate training.

They are diagnostic probes.

For every task, evaluate accuracy as a function of:

$$
T.
$$

The most informative graph may be:

$$
\text{accuracy}(T).
$$

---

## 17. Detecting dead recurrence

The primary failure mode is that the model learns not to use additional recurrent iterations.

A dead recurrence looks like:

$$
L(1)
\approx
L(2)
\approx
L(4)
\approx
L(8).
$$

or downstream:

$$
A(1)
\approx
A(2)
\approx
A(4)
\approx
A(8).
$$

where $A$ is accuracy.

This is more meaningful than simply checking whether:

$$
h_{t+1} \neq h_t.
$$

States can change without useful computation.

Conversely, states may eventually converge while prediction continues to improve early in the trajectory.

---

## 18. Useful diagnostics to log

For each recurrent step, optionally log:

### Hidden-state update magnitude

$$
\Delta_t
=
\frac{\|h_{t+1}-h_t\|_2}
{\|h_t\|_2+\epsilon}.
$$

### Logit change

$$
D_t
=
D_{\mathrm{KL}}
\left(
p_{t+1}
\Vert
p_t
\right).
$$

To compute this diagnostic, temporarily run the coda and LM head on intermediate states during evaluation.

Do not backpropagate intermediate losses.

### State norm

$$
\|h_t\|_2.
$$

This helps detect exploding or collapsing recurrent dynamics.

### Representation similarity

Optionally measure cosine similarity:

$$
\cos(h_t,h_{t+1}).
$$

Again, these are diagnostics only.

Do not optimize them directly.

---

## 19. Stability checks

Repeated application of shared Transformer blocks can introduce dynamics absent from a conventional finite-depth GPT.

Watch for:

- exploding hidden-state norms
- vanishing updates
- NaNs at high $T$
- representation collapse
- degradation when running beyond the training recurrence range
- training instability as sampled $T$ increases

If instability appears, try fixes in this order:

1. gradient clipping
2. reduce learning rate
3. reduce recurrent residual scale
4. stronger/pre-normalization around recurrent input
5. reduce maximum training recurrence temporarily
6. initialize recurrent input projection conservatively

Do not introduce complex gating before trying these simpler interventions.

---

## 20. Training-compute implications

The expected compute per training example depends on sampled $T$.

For uniform:

$$
T\sim\{1,\ldots,8\},
$$

the expected recurrence count is:

$$
\mathbb{E}[T]=4.5.
$$

With 4 recurrent Transformer blocks, the expected number of recurrent block applications is:

$$
4\times4.5=18.
$$

Adding 2 prelude and 2 coda blocks gives approximately:

$$
22
$$

Transformer block applications per forward pass.

Therefore this model can be substantially more expensive to train than a conventional 8-layer model despite having roughly the same parameter count.

Track both:

$$
\text{parameters}
$$

and:

$$
\text{FLOPs/token}.
$$

Do not describe the recurrent model as simply an 8-layer model in compute comparisons.

---

## 21. Gradient behavior

Backpropagation runs through every recurrent application.

Although the recurrent parameters are shared, each invocation contributes to the gradient:

$$
\frac{\partial \mathcal L}{\partial \theta_R}
=
\sum_{t=1}^{T}
\frac{\partial \mathcal L}
{\partial h_t}
\frac{\partial h_t}
{\partial \theta_R}.
$$

This is effectively backpropagation through recurrent depth.

As $T$ grows:

- activation memory grows
- backward compute grows
- gradient dynamics may become more difficult

For Phase 1, keep:

$$
T_{\max}=8.
$$

Do not introduce activation checkpointing purely for recurrence until memory actually becomes limiting.

---

## 22. Interaction with autoregressive generation

The recurrent loop happens **inside each next-token prediction**.

For a token generation step:

```text
context tokens
    ↓
prelude
    ↓
latent recurrence × T
    ↓
coda
    ↓
logits
    ↓
sample next token
```

Then generation proceeds normally to the next token.

Therefore inference cost scales approximately linearly with recurrent depth.

Phase 1 does not attempt to reuse recurrent states across generated tokens beyond the normal KV-cache behavior.

Do not complicate KV caching until correctness is established.

---

## 23. Phase 1 experiments

Run the following sequence.

### Experiment 1A — Architecture sanity check

Train a small run with:

```text
T = 1
```

only.

Purpose:

Verify that:

- the model trains normally
- loss falls
- generation works
- causal masking remains correct
- parameter count is correct
- recurrent input injection is implemented correctly

This is primarily a software check.

### Experiment 1B — Variable recurrence

Train with:

$$
T\sim\operatorname{Uniform}\{1,\ldots,8\}.
$$

Use the normal LM objective.

This is the actual Phase 1 experiment.

### Experiment 1C — Inference depth sweep

For the same checkpoint evaluate:

$$
T=1,2,4,8,16,32.
$$

Plot:

$$
L(T)
$$

and task accuracy where available.

### Experiment 1D — Fixed-depth control

Train another recurrent model using:

$$
T=4
$$

for every batch.

Compare it to the variable-depth model.

This tests whether variable-depth training is important for learning recurrence that generalizes across computation depths.

---

## 24. Minimal ablations

Only after the basic implementation works, run these.

### Ablation A — Remove reinjection of `e`

Compare:

$$
h_{t+1}=R(h_t,e)
$$

against:

$$
h_{t+1}=R(h_t).
$$

Hypothesis:

Repeated access to $e$ should make iterative computation more stable and reduce information loss.

### Ablation B — Add iteration embedding

Compare baseline:

$$
R(h_t,e)
$$

with:

$$
R(h_t,e,E_t).
$$

Hypothesis:

Explicit iteration information may improve training at known depths but reduce extrapolation to larger unseen $T$.

This is intentionally **not** part of the baseline.

### Ablation C — Fixed vs. random recurrence depth

Compare:

$$
T=4
$$

with:

$$
T\sim\operatorname{Uniform}\{1,\ldots,8\}.
$$

### Ablation D — Initial state

Compare:

$$
h_0=e
$$

with:

$$
h_0=0.
$$

Do this only if the baseline exhibits useful recurrence.

---

## 25. What not to add in Phase 1

Explicitly defer:

- chain-of-thought training
- latent CoT supervision
- RL
- process rewards
- learned halting
- adaptive computation time
- HRM-style multiple timescales
- separate planner and executor states
- special reasoning tokens
- Coconut-style continuous latent tokens
- state-distance regularization
- explicit anti-identity loss
- auxiliary losses at each recurrent iteration
- recurrence-step positional embeddings
- MoE routing
- recurrent KV-cache optimization

Every one of these may become interesting later.

None is required to answer the first question.

---

## 26. Success criteria

Phase 1 succeeds if the recurrent model shows a reproducible benefit from additional latent computation.

The strongest signal would be:

$$
L(T+\Delta T)<L(T)
$$

for some meaningful range of $T$, especially on reasoning-heavy subsets.

For downstream tasks:

$$
A(T+\Delta T)>A(T).
$$

Particularly compelling evidence would be improvement beyond the training depth:

$$
A(16)>A(8)
$$

despite:

$$
T_{\text{train}}\leq8.
$$

This would suggest that the recurrent operator has learned useful iterative dynamics.

---

## 27. Failure criteria

The experiment is not successful merely because the recurrent model trains.

Potential failure modes:

### Recurrence is ignored

$$
L(1)\approx L(8).
$$

### Additional recurrence hurts

$$
L(8)>L(1).
$$

### Training is unstable

Hidden norms or gradients explode with increasing $T$.

### Recurrence only works at trained depths

For example:

$$
L(8)<L(4)
$$

but:

$$
L(16)\gg L(8).
$$

This may indicate a depth-specific computation rather than a convergent iterative process.

### Gains are only due to extra FLOPs

The recurrent model should also be compared with a conventional deeper model at similar inference compute.

---

## 28. Recommended first run

For the initial 124M-scale experiment:

```text
Context length:
  1024

Prelude blocks:
  2

Recurrent-core blocks:
  4

Coda blocks:
  2

Initial recurrent state:
  h_0 = e

Input injection:
  concat(h_t, e) -> linear projection to d_model

Training recurrence:
  Uniform integer from 1 to 8

Iteration embedding:
  none

Loss:
  standard next-token cross entropy

Intermediate losses:
  none

Anti-identity regularization:
  none

Adaptive stopping:
  none

Evaluation recurrence:
  1, 2, 4, 8, 16, 32
```

Keep all other training settings as close as practical to the existing GPT-2 baseline.

---

## 29. Main plots

At the end of Phase 1, produce at least these plots.

### Validation loss vs. recurrence

$$
T
\quad\text{vs.}\quad
L(T)
$$

### Accuracy vs. recurrence on synthetic reasoning tasks

$$
T
\quad\text{vs.}\quad
A(T)
$$

### Per-domain validation loss vs. recurrence

Separate curves for:

- prose
- educational text
- code
- math

### Hidden update magnitude vs. recurrence step

$$
t
\quad\text{vs.}\quad
\frac{\|h_{t+1}-h_t\|}
{\|h_t\|+\epsilon}
$$

This can reveal whether latent dynamics appear to converge.

---

## 30. Interpretation

If additional recurrence helps, the important result is not that the model has acquired human-like internal reasoning.

The justified conclusion is narrower:

> The model has learned a shared latent transition operator whose repeated application improves predictions on at least some inputs.

That establishes the core capability needed for later work on test-time compute and latent reasoning.

Phase 2 can then investigate whether the recurrent process can be made:

- more adaptive
- more reasoning-specific
- more computationally efficient
- dynamically halted
- hierarchically structured
- better at extrapolating beyond trained recurrence depths

But Phase 1 should remain focused on demonstrating the basic phenomenon.
