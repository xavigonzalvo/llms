# Trainer Speed Optimizations

## Goal

Make `alpha/trainer.py` train the 124M short-context model materially faster on the
single RTX 4090, without changing what the optimizer sees.

Baseline measured on the run of 2026-08-16 (`gpt-124m-short-context`, batch 10,
accum 4, seq 512):

| Metric | Value |
| --- | --- |
| Step time | 372 ms |
| Throughput | ~55,000 tokens/s |
| Effective FLOPs | ~42 TFLOPS |
| GPU state | 100% util, 430W/450W — compute-bound, not data-starved |
| Projected wall clock | ~50 hr for 488,281 steps (10.0B tokens) |

Hardware ceilings for reference: the RTX 4090 runs **FP32 and TF32 at the same
82.6 TFLOPS**, and **bf16 tensor cores at 165.2 TFLOPS**.

Estimated combined effect of all five items: **~3x, so ~50 hr → ~17 hr.**

---

## Where the 372 ms goes

A roofline breakdown, which is what produces the ranking below:

- **Matmuls, ~270 ms.** ~124M compute-relevant params (85M in the 12 blocks,
  38.6M in the untied `output_proj`). At 6N that is 7.7e8 FLOPs/token ×
  20,480 tokens = 1.58e13 FLOPs/step. At ~70% of 82.6 TFLOPS → ~270 ms.
- **Attention score traffic, ~120 ms.** The `(10, 12, 512, 512)` fp32 score
  tensor is 126 MB. Between the `QK^T` write, the mask, the softmax, the
  dropout and the `AV` read it is touched ~7x forward and ~2x that backward:
  ~2.6 GB per layer per micro-batch × 12 layers × 4 micro-batches ≈ 31 GB per
  step, ~120 ms at the 4090's ~1 TB/s. Zero FLOPs.

The two buckets summing to ~390 ms against an observed 372 ms is reassuring but
partly luck — the kernels overlap somewhat, and the 70% matmul efficiency is an
assumption, not a measurement.

---

## 1. bf16 compute — 1.75x measured — DONE 2026-08-17

**Highest-value item.** It wins the ranking because it is the only change that
hits **both** buckets: 2x on the matmuls, and it halves every byte of attention
score traffic too.

**What was done.** `--dtype` (default `bfloat16`, `float32` to opt out) selects
the compute dtype. It is threaded through `model_configs.compute_dtype` into
every `nn.Dense`, `nn.Embed` and `nn.LayerNorm` via flax's `dtype` argument.
`param_dtype` is deliberately left at float32 everywhere, so the optimizer keeps
float32 master weights and flax casts each parameter down on use — casting the
parameters themselves would discard the small updates Adam accumulates between
steps.

Two reductions are forced back to float32, because bfloat16's 8-bit mantissa
cannot sum them accurately:

- **The cross-entropy** (`lib/model.py`), which reduces over 50257 logits per
  token. This does *not* push the matmuls back to float32: the cotangent
  arriving at `output_proj` is cast back down by the transpose of that cast.
- **The attention softmax** (`lib/attention.py`), which sums 512 exponentials
  per row. The two large tensors either side of it — scores and weights — stay
  in the compute dtype, so this costs fused intermediates, not HBM traffic.

**Verified (CPU; see the caveat below).**

| Check | Result |
| --- | --- |
| Parameter/gradient/optimizer dtypes | float32, unchanged |
| Parameter tree vs float32 run | identical names, shapes, dtypes, values |
| Checkpoint interchange, both directions | resumes cleanly, losses agree to 4 dp |
| Loss vs float32, 124M config | 9.4e-06 relative |
| Gradient cosine vs float32, 124M config | 0.99994 |
| Gradient norm ratio | 0.99999 |
| 8-step training run vs float32 | matches to 4 decimal places |
| Test suite | 196 passed (13 new in `test_mixed_precision.py`) |

**Measured on the 4090** with `bench_dtype.py`, 124M short-context model,
batch 10 × accum 4 (the shape the 2026-08-16 run used):

| | float32 | bfloat16 |
| --- | --- | --- |
| Step time | 358 ms | **204 ms** |
| Throughput | 57,170 tok/s | **100,270 tok/s** |
| Effective | 55.8 TFLOPS | **97.8 TFLOPS** |
| Peak memory | 11.28 GB | **8.16 GB** |
| Loss | 8.9604 | 8.9607 |

**1.75x, against a 1.9x estimate.** The gap is the fraction of the step that was
never matmul-bound: the fp32 cross-entropy, the fp32 softmax, the parameter
casts flax inserts on every use, and the optimizer update, which all still run
at float32 speed.

97.8 TFLOPS is 59% of the 4090's 165.2 bf16 peak, versus 68% of the 82.6 fp32
peak before — so the *efficiency* dropped slightly while throughput rose, which
is the expected shape once the non-matmul remainder stops shrinking. That
remainder is what items 2 and 4 attack.

Memory fell 28%, not 50%, because the float32 half is mostly fixed cost:
parameters, gradients, the scan's gradient accumulator and both Adam moments are
~3.3 GB of float32 that mixed precision deliberately does not touch.

**Numerics caveat:** resuming an existing float32 run under bfloat16 will show a
small discontinuity in the loss curve at the resume point.

**Environment note.** An `unattended-upgrade` replaced the NVIDIA driver
(580.95.05 → 580.173.02) at 07:51 on 2026-08-17 without reloading the kernel
module. `cuInit` then fails with `CUDA_ERROR_COMPAT_NOT_SUPPORTED_ON_DEVICE` and
**JAX silently falls back to CPU rather than erroring** — worth recognising,
since a training run would just get ~50x slower with no message. A reboot is the
real fix; the numbers above were taken by pointing `LD_LIBRARY_PATH` at the
matching 580.95.05 userspace libraries extracted from
`/var/cuda-repo-ubuntu2404-13-0-local/libnvidia-compute-580_580.95.05-0ubuntu1_amd64.deb`.
Consider holding the nvidia packages before starting a multi-day run.

## 2. Flash attention via cuDNN — ~1.35x — TODO

Replace the hand-rolled attention in `alpha/lib/attention.py` (`MultiHeadAttention.__call__`,
the `jnp.where` / softmax / dropout chain) with
`jax.nn.dot_product_attention(..., implementation='cudnn')`, which never
materializes the score matrix. Frees ~3 GB and removes the remaining ~60 ms of
score traffic left after item 1.

Two side effects, both fine:

- cuDNN's fused kernel **requires bf16/fp16 inputs**, so this cannot land before
  item 1 (now unblocked).
- It forces dropping attention dropout. That dropout is currently drawing
  **~1.6 billion threefry random numbers per step** (33M per layer per
  micro-batch), which is deliberately excluded from the 1.35x estimate and could
  be worth meaningfully more. Dropping attention dropout at this scale is
  standard.

It also deletes the `-jnp.inf` masking at `attention.py:105`, which is a latent
NaN hazard.

## 3. Batch shape and accumulation overhead — ~1.15x — PARTIALLY DONE

**Done (2026-08-16):** the Python-level gradient accumulation was replaced with a
single jitted step using `lax.scan` in `create_train_step`. The old code called
three jitted functions per micro-batch; `accumulate_grads_fn` alone read 1.3 GB
and wrote 650 MB per micro-batch (~10 ms/step) purely to add two trees, and kept
a second live copy of the gradient tree. Verified numerically identical to the
old path (loss bit-for-bit; float64 cross-check at 1.45e-14).

**Still TODO — needs a fresh run:** `--batch-size 10` is a poor tensor-core
shape. Use powers of two. See "Fresh run configuration" below — measurement
says 16, which is smaller than this document originally guessed.

## 4. Fuse Q/K/V into one Dense — ~1.04x — TODO

`alpha/lib/attention.py:80-88` runs three separate 768→768 matmuls over the same
input. One 768→2304 matmul reads the input once and gives the tensor cores a
better shape.

**This renames parameters, so it breaks resuming from existing checkpoints.**
Only do it at a clean run boundary. That constraint, not its size, is why it
ranks below item 3.

## 5. `donate_argnums` on the optimizer update — ~1.03x — DONE

Done 2026-08-16, folded into the item 3 rewrite. `state` is now donated so the
update reuses its buffers instead of copying params plus both Adam moments
(~2 GB) every step.

---

## Memory-only, no speed benefit

- **Logits tensor.** `(10, 512, 50257)` fp32 is **1.03 GB** (`lib/model.py:66`).
  Item 1 halves it for free. After bf16 this becomes the largest per-sequence
  item at ~100 MB/seq (value + grad) and will set the micro-batch ceiling —
  not attention.
- **Tie `token_embed` / `output_proj`.** Saves ~600 MB across param + grad +
  Adam moments. Does not change FLOPs. This is a modeling decision (weight tying
  usually helps at this scale), not a performance one.

## Not worth doing

XLA flags such as `--xla_gpu_enable_latency_hiding_scheduler` mostly pay off
multi-GPU.

---

## Fresh run configuration

Current effective batch is 40 sequences × 512 = **20,480 tokens/step**, roughly
**25x below standard practice** for this model size. GPT-3 125M (paper Table
2.1) and nanoGPT 124M both use **0.5M tokens/step at LR 6e-4**.

Target 524,288 tokens/step (1024 sequences × 512).

**Measured micro-batch sweep** (bfloat16, accum 2, `bench_dtype.py`):

| micro-batch | tok/s | peak |
| --- | --- | --- |
| 8 | 90,923 | 7.12 GB |
| 12 | 96,003 | 9.21 GB |
| **16** | **100,061** | **11.31 GB** |
| 20 | 98,720 | 13.40 GB |
| 24 | 99,379 | 15.50 GB |
| 32 | 96,829 | 16.47 GB |
| 40 | 87,144 | 17.90 GB |
| 48 | OOM | — |

So use **`--batch-size 16 --gradient-accumulation-steps 64`**, not the 32×32 this
document originally guessed. Two corrections came out of measuring:

- The ceiling is 40-47, not the estimated 64-80.
- Throughput does not keep climbing with micro-batch. It plateaus at 16 and
  *falls* past 24 — by batch 40 it is down 13%, presumably as XLA runs short of
  scratch space. Bigger is not free, and the largest shape that fits is the
  wrong choice.

For reference, float32 peaks at the same micro-batch of 16 (57,117 tok/s,
17.66 GB), so 1.75x holds when each dtype is given its own best shape rather
than a shape chosen for the other.

**Re-measure after item 2.** Flash attention removes the score tensor entirely,
which is most of what sets this ceiling; the optimum will move.

At 100,270 tok/s a 10.0B-token run is **~28 hours**, down from ~50.

Coupled changes at a fixed 10B-token budget:

- `--train-steps 19073`
- `--learning-rate 6e-4` (note: 5e-4 at a 20k-token batch is *more* aggressive
  than 6e-4 at 500k, so this is a stabilizing change)
- `--warmup-steps 715` (GPT-3 warms up over 375M tokens; the current 4000 steps
  is only 82M tokens, so this is a longer warmup)
- Rescale `--eval-every` / `--checkpoint-every` / `--stats-every` by ~25x
- `--weight-decay 0.1` — the current 0.03 is low for this model class

Micro-batch size and effective batch size are independent: `--batch-size` is
sequences per forward pass, `--gradient-accumulation-steps` is how many such
passes per optimizer update. They multiply. Accumulation is mathematically exact
here (the loss is a token mean and the model has only LayerNorm, which is
per-sequence), not an approximation.

---

## Blocker: checkpoints are silently never written — FIXED 2026-08-17

**Found 2026-08-17, after the 2026-08-16 run died at step 107,404 having saved
nothing in 11 hours.**

In `trainer.py` the checkpoint block is nested *inside* the eval block, so a
checkpoint is only written when a step satisfies **both** intervals:

```python
if actual_step % config['eval_every'] == 0 or actual_step == start_step + 1:
    ...
    if actual_step % config['checkpoint_every'] == 0:
```

The run used `--eval-every 4882 --checkpoint-every 97656`. Since
`97656 % 4882 == 16`, and `gcd(4882, 97656) == 2`, **no step in the entire
488,281-step run is divisible by both.** The run could never have checkpointed,
not once.

**Fix applied:** the checkpoint block is now a sibling of the evaluation block
rather than nested inside it, so `--checkpoint-every` stands alone.
`next_checkpoint_step` no longer takes `math.lcm(eval_every, checkpoint_every)`
— it just uses `checkpoint_every` (the `math` import became unused and was
dropped). Verified with `--eval-every 5 --checkpoint-every 4`: checkpoints now
land at 4/8/12/16/20 where the old code wrote only step 20. Resuming from a
checkpoint saved on a non-eval step works, and the stats file reports the right
`next_step`. 72/72 tests pass.

Startup validation of `checkpoint_every % eval_every` is deliberately *not*
added: the two schedules are now genuinely independent, so any pair is valid.

**Still recommended:** checkpoint far more often. `--checkpoint-every 97656` is
20% of the run — 10 hours of unprotected work even now that it fires correctly.
Use something nearer 1-2% of `train_steps`.
