# alpha — a GPT-2 style transformer from scratch in JAX

A GPT-2 style decoder-only transformer written from scratch in JAX/Flax and trained end-to-end on
a single home GPU (RTX 4090, 24 GB). Everything is here — attention, the transformer block, the
data pipeline, the training loop, instruction tuning, sampling, and evaluation against real GPT-2
— with no `transformers` model code in the training path (HuggingFace is only used to *import*
GPT-2 weights as a baseline).

**All commands below are run from this folder.**

References:

- Sebastian Raschka, *Build a Large Language Model (From Scratch)* — the implementation is kept
  deliberately comparable to it, see [experiments/torch_trainer/](experiments/torch_trainer/)
- Pretrained reference weights: <https://huggingface.co/openai-community/gpt2>

---

## Layout

```
alpha/
├── trainer.py                    # entry point: pretraining + instruction tuning
├── chat_jax.py                   # interactive chat/completion from a checkpoint
├── generate_trainer_call.py      # emits a full trainer.py command from a token budget
├── check_mixture.py              # dry-run a mixture config before training on it
├── convert_hf_gpt2_to_jax.py     # HF GPT-2 weights -> this repo's checkpoint format
├── plot_training.py              # loss/perplexity curves from checkpoint metrics
├── stats_viewer.py               # local web viewer for stats.jsonl (live charts + mixture state)
├── mixture_config_pretrain_v{1,2}.json      # dataset mixture for the pretraining runs (v2 adds code)
├── mixture_config_instructions_v{1,2}.json  # instruction mixture for the fine-tuning stage (v2 adds code)
├── lib/
│   ├── attention.py              # CasualAttention, MultiHeadAttention (causal, batched)
│   ├── transformer.py            # pre-LN block + 4x GELU feed-forward
│   ├── model.py                  # GPTModel, masked cross-entropy loss, param counting
│   ├── model_configs.py          # gpt-test / gpt-124m-short-context / gpt-354m-short-context / gpt-124m
│   ├── tokenizer.py              # tiktoken gpt2 + JIT/scan-based generator
│   ├── data_utils.py             # the-verdict, instruction data, HF streaming
│   ├── data_utils_mixture.py     # weighted sampling + train/val document split across streams
│   ├── data_utils_sft.py         # the same, over instruction *examples*, with prompt masking
│   ├── mask_utils.py             # AdamW weight-decay mask (no decay on bias/LN/embeddings)
│   ├── stats_logger.py           # append-only JSONL stats log written during training
│   └── stats_viewer.html         # the viewer page stats_viewer.py serves
├── data/
│   ├── the-verdict.txt           # tiny corpus for smoke tests (train_test task)
│   └── instruction-data.json     # instruction/input/output triples for fine-tuning
├── generation_evaluation/        # generate samples to JSON, then compare (optionally LLM-judged)
├── experiments/                  # one-off investigations, not part of the training path
│   ├── compare_losses.py         # JAX vs PyTorch loss curves (sanity check)
│   ├── torch_trainer/            # PyTorch reference trainer (Raschka), input to the above
│   └── verify_mask.py            # prints which params get weight decay
├── colabs/                       # scratch notebooks used while building the pieces
│   ├── model.ipynb               # attention / transformer / model walk-through
│   └── tokenizer.ipynb           # hand-rolled tokenizer before switching to tiktoken
├── release_weights/README.md     # what each released checkpoint was trained with
└── test_*.py                     # pytest suite (tokenizer, loss masking, both mixtures)
```

Checkpoint directories (`checkpoints_*/`) are gitignored; they hold `checkpoint_NNNN.pkl`,
`checkpoint_final.pkl`, TensorBoard event files, and `stats.jsonl`.

## Setup

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements_cuda.txt      # GPU: jax[cuda13_local], flax, optax, datasets, ...
pytest                                    # tokenizer / loss-masking / data-pipeline tests
```

`requirements_cuda.txt` is the one that matters for training on the 4090.
`requirements.txt` is the older CPU/notebook list (it pulls TensorFlow and is missing
`optax`/`datasets`).

Sanity check that JAX sees the GPU:

```bash
python -c "import jax; print(jax.default_backend(), jax.devices())"
```

## The model

[lib/model.py](lib/model.py) → `GPTModel`, a standard pre-LayerNorm GPT:

- learned token + positional embeddings (`nn.Embed`, normal(1.0) init to match PyTorch)
- N × `Transformer` blocks: `LN → MHA → dropout → residual → LN → FFN(4×, GELU) → dropout → residual`
- final LayerNorm (eps 1e-5) → `output_proj` to vocab (no weight tying, no bias)
- causal mask is a `tril` matrix stored in Flax's **`buffers`** collection, not in `params`,
  so params and buffers travel separately through the training state
- all `Dense` layers use PyTorch's default init (`U(±1/√fan_in)`) so losses line up with the
  PyTorch reference implementation

Attention ([lib/attention.py](lib/attention.py)) comes in two flavours: `CasualAttention` (single
head, written first for clarity) and `MultiHeadAttention` (fused Q/K/V projections, reshape to
`[B, H, T, d]`, used everywhere in training).

Configs ([lib/model_configs.py](lib/model_configs.py)), all vocab 50257, dropout 0.1:

| name | context | emb_dim | heads | layers | qkv_bias | params |
|---|---|---|---|---|---|---|
| `gpt-test` | 64 | 90 | 3 | 2 | false | — |
| `gpt-124m-short-context` | 512 | 768 | 12 | 12 | false | 124,018,944 |
| `gpt-354m-short-context` | 512 | 1024 | 16 | 24 | false | 354,225,152 |
| `gpt-124m` | 1024 | 768 | 12 | 12 | true (HF GPT-2 compatible) | 124,018,944 |

Parameter counts are `count_trainable_parameters`, which **excludes `output_proj`** — that is where
the conventional GPT-2 "124M" comes from. Since there is no weight tying here, allocation is larger:
162,616,320 for the 124M and 405,688,320 for the 354M. The second number is the one that sizes
optimizer state (float32 params + gradients + AdamW moments ≈ 16 bytes each, so 2.4 GiB and
6.1 GiB), which is what decides the micro-batch that fits on the card.

`gpt-124m-short-context` is the one all released runs used. `gpt-354m-short-context` is GPT-2
medium's shape (24 layers, 1024-wide, 16 heads) at the same 512 context — it fits on the 4090, but
not at the 124M's micro-batch. `gpt-124m` exists to host converted HuggingFace GPT-2 weights.
Architecture is selected with `--model-name`; to add one, add a dict and register it in
`get_config`.

**Loss** is cross-entropy with `ignore_index=-100`: targets equal to `-100` are dropped from
both numerator and denominator, which is what makes instruction padding masking work.

## Data

`trainer.py --task-name` selects one of three pipelines:

| task | training data | validation data |
|---|---|---|
| `train` | weighted mixture of HF streaming datasets (`--mixture-config`, required) | held-out slice of the same mixture |
| `train_test` | `data/the-verdict.txt` (first `--train-ratio`) | `data/the-verdict.txt` |
| `instruction_tuning` | weighted mixture of instruction corpora (`--mixture-config`, required) | held-out slice of the same mixture |

**Mixture** ([lib/data_utils_mixture.py](lib/data_utils_mixture.py)): each source is a streaming HF
dataset with a weight; per batch a source is drawn from the normalized weights, tokenized into a
per-source buffer, and sliced into `max_length` windows with `stride` (the trainer sets
`stride = context_length`, i.e. non-overlapping windows). Exhausted sources restart.
`--stats-every` prints per-source document, token and batch shares.
[mixture_config_pretrain_v1.json](mixture_config_pretrain_v1.json) is FineWeb-Edu (0.45) +
Cosmopedia-v2 (0.30) + Wikipedia (0.25), chosen to cover three registers a 124M model otherwise
never sees together: filtered web text, explanatory prose written for a reader (textbooks, stories,
how-tos — the register instruction tuning builds on), and encyclopedic fact. Wikipedia is
deliberately capped; weighting it higher makes the model write like an article lede and gives the
short instruction tuning stage a register it has to undo.

[mixture_config_pretrain_v2.json](mixture_config_pretrain_v2.json) adds a fourth register, Python
source code (`codeparrot/codeparrot-clean`, 0.15), and pays for it out of the prose sources —
FineWeb-Edu 0.35, Cosmopedia 0.28, Wikipedia 0.22 — mostly from FineWeb-Edu as the broadest and most
redundant of the three. Python only, deliberately: at this capacity one language learned properly
beats five learned badly. Two details worth knowing before extending it — its `text_field` is
`content`, not `text`, and the obvious alternatives don't work. `HuggingFaceTB/smollm-corpus`'s
`python-edu` config ships blob IDs rather than code (the content lives in S3), `codeparrot/github-code`
is script-based and dead on `datasets` 4.x, and `bigcode/the-stack-smol` and `bigcode/starcoderdata`
are both gated.

**Mixtures are versioned and frozen once used.** A config file is the record of what a run read, so
a version some run has consumed is never edited in place — to change the mixture, copy it to the
next `_vN`, edit that, and point the preset's `mixture-config` at the new file. Editing in place
rewrites the description of a run that already happened, which is why the released
`checkpoint_148428` has no config file that reproduces it (see
[release_weights/README.md](release_weights/README.md)). Each file carries a top-level
`"description"` saying what it is; both loaders ignore unknown top-level keys, so it costs nothing.

Dry-run a mixture before spending a GPU on it with
[check_mixture.py](check_mixture.py), which draws one sequence from *every* source (not just the
heavily weighted ones), decodes it so you can see what the model would actually read, then runs the
real batch iterator and reports throughput and the realized mixture. Exits non-zero on failure.

```bash
python check_mixture.py mixture_config_pretrain_v1.json          # defaults to 5 batches
python check_mixture.py mixture_config_pretrain_v1.json --batches 100
python check_mixture.py mixture_config_instructions_v1.json   # works on either kind
```

It handles both mixture kinds, sniffing which one it was given from the presence of `template` in
the sources. For an instruction mixture it also prints the *supervised* span of each sample — the
part that reaches the loss. That is the check for a swapped `fields` map: if the supervised text is
the question rather than the answer, the columns are the wrong way round, and no shape or dtype
assertion would have caught it.

**Mixture holdout.** `--task-name train` validates on a slice of the mixture it trains on. Each
document is assigned to the training or the validation side by a hash of its *text*
(`data_utils_mixture.holdout_bucket`), so the split is the same in every process and survives
shuffling, shard reordering and iterator restarts — the training iterator is built with
`holdout='exclude'` and the validation set with `holdout='only'`, over the same config, fraction
and seed, which makes them disjoint by construction rather than by convention.
`--holdout-fraction` (default 0.01) sets the size of the held-out slice and `--holdout-seed`
selects which documents land in it; changing either changes the validation set, so a val loss is
only comparable to another run's at the same two values.

The validation set is materialized once at startup: `--val-batches` (default 20) batches, drawn
with shuffling off so the same batches are evaluated at every step and reproduce across runs, and
apportioned across sources by weight rather than sampled — so its mixture matches the training
mixture exactly instead of drifting a few points at a couple hundred draws. Building it costs one
scan of roughly `1 / holdout-fraction` documents per kept document, which is a startup cost of
under a minute at the defaults. `check_mixture.py --holdout only` shows what it is drawn from.

A source must also give `config_name` whenever its dataset publishes more than one config —
`wikimedia/wikipedia` is hundreds of per-language dumps and `HuggingFaceFW/fineweb` is 114
snapshots, so the dataset id alone does not say what a run trained on. The name is checked against
the hub when the config file is read, so a missing or mistyped one fails in the first second rather
than after the datasets are opened; if the hub is unreachable the check warns and the run proceeds.

### Instruction mixture

Fine-tuning has its own mixture module ([lib/data_utils_sft.py](lib/data_utils_sft.py)) and its own
config, because the pretraining one mixes the wrong thing. There a corpus is one long token stream:
documents are concatenated and sliced into fixed windows. An instruction example is an atom — it
must not be split across sequences, it must not share a sequence with an unrelated example, and only
the assistant's half of it should contribute loss. So this module mixes *examples*, and the config
carries three things the pretraining schema has no slot for:

- **a template and field map per source**, because SFT corpora disagree on both the shape and the
  names. `alpaca` is a flat instruction/input/output triple; `messages` is a list of chat turns.
  Dolly calls its columns `context` and `response`, which is why the mapping is explicit rather than
  guessed;
- **`mask_prompt`** (default true), which is what makes this instruction tuning rather than more
  pretraining — see below;
- **`max_length` and `on_overflow`** (`drop` or `truncate`), because an example that does not fit
  the context window has to be rejected rather than windowed.

Everything else is shared with the pretraining mixture: weighted sampling, the hash-based holdout,
and exact apportionment of the validation set.

[mixture_config_instructions_v1.json](mixture_config_instructions_v1.json) is Alpaca-cleaned (0.35) +
Dolly-15k (0.25) + no_robots (0.15) + SmolTalk everyday-conversations (0.15) +
`data/instruction-data.json` (0.10). The local file is kept at a small weight so losses stay roughly
comparable to the pre-mixture runs without dominating them; Dolly is the one source that answers
from a supplied passage, so it teaches grounding rather than recall; no_robots is entirely
human-written, the quality anchor against Alpaca's synthetic uniformity; and everyday-conversations
is the only multi-turn source, which matters because [chat_jax.py](chat_jax.py) keeps five exchanges
of history at inference — without it the whole chat path is out of distribution.

[mixture_config_instructions_v2.json](mixture_config_instructions_v2.json), the mixture the 354M
fine-tuning preset reads, adds the register v1 has none of: Python coding instructions
(`HuggingFaceTB/smoltalk`, `self-oss-instruct` config, 0.20), so the code the 354M base model saw in
[mixture_config_pretrain_v2.json](mixture_config_pretrain_v2.json) is reachable through an
instruction rather than only through completion. Alpaca-cleaned drops to 0.22 and Dolly to 0.18 to
pay for it, mostly the former as the most redundant of the five; the other three are unchanged.
`self-oss-instruct` over the shorter alternatives (`iamtarun/python_code_instructions_18k_alpaca`,
`sahil2801/CodeAlpaca-20k`) because its answers explain and then give a documented function, which is
the shape wanted at inference, and because it is `messages`-shaped like everyday-conversations and so
arrives through the same chat path. It is also the longest source here — median 347 formatted tokens
against Alpaca-cleaned's 152, and 17% exceed `max_length` and are dropped. Drops are re-drawn, so the
realized share is the full 20%; what they cost is a skew toward the shorter answers.

**Format.** Single-turn examples render as:

```
<|user|>
{instruction} {input}
<|assistant|>
{output}<|endoftext|>
```

and a conversation repeats the two blocks. `<|user|>` and `<|assistant|>` are *not* tokenizer
specials — the GPT-2 encoding only knows `<|endoftext|>`, so they encode as five ordinary tokens
each. That is fine as long as training and inference use byte-identical strings, which is why both
go through `data_utils_sft.render_prompt` / `render_chat` rather than formatting their own.

**Prompt masking.** Targets are `-100` — dropped from both numerator and denominator by
`model.compute_loss` — everywhere except the assistant's own tokens and the final `<|endoftext|>`.
Without it, 67 % of the loss on `data/instruction-data.json` lands on prompt tokens, and the model
mostly learns to write instructions. EOT is deliberately supervised: stopping is the behaviour
instruction tuning most needs to teach. Every assistant turn in a multi-turn example is supervised,
not just the last. Set `"mask_prompt": false` to get the pretraining objective back for comparison.

**Fixed-length padding.** Every sequence is right-padded to `max_length`, so all batches share one
shape and the jitted train step is traced once. Padding within each batch to its longest example
instead produced 35 distinct shapes on the local file alone, i.e. 35 compilations. The cost is
wasted compute on short examples; packing several examples per sequence would recover it and is not
implemented.

## Training

```bash
python trainer.py \
  --task-name train --mixture-config mixture_config_pretrain_v1.json \
  --model-name gpt-124m-short-context \
  --train-steps 19073 --batch-size 16 --max-length 512 \
  --gradient-accumulation-steps 64 --dtype bfloat16 \
  --learning-rate 6e-4 --weight-decay 0.1 --warmup-steps 572 \
  --checkpoint-dir ./checkpoints/checkpoints_gpt124m_ctx512_bf16 \
  --logdir ./checkpoints/checkpoints_gpt124m_ctx512_bf16/ \
  --eval-every 190 --checkpoint-every 476 --stats-every 190
```

That is 10B tokens at 524,288 tokens per optimizer step — the batch GPT-3 125M and nanoGPT use —
in roughly 28 hours on an RTX 4090. Runs before 2026-08-17 used `--batch-size 10
--gradient-accumulation-steps 4` (20,480 tokens/step, 25x smaller) in float32; that recipe is
still available as `--config-name gpt124m_ctx512_fp32`.

What the loop does:

- **Gradient accumulation** — gradients are summed over `--gradient-accumulation-steps`
  micro-batches, averaged, then applied. A "step" in logs/checkpoints is an *optimizer* step.
- **Optimizer** — AdamW (`b2=0.95`, `eps=1e-8`) with a decay mask from
  [lib/mask_utils.py](lib/mask_utils.py): no weight decay on biases, LayerNorm scales, or
  embeddings.
- **LR schedule** — linear warmup → cosine decay to 10 % of peak.
- **Eval** — every `--eval-every` steps over the whole cached validation set (dropout off).
- **Precision** — `--dtype` (default `bfloat16`) sets the dtype of activations and matmuls.
  Parameters, gradients and optimizer state stay float32 regardless, so checkpoints are
  identical either way and can be resumed under either setting. The loss and the attention
  softmax are also forced to float32, since both reduce over too many terms for an 8-bit
  mantissa. Use `--dtype float32` to reproduce a pre-2026-08-17 run exactly.
- **Checkpoints** — every `--checkpoint-every` steps: pickle of `{step, params, metrics}`;
  `checkpoint_final.pkl` at the end.
  Note only *trainable params* are saved — buffers (the causal mask) are regenerated on load.
- **TensorBoard** — with `--logdir`: train/val/best loss, LR, tokens/s, total tokens.
  `./make_tmux.sh` opens a tmux session with TensorBoard on port 6006 plus a work pane.
- **Stats file** — `stats.jsonl` is written next to the TensorBoard logs (or in
  `--checkpoint-dir` when there is no `--logdir`; `--stats-file` overrides, `--no-stats-file`
  disables). One JSON object per line: a header with the total step count and the run config,
  then losses/perplexity/LR/throughput at each eval, the full mixture statistics every
  `--stats-every` steps, and a record per checkpoint written (with the step the next one is due
  at, so a reader knows what is coming). This is what [stats_viewer.py](stats_viewer.py) reads — see
  [Watching a run](#watching-a-run).

Resuming:

- `--resume-from ckpt.pkl` — restores params, `step`, and metrics history, and rebuilds the LR
  schedule so it continues from the right point on the cosine curve. Optimizer moments are
  **not** restored (they're not in the checkpoint), so momentum restarts cold.
- `--load-from ckpt.pkl` — params only; step counter, optimizer and metrics start fresh. This is
  how instruction tuning starts from a pretrained checkpoint.

Instruction tuning on top of a pretrained run:

```bash
python trainer.py \
  --task-name instruction_tuning \
  --mixture-config mixture_config_instructions_v1.json \
  --load-from checkpoints/checkpoints_gpt124m_ctx512_bf16/checkpoint_final.pkl \
  --model-name gpt-124m-short-context \
  --train-steps 1525 --batch-size 16 --max-length 512 \
  --gradient-accumulation-steps 4 \
  --learning-rate 3e-5 --weight-decay 0.0 --warmup-steps 46 \
  --checkpoint-dir ./checkpoints/checkpoints_gpt124m_ctx512_instructions_bf16 \
  --logdir ./checkpoints/checkpoints_gpt124m_ctx512_instructions_bf16/ \
  --eval-every 15 --checkpoint-every 38 --stats-every 15
```

`--learning-rate 3e-5`, not the pretraining 5e-4 this preset used to inherit: `--load-from` restores
parameters only, so fine-tuning starts a fresh warmup → cosine curve, and peaking it near the
pretraining peak is a second pretraining run rather than a fine-tune.

[generate_trainer_call.py](generate_trainer_call.py) writes these commands for you from a token
budget, choosing `eval_every`/`checkpoint_every` so a run produces ~100 eval points and ~5
checkpoints:

```bash
# gpt124m_ctx512_bf16, the default
python generate_trainer_call.py 10b
# the old float32 recipe
python generate_trainer_call.py 8b --config-name gpt124m_ctx512_fp32
python generate_trainer_call.py 5m --config-name gpt124m_ctx512_instructions_bf16 \
  --load-from ./checkpoints/checkpoints_gpt124m_ctx512_bf16
# the 354M model
python generate_trainer_call.py 10b --config-name gpt354m_ctx512_bf16
```

Presets are named `<params>_ctx<context>[_task]_<dtype>`, putting everything that changes the
numerics on the label instead of leaving it to be inferred:

- `<params>_ctx<context>` identifies the architecture. Parameter count alone doesn't — there are two
  124M configs, `gpt-124m-short-context` at 512 and `gpt-124m` at 1024. The context tracks
  `model_name`'s `context_length`, not the preset's `max_length`; they're equal in every preset
  today, but nothing ties them and it's the architecture being named.
- `<dtype>` is on every preset, not just the odd one out — marking only float32 would leave
  bfloat16 reading as an unmarked default.

Both halves are enforced, not conventional: `test_generate_trainer_call.py` parses every preset name
and fails if the context disagrees with the architecture's `context_length`, if the dtype disagrees
with the preset, or if `<params>` is not the model's real trainable count rounded to the nearest
million.

**The 354M presets carry one unmeasured number.** Everything in the 124M presets came off
`bench_dtype.py` on the 4090; nothing has been run for the 354M. Its `batch_size` of 8 is a memory
estimate — float32 params, gradients and AdamW moments are ~6.1 GiB of the card's 24 before any
activations, so the 124M's 16 is unlikely to fit. Measure before committing to a long run:

```bash
python bench_dtype.py --model-name gpt-354m-short-context
```

If the optimum moves, keep `batch_size × gradient_accumulation_steps` at 1024 so the run still sees
524,288 tokens per optimizer step. Everything else in the preset follows GPT-3 350M, whose shape
this is: a 0.5M-token batch, `learning_rate` 3e-4 (half the 125M's 6e-4), and a warmup GPT-3 sizes
at 375M tokens — 715 steps at this batch. The preset declares `warmup_frac` 0.03 rather than that
count, which comes to 715 only near a 12.5b budget; see below.

They were `large` / `large_bf16` / `instructions` until 2026-08-17; `large` dated from a time when
the only other preset was the same model at a 256-token context and never meant model size — at
124M this is GPT-2 *small*. Every preset writes to `./checkpoints/checkpoints_<preset name>`, with
`--logdir` the same directory, so nothing has to be looked up to know where a run landed and two
presets can never share a directory — which would interleave their checkpoints and leave
`--load-from` resolving across both. The directories kept the old `large` names until 2026-11-22;
runs made before then are still on disk under those paths, and the results table below lists them.
`mixture_config_large.json` was renamed to
`mixture_config_pretrain_v1.json` alongside the presets, since a corpus belongs to a training stage
rather than to a model size and the same file feeds every pretraining run.

The budget counts tokens *streamed*, so gradient accumulation is already inside it. Before
2026-08-17 it counted micro-batches and the summary reported the accumulation multiple afterwards
as "4x requested"; budgets written down under the old meaning are `gradient_accumulation_steps`
times smaller than the number that now reproduces them, which is why the documented
390,625-step run above is `8b` rather than `2b`.

The token budget drives all five presets. Instruction runs used to be pinned to 250 steps regardless
of what was asked for, which made sense when the only fine-tuning data was 1,100 examples; with a
real mixture behind it the budget is the thing worth choosing.

Warmup follows the budget for every preset: each declares a `warmup_frac` (0.03) rather than a step
count, and `generate_trainer_call.py` refuses a preset carrying a literal one. 50m buys 1,525 steps
and 46 of warmup, 200m buys 6,103 and 183.

The two forms fix different quantities and neither fixes both. A literal count holds the warmup
constant in tokens and lets its share of the run float; a fraction holds the share and lets the
tokens follow the budget. The share is what the schedule's shape depends on and the one that drifts
unnoticed — the 40 the fine-tuning presets used to carry is 16 % of a 5m run and 0.8 % of a 100m
one, and the 200 the bf16 pretraining preset carried until 2026-11-22 is 1.0 % of a 10b run against
4.2 % of a 2.5b one, under one name. So 0.03 is a schedule choice, not a way of hitting GPT-3's
375M warmup *tokens*: 3 % comes to that figure only near 12.5b, while at 10b it is 572 steps / 300M
tokens and the 28b run on disk warmed up over 1,602 steps / 840M. Below `MIN_WARMUP_STEPS` (20) the fraction gives way to the floor, since warming up
over five steps is a step change in learning rate rather than a ramp; below 80 steps even the floor
is capped at a quarter of the run, because the trainer rejects `warmup_steps >= train_steps`.

`--load-from` takes the *directory* of the run to start from and resolves it to a file —
`checkpoint_final.pkl`, or the highest-numbered checkpoint if the run was interrupted. It is
required for the `*_instructions` presets: without it the generated command would pretrain a
randomly initialized model on instruction data and produce nothing usable, which is not a mistake
worth writing a command for. Passing a `checkpoint_*.pkl` path directly also works.

Two things the summary now spells out, because the budget alone is misleading:

- **Tokens actually streamed** is `gradient_accumulation_steps` times what you asked for. The
  budget buys *optimizer* steps, and each one consumes that many micro-batches. It is reported
  rather than corrected — changing the formula would silently redefine every budget already
  recorded against a released checkpoint.
- **Examples drawn**, for instruction runs. One example fills one whole sequence however short it
  is, so the token figures count padded positions, not example content. Examples drawn against the
  size of the mixture is what says how many times the corpus is passed over.

## Inference

```bash
python chat_jax.py checkpoints/checkpoints_large/checkpoint_final.pkl --temperature 0.7 --max-tokens 100
python chat_jax.py checkpoints/checkpoints_large_instructions/checkpoint_final.pkl --instruction-format
```

`--instruction-format` wraps the prompt in `<|user|>` / `<|assistant|>` and keeps the last 5
exchanges as context. The prompt is built by `data_utils_sft.render_chat`, the same function the
training data goes through, so it ends in `<|assistant|>\n` exactly as training does — chat used to
join its parts in a way that dropped that final newline, which started every generation one token
out of distribution. In-chat commands: `/temp`, `/tokens`, `/clear`, `/quit`.

Generation itself lives in [lib/tokenizer.py](lib/tokenizer.py) → `build_generator`: the sequence
is padded to `context_length + max_new_tokens` once, and decoding runs as a single `jax.lax.scan`
with a `dynamic_slice` window and `dynamic_update_slice` writes, so the whole loop is one JIT'd
computation. `temperature=0.0` gives greedy decoding.

## Watching a run

[stats_viewer.py](stats_viewer.py) is a small local TensorBoard for the `stats.jsonl` files the
trainer writes. Point it at a directory; it finds every stats file underneath and serves a page
that polls while training runs:

```bash
python stats_viewer.py ./checkpoints              # http://127.0.0.1:6007/
python stats_viewer.py . --port 8080 --open       # every run in the project, at once
python stats_viewer.py . --host 0.0.0.0           # reachable from other machines
```

It needs nothing outside the standard library — no TensorBoard, no matplotlib, and no unpickling
of checkpoints, so it is safe to run against a directory that training is still writing to.

It binds to `127.0.0.1` by default. `--host 0.0.0.0` serves it to the network instead, which is
how you watch a run from a laptop while it trains on the box — but the server has no
authentication, so anyone who can reach the port can read every run config and metric under the
directory you pointed it at. It only ever serves GETs.

The page shows:

- **Progress** — one collapsed row per run: step against the run's total, a progress bar, current
  val loss, how long until the next checkpoint, and ETA (both extrapolated from recent step rate).
  Click it open for train/best loss, val perplexity, tokens seen, tok/s, elapsed, and the last and
  next checkpoint steps, plus the run config as logged. What you leave open stays open across
  refreshes.
- **A chart per metric**, discovered from the file and grouped by name prefix (`loss/`,
  `perplexity/`, `throughput/`, …), with EMA smoothing and a per-chart y-scale toggle. The toggle
  reads `y: linear` / `y: log` — the scale in force, not the one it switches to — and every chart
  repeats it in its top-left corner, so no curve can be misread for the axis it is drawn on.
  Dashed vertical rules mark the steps checkpoints were written at. Selecting more than one run
  overlays them on the same charts.
- **Zoom on every chart** — scroll to narrow the step window (values refit to it, so zooming into
  a flat tail expands it rather than leaving it pinned against the whole run's range),
  shift+scroll to zoom the value axis instead, drag to pan, and double-click to fit again. A zoom
  survives the poll, so a chart can be held on one region while the run keeps writing.
- **`copy` on every chart** — renders that chart to a 2× PNG (title, legend, opaque background)
  and puts it on the clipboard. Browsers only allow clipboard images in a secure context, so
  over plain http from another machine the button saves the PNG instead; on `localhost` it
  copies. The image follows the page theme, so a dark-mode page exports a dark chart.
- **Mixture sources** — the latest realized share per source against its configured target, with
  drift in points, sequences, trained tokens, docs read (and held out), epoch and buffer size;
  plus how the share and trained tokens evolved over the run.

`plot_training.py` still exists for static PNGs from checkpoint metrics; the viewer is the live
one and is the only thing that shows the mixture statistics over time.

## Baseline: real GPT-2

```bash
python convert_hf_gpt2_to_jax.py --output checkpoints_gpt2/gpt2_hf_converted.pkl
python chat_jax.py checkpoints_gpt2/gpt2_hf_converted.pkl --model-name gpt-124m --temperature 1.0
```

The converter splits HF's fused `c_attn` into this repo's three `Dense` layers, maps
`ln_1/ln_2/ln_f`, the MLP, and sets `output_proj = wte.T` (GPT-2 ties them). Use
`--model-name gpt-124m` — the 1024-context, `qkv_bias=True` config.

## Evaluation

**Curves from checkpoint metrics:**

```bash
python plot_training.py --checkpoint-dir ./checkpoints/checkpoints_large --output curves.png --no-show
python plot_training.py --checkpoint-dir ./checkpoints/checkpoints_large --detailed   # + generalization gap
```

**Generation quality** ([generation_evaluation/](generation_evaluation/)) — generate to JSON per
model, then compare side by side, optionally with an LLM judge scoring coherence / fluency /
relevance / quality 1–10:

```bash
python generation_evaluation/generate.py checkpoints/checkpoints_large/checkpoint_final.pkl \
  --output generation_evaluation/outputs/trained.json --model-label trained
python generation_evaluation/generate.py checkpoints_gpt2/gpt2_hf_converted.pkl \
  --output generation_evaluation/outputs/gpt2.json --model-label gpt2 --model-name gpt-124m
python generation_evaluation/compare.py \
  --reference generation_evaluation/outputs/gpt2.json \
  generation_evaluation/outputs/trained.json --llm-eval --api anthropic
```

The judge needs `ANTHROPIC_API_KEY` or `OPENAI_API_KEY` (a `.env` in that folder is picked up).

**JAX vs PyTorch** ([experiments/](experiments/)) — `experiments/torch_trainer/gpt_train.py` trains
the same architecture in PyTorch on the-verdict; `experiments/compare_losses.py --jax-checkpoint
... --pytorch-checkpoint ...` plots both loss curves together. This is the check that the
from-scratch JAX implementation (init, LN, decay mask) actually matches the reference.
`experiments/verify_mask.py` dumps the weight-decay decision per parameter. Run both from this
folder — they resolve paths relative to the working directory, not the script.

## Runs so far

| run | data | steps | final train | final val | best val |
|---|---|---|---|---|---|
| `checkpoints_large` | Wikipedia + FineWeb mixture, 512 ctx | 390,626 | 3.566 | 4.192 | 4.167 |
| `checkpoints_large_instructions` | instruction-data.json only, pre-mixture (from the above) | 251 | 0.211 | 0.198 | 0.198 |

The instruction row predates the SFT mixture: it trained on the single local file with no prompt
masking and with a "validation" set that was a subset of its own training data, so both of its
losses are training-fit numbers over ~9 epochs of 1,100 examples. Nothing about them is comparable
to a run on [mixture_config_instructions_v1.json](mixture_config_instructions_v1.json), which reports
response-only loss on examples it has never seen — expect a much higher, and for the first time
meaningful, number.

Validation for `checkpoints_large` above was `the-verdict.txt` — a fixed, out-of-distribution
literary text, so those numbers are a relative tracker, not a held-out loss, and are **not
comparable** to runs after the mixture holdout landed, which report loss on unseen documents from
the training distribution itself (expect a lower number on the same model).
See [release_weights/README.md](release_weights/README.md) for the exact command behind each
released checkpoint.

## Rough edges worth knowing

Things that are true of the code today, kept here so they aren't rediscovered later:

- **The old instruction validation overlapped training.** `data_utils.get_dataset` computed the
  val split as `int(1.0 - train_ratio * len(data))`, which for 1100 examples at `train_ratio=0.9`
  is a negative index — the "validation" set was the *first* ~111 examples, all of which were also
  in the training split. The 0.198 val loss in the table above should be read as a training-fit
  number. Fixed by the SFT mixture's hash holdout; the `train_instructions` / `val_instructions`
  branches of `data_utils.get_dataset` are now dead code that nothing calls.
- **`instruction-data.json` alone is too small for the run it was given.** 1,100 examples /
  44,323 tokens, against 250 steps × batch 10 × accumulation 4 = 10,000 examples drawn, i.e. about
  nine epochs. That is what the 0.211 train loss is. It is now one weighted source of five.
- **Fixed-length padding wastes compute on short examples.** Padding every sequence to 512 buys a
  single jit trace, but the local file averages 40 tokens. Packing several examples per sequence
  is the fix and is not implemented; the effect is smaller on the mixture, where Dolly and
  no_robots examples are much longer.
- **The mixture holdout splits documents, not content.** Two sources carrying the *same* text
  hash identically and land on the same side, which is what you want — but a near-duplicate
  (a mirrored Wikipedia article reworded in a web crawl) differs by one byte and can land on the
  other side, so the val loss is optimistic to whatever extent the corpora overlap. Nothing
  dedupes across sources.
- **The validation set comes from the head of the stream.** It is built with shuffling off so it
  reproduces, which makes it a random-by-hash subset of the first few thousand documents of shard
  order rather than of the whole corpus. Fine where shards are homogeneous; it would skew on a
  dataset sorted by date or quality.
- ~~**Token budgets ignore gradient accumulation.**~~ Fixed 2026-08-17: `calculate_steps` now
  divides by `batch_size * gradient_accumulation_steps * max_length`, so a budget means tokens
  streamed. It had to be fixed before the accumulation-64 preset could exist — at 64 the old
  formula would have turned a `10b` request into a 640B-token run.
- **`--resume-from` resets optimizer moments.** Only params are checkpointed; Adam's `m`/`v`
  restart at zero. Fine for long runs, visible as a small loss bump.
- **`count_trainable_parameters` docstring lies.** It says it excludes `token_embed` and
  `output_proj`; the code only excludes `output_proj`.
- **`--max-length` and the model's `context_length` are independent.** `stride` is always taken
  from the model config, so if `max_length < context_length` the sliding windows skip tokens. The
  presets keep both at 512.
- `mask_utils.decay_mask` and the copy inside `experiments/verify_mask.py` are duplicates — so the
  script verifies its own copy, not the one training actually uses. Worth switching it to import
  from `lib`.
- The notebooks in `colabs/` use bare `from lib import ...` and `open('data/...')`, so their kernel
  has to be started from this folder.
