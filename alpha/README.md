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
├── mixture_config_large.json     # dataset mixture used for the 124M pretraining run
├── lib/
│   ├── attention.py              # CasualAttention, MultiHeadAttention (causal, batched)
│   ├── transformer.py            # pre-LN block + 4x GELU feed-forward
│   ├── model.py                  # GPTModel, masked cross-entropy loss, param counting
│   ├── model_configs.py          # gpt-test / gpt-124m-short-context / gpt-124m
│   ├── tokenizer.py              # tiktoken gpt2 + JIT/scan-based generator
│   ├── data_utils.py             # the-verdict, instruction data, HF streaming
│   ├── data_utils_mixture.py     # weighted sampling + train/val document split across streams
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
└── test_*.py                     # pytest suite (tokenizer, loss masking, instruction batching)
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

| name | context | emb_dim | heads | layers | qkv_bias |
|---|---|---|---|---|---|
| `gpt-test` | 64 | 90 | 3 | 2 | false |
| `gpt-124m-short-context` | 512 | 768 | 12 | 12 | false |
| `gpt-124m` | 1024 | 768 | 12 | 12 | true (HF GPT-2 compatible) |

`gpt-124m-short-context` is the one that fits comfortably on the 4090 and is used for all runs
here; `gpt-124m` exists to host converted HuggingFace GPT-2 weights. Architecture is selected with
`--model-name`; to add one, add a dict and register it in `get_config`.

**Loss** is cross-entropy with `ignore_index=-100`: targets equal to `-100` are dropped from
both numerator and denominator, which is what makes instruction padding masking work.

## Data

`trainer.py --task-name` selects one of three pipelines:

| task | training data | validation data |
|---|---|---|
| `train` | weighted mixture of HF streaming datasets (`--mixture-config`, required) | held-out slice of the same mixture |
| `train_test` | `data/the-verdict.txt` (first `--train-ratio`) | `data/the-verdict.txt` |
| `instruction_tuning` | `data/instruction-data.json` (first `--train-ratio`) | slice of the same file |

**Mixture** ([lib/data_utils_mixture.py](lib/data_utils_mixture.py)): each source is a streaming HF
dataset with a weight; per batch a source is drawn from the normalized weights, tokenized into a
per-source buffer, and sliced into `max_length` windows with `stride` (the trainer sets
`stride = context_length`, i.e. non-overlapping windows). Exhausted sources restart.
`--stats-every` prints per-source document, token and batch shares.
[mixture_config_large.json](mixture_config_large.json) is FineWeb-Edu (0.45) + Cosmopedia-v2 (0.30)
+ Wikipedia (0.25), chosen to cover three registers a 124M model otherwise never sees together:
filtered web text, explanatory prose written for a reader (textbooks, stories, how-tos — the
register instruction tuning builds on), and encyclopedic fact. Wikipedia is deliberately capped;
weighting it higher makes the model write like an article lede and gives the short instruction
tuning stage a register it has to undo.

Dry-run a mixture before spending a GPU on it with
[check_mixture.py](check_mixture.py), which draws one sequence from *every* source (not just the
heavily weighted ones), decodes it so you can see what the model would actually read, then runs the
real batch iterator and reports throughput and the realized mixture. Exits non-zero on failure.

```bash
python check_mixture.py mixture_config_large.json          # defaults to 5 batches
python check_mixture.py mixture_config_large.json --batches 100
```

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

**Instruction format** ([lib/data_utils.py](lib/data_utils.py) → `_get_finetuning_dataset`):

```
<|user|>
{instruction} {input}
<|assistant|>
{output}<|endoftext|>
```

Sequences are padded within a batch to the longest example using `<|endoftext|>`, inputs/targets
are the usual shift-by-one, and everything after the first EOT in the target is replaced with
`-100` so padding contributes no loss.

## Training

```bash
python trainer.py \
  --task-name train --mixture-config mixture_config_large.json \
  --model-name gpt-124m-short-context \
  --train-steps 390625 --batch-size 10 --max-length 512 \
  --gradient-accumulation-steps 4 \
  --learning-rate 5e-4 --weight-decay 0.03 --warmup-steps 4000 \
  --checkpoint-dir ./checkpoints_large --logdir ./checkpoints_large/ \
  --eval-every 3906 --checkpoint-every 7812 --stats-every 3906
```

What the loop does:

- **Gradient accumulation** — gradients are summed over `--gradient-accumulation-steps`
  micro-batches, averaged, then applied. A "step" in logs/checkpoints is an *optimizer* step.
- **Optimizer** — AdamW (`b2=0.95`, `eps=1e-8`) with a decay mask from
  [lib/mask_utils.py](lib/mask_utils.py): no weight decay on biases, LayerNorm scales, or
  embeddings.
- **LR schedule** — linear warmup → cosine decay to 10 % of peak.
- **Eval** — every `--eval-every` steps over the whole cached validation set (dropout off).
- **Checkpoints** — every `--checkpoint-every` steps: pickle of `{step, params, metrics}` plus a
  15-token text sample from the prompt "Every effort moves you"; `checkpoint_final.pkl` at the end.
  Note only *trainable params* are saved — buffers (the causal mask) are regenerated on load.
- **TensorBoard** — with `--logdir`: train/val/best loss, LR, tokens/s, total tokens.
  `./make_tmux.sh` opens a tmux session with TensorBoard on port 6006 plus a work pane.
- **Stats file** — `stats.jsonl` is written next to the TensorBoard logs (or in
  `--checkpoint-dir` when there is no `--logdir`; `--stats-file` overrides, `--no-stats-file`
  disables). One JSON object per line: a header with the total step count and the run config,
  then losses/perplexity/LR/throughput at each eval, and the full mixture statistics every
  `--stats-every` steps. This is what [stats_viewer.py](stats_viewer.py) reads — see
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
  --load-from checkpoints_large/checkpoint_final.pkl \
  --model-name gpt-124m-short-context \
  --train-steps 250 --batch-size 10 --max-length 512 \
  --gradient-accumulation-steps 4 \
  --learning-rate 5e-4 --weight-decay 0.03 --warmup-steps 40 \
  --checkpoint-dir ./checkpoints_large_instructions \
  --logdir ./checkpoints_large_instructions/ \
  --eval-every 2 --checkpoint-every 5
```

[generate_trainer_call.py](generate_trainer_call.py) writes these commands for you from a token
budget, choosing `eval_every`/`checkpoint_every` so a run produces ~100 eval points and ~50
checkpoints:

```bash
python generate_trainer_call.py 2b --config-name large
python generate_trainer_call.py 1m --config-name instructions   # steps pinned to 250
```

(`--config-name` is required in practice — its default value `default` isn't one of the presets.)

## Inference

```bash
python chat_jax.py checkpoints_large/checkpoint_final.pkl --temperature 0.7 --max-tokens 100
python chat_jax.py checkpoints_large_instructions/checkpoint_final.pkl --instruction-format
```

`--instruction-format` wraps the prompt in `<|user|>` / `<|assistant|>` and keeps the last 5
exchanges as context. In-chat commands: `/temp`, `/tokens`, `/clear`, `/quit`.

Generation itself lives in [lib/tokenizer.py](lib/tokenizer.py) → `build_generator`: the sequence
is padded to `context_length + max_new_tokens` once, and decoding runs as a single `jax.lax.scan`
with a `dynamic_slice` window and `dynamic_update_slice` writes, so the whole loop is one JIT'd
computation. `temperature=0.0` gives greedy decoding.

## Watching a run

[stats_viewer.py](stats_viewer.py) is a small local TensorBoard for the `stats.jsonl` files the
trainer writes. Point it at a directory; it finds every stats file underneath and serves a page
that polls while training runs:

```bash
python stats_viewer.py ./checkpoints_large        # http://127.0.0.1:6007/
python stats_viewer.py . --port 8080 --open       # every run in the project, at once
```

It needs nothing outside the standard library — no TensorBoard, no matplotlib, and no unpickling
of checkpoints, so it is safe to run against a directory that training is still writing to.

The page shows:

- **Progress** — one collapsed row per run: step against the run's total, a progress bar, current
  val loss and ETA (extrapolated from recent step rate). Click it open for train/best loss, val
  perplexity, tokens seen, tok/s, elapsed, and the run config as logged. What you leave open
  stays open across refreshes.
- **A chart per metric**, discovered from the file and grouped by name prefix (`loss/`,
  `perplexity/`, `throughput/`, …), with EMA smoothing and a per-chart log-y toggle. Selecting
  more than one run overlays them on the same charts.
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
python plot_training.py --checkpoint-dir ./checkpoints_large --output curves.png --no-show
python plot_training.py --checkpoint-dir ./checkpoints_large --detailed   # + generalization gap
```

**Generation quality** ([generation_evaluation/](generation_evaluation/)) — generate to JSON per
model, then compare side by side, optionally with an LLM judge scoring coherence / fluency /
relevance / quality 1–10:

```bash
python generation_evaluation/generate.py checkpoints_large/checkpoint_final.pkl \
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
| `checkpoints_large_instructions` | instruction-data.json (from the above) | 251 | 0.211 | 0.198 | 0.198 |

Validation for `checkpoints_large` above was `the-verdict.txt` — a fixed, out-of-distribution
literary text, so those numbers are a relative tracker, not a held-out loss, and are **not
comparable** to runs after the mixture holdout landed, which report loss on unseen documents from
the training distribution itself (expect a lower number on the same model).
See [release_weights/README.md](release_weights/README.md) for the exact command behind each
released checkpoint.

## Rough edges worth knowing

Things that are true of the code today, kept here so they aren't rediscovered later:

- **Instruction validation overlaps training.** `data_utils.get_dataset` computes the val split
  as `int(1.0 - train_ratio * len(data))`, which for 1100 examples at `train_ratio=0.9` is a
  negative index — the "validation" set ends up being the *first* ~111 examples, which are also
  in the training split. The 0.198 val loss above should be read as a training-fit number.
- **The mixture holdout splits documents, not content.** Two sources carrying the *same* text
  hash identically and land on the same side, which is what you want — but a near-duplicate
  (a mirrored Wikipedia article reworded in a web crawl) differs by one byte and can land on the
  other side, so the val loss is optimistic to whatever extent the corpora overlap. Nothing
  dedupes across sources.
- **The validation set comes from the head of the stream.** It is built with shuffling off so it
  reproduces, which makes it a random-by-hash subset of the first few thousand documents of shard
  order rather than of the whole corpus. Fine where shards are homogeneous; it would skew on a
  dataset sorted by date or quality.
- **Token budgets ignore gradient accumulation.** `generate_trainer_call.py` computes
  `steps = total_tokens / (batch_size * max_length)`, but each step consumes
  `gradient_accumulation_steps` micro-batches — so a "2B token" run with accumulation 4 actually
  streams ~8B tokens.
- **`--resume-from` resets optimizer moments.** Only params are checkpointed; Adam's `m`/`v`
  restart at zero. Fine for long runs, visible as a small loss bump.
- **`test_tokenizer.py` is currently red** — all 15 tests call `get_tokenizer("gpt2")` but
  `lib/tokenizer.py::get_tokenizer` takes no arguments. The other 15 tests pass.
- **`count_trainable_parameters` docstring lies.** It says it excludes `token_embed` and
  `output_proj`; the code only excludes `output_proj`.
- **`input_token_ids[:max_length]` in `_get_finetuning_dataset`** slices the *batch* list, not the
  sequence — harmless only because `batch_size < max_length`; long instruction examples are never
  truncated to the context window.
- **`--max-length` and the model's `context_length` are independent.** `stride` is always taken
  from the model config, so if `max_length < context_length` the sliding windows skip tokens. The
  presets keep both at 512.
- `mask_utils.decay_mask` and the copy inside `experiments/verify_mask.py` are duplicates — so the
  script verifies its own copy, not the one training actually uses. Worth switching it to import
  from `lib`.
- The notebooks in `colabs/` use bare `from lib import ...` and `open('data/...')`, so their kernel
  has to be started from this folder.
