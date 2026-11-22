---
name: add-mixture-source
description: Add, remove or reweight a data source in an alpha mixture config (alpha/mixture_config_*.json) — either the pretraining mixture or the instruction-tuning one — and verify it will actually work before a training run. Use when asked to add a dataset to the mixture, change mixture weights, swap a corpus (e.g. fineweb to fineweb-edu), add an instruction/SFT dataset, or check that a mixture config is correct.
---

# Changing an alpha training mixture

A mixture config is the record of what a run trained on. Treat editing it as
changing an experiment definition, not editing a settings file: the shipped
checkpoint in `alpha/release_weights/README.md` is only reproducible if the
config says exactly which corpus subset it read.

Work in `alpha/`. Use `./venv/bin/python` — the venv has `datasets` and JAX.

## First: which config?

There are two kinds, they are not interchangeable, and the same dataset almost
never belongs in both.

Each kind is versioned, and a version that a completed run consumed is frozen
(see below) -- so adding a source means forking to the next version, not
editing the current one. As of 2026-11-22 the files are
`mixture_config_pretrain_v1.json` and `_v2.json` (v2 adds `codeparrot_python`,
4 sources; used by `gpt354m_ctx512_bf16`), and
`mixture_config_instructions_v1.json` and `_v2.json` (v2 adds `code_python`,
6 sources; used by `gpt354m_ctx512_instructions_bf16`). The 124M presets still
read the v1 of each. Check `TRAINING_CONFIGS` in `generate_trainer_call.py` for
what a given preset reads rather than assuming.

| | pretraining config (`_pretrain_v*.json`) | SFT config (`_instructions_v*.json`) |
|---|---|---|
| Stage | pretraining (`--task-name train`) | fine-tuning (`--task-name instruction_tuning`) |
| Loader | `lib/data_utils_mixture.py` | `lib/data_utils_sft.py` |
| Unit | token windows over a concatenated stream | one example per sequence |
| Source needs | `text_field` | `template` + `fields` |
| Loss | every token | assistant tokens only |

Raw corpora (web text, Wikipedia, books) go in the first. Instruction, chat or
demonstration corpora go in the second. If the request does not say, the
give-away is the dataset's shape: a single `text` column means pretraining, an
instruction/response pair or a `messages` list means SFT.

Sections 1–5 below are the pretraining config. Section 6 is the SFT one.

## Then: edit in place, or fork to the next version?

Mixture configs are versioned (`_v1`, `_v2`, …) and a version that a run has
already consumed is **frozen**. Editing one in place rewrites the description
of a run that already happened — which is exactly how the released
`checkpoint_148428` ended up with a config file that no longer reproduces it.

- **A version no run has used yet** — edit it in place.
- **A version some run has used** — copy it to the next `_vN`, edit the copy,
  and point the preset in `alpha/generate_trainer_call.py` at the new file.
  Give the new file a top-level `"description"` saying what it changes and why;
  that field is free text and both loaders ignore it.

To find out which applies, check whether a checkpoint directory or
`alpha/release_weights/README.md` records a run against the current version. If
in doubt, fork — a spare version file costs nothing and a rewritten one costs a
reproduction.

## 1. Say what register is missing before picking a dataset

Read the current config first. The useful question is not "what dataset is
good" but "what kind of text does this model currently never see". A 124M model
at ~2B tokens has very little capacity to spare, so each source should buy a
register the others do not cover.

The existing sources and what each is for (v1; v2 adds `codeparrot_python`
for Python source):

| Source | Register |
|---|---|
| `HuggingFaceFW/fineweb-edu` | filtered general web text |
| `HuggingFaceTB/smollm-corpus` (`cosmopedia-v2`) | explanatory prose — textbooks, stories, how-tos |
| `wikimedia/wikipedia` (`20231101.en`) | encyclopedic fact |

Wikipedia is deliberately capped at 0.25. Weighting it high makes the model
write like an article lede, and the instruction-tuning stage is only 250 steps
(`generate_trainer_call.py`) — nowhere near enough to undo a register the base
model was saturated with. Any argument for raising it needs to beat that.

Downweight or drop something when adding. The token budget is fixed; a new
source at weight *w* takes *w* of the training signal from the others.

## 2. Vet the candidate against the hub before editing anything

Three ways a plausible dataset turns out to be unusable, all cheap to check:

```bash
./venv/bin/python -c "
from datasets import get_dataset_config_names, load_dataset
d = 'OWNER/DATASET'
print(get_dataset_config_names(d))          # gated / script-based fail here
ex = next(iter(load_dataset(d, name='CONFIG', split='train', streaming=True)))
print(sorted(ex.keys()))                    # confirms text_field
print(repr(ex['text'][:200]))               # confirms it is what you think
"
```

- **Script-based datasets are dead** on `datasets` 4.x (`RuntimeError: Dataset
  scripts are no longer supported`). `togethercomputer/RedPajama-Data-1T` is
  one.
- **Gated datasets** raise `DatasetNotFoundError` and need hub auth.
  `bigcode/the-stack-smol` is one.
- **The text field is often not `text`.** Set `text_field` to what the probe
  printed.

## 3. Add the entry

Every source needs `config_name` whenever the dataset publishes more than one
config — the loader enforces this and will refuse the run otherwise. This is
the point of the field: `wikimedia/wikipedia` is 323 per-language dumps and
`HuggingFaceFW/fineweb` is 114 snapshots, so the dataset id alone does not say
what was trained on.

```json
{
  "name": "short_id",
  "dataset": "OWNER/DATASET",
  "config_name": "CONFIG",
  "split": "train",
  "text_field": "text",
  "weight": 0.3,
  "note": "what register this buys"
}
```

**Make the weights sum to exactly 1.0.** `MixtureDatasetConfig` normalizes
whatever it is given, so weights of 0.3 and 0.2 silently become 60/40 — the
file then states a mixture that is not the one that runs. Summing to 1.0 keeps
the file honest. Re-check the sum after every edit.

## 4. Verify with check_mixture.py

```bash
./venv/bin/python check_mixture.py mixture_config_pretrain_v1.json
```

It validates every config name against the hub, draws one sequence from **each**
source regardless of weight, decodes it, then runs the real batch iterator.
Exits non-zero on failure. Run it before reporting the change as done.

**Read the decoded text — do not just check that it exited 0.** A config name
that passes the hub check can still be the wrong corpus: `20231101.ab` is a
valid Wikipedia dump, it is just Abkhazian. The per-source draw exists because
the batch loop samples by weight, so a low-weight source can go untouched in a
short run and its broken `text_field` would otherwise surface hours into
training.

Mixture drift of several points over a handful of batches is sampling noise,
not an error. `--batches 100+` to watch it converge.

## 5. Update the records

- `alpha/README.md` — the mixture paragraph names the sources and weights.
- `alpha/generate_trainer_call.py` — if you forked to a new version, the
  preset's `mixture-config` has to point at it, or the new file is never read.
- `alpha/release_weights/README.md` — only when a version was edited in place
  rather than forked: a released checkpoint trained on the pre-edit config is
  no longer reproducible from that file, so record the old mixture inline
  there, with explicit config names. Forking makes this step unnecessary,
  which is the point of forking.

## 6. The instruction-tuning config

The SFT config mixes examples, not tokens. Same weighted
sampling, same hash holdout, same "weights must sum to 1.0" rule — but a source
declares a **template** and a **field map** instead of a `text_field`, because
SFT corpora disagree on both the shape of an example and the names of its
columns.

Two templates:

- `alpaca` — a flat triple. Field map must name `instruction` and `output`;
  `input` is optional. Dolly calls its columns `context` and `response`, which
  is exactly what the map is for.
- `messages` — a list of `{role, content}` turns. Field map names `messages`.
  System turns are dropped; every assistant turn is supervised.

```json
{
  "name": "short_id",
  "dataset": "OWNER/DATASET",
  "split": "train",
  "template": "alpaca",
  "fields": {"instruction": "instruction", "input": "input", "output": "output"},
  "weight": 0.2,
  "note": "what capability this buys"
}
```

Probe the columns before writing the map — this is the step that fails most
often, and it fails *silently* if you guess wrong, by training the model to
produce the question:

```bash
./venv/bin/python -c "
from datasets import load_dataset
ex = next(iter(load_dataset('OWNER/DATASET', split='train', streaming=True)))
print(sorted(ex.keys()))
print({k: str(v)[:120] for k, v in ex.items()})
"
```

Top-level keys: `max_length` (what every sequence is padded to), `mask_prompt`
(leave true — false is the pretraining objective), `on_overflow` (`drop` or
`truncate` for examples that exceed `max_length`).

**Pick sources for capability, not register.** v1's five each buy something
distinct: bulk short instructions (Alpaca-cleaned), grounded answering from a
passage (Dolly), human-written quality (no_robots), multi-turn dialogue
(SmolTalk everyday-conversations — the only source matching how `chat_jax.py`
prompts), and continuity with the pre-mixture runs
(`data/instruction-data.json`, capped at 0.10). Adding a source that duplicates
one of those mostly just takes weight from the rest.

**Watch response length against the model.** This is a 124M model at 512
context. A source of long chain-of-thought answers spends most of its weight on
sequences it cannot fit or learn, and `on_overflow: "drop"` will silently eat
them — check the `Dropped:` line in the stats output after verifying.

Verify the same way, with the same tool:

```bash
./venv/bin/python check_mixture.py mixture_config_instructions_v2.json
```

It sniffs which config kind it was given. For the SFT one it additionally
prints the **supervised span** of each sample. Read it: if the supervised text
is the question rather than the answer, the `fields` map is the wrong way
round, and nothing else in the pipeline would have caught it.

## Judging whether the change helped

Not on the loss curve — but for a different reason than it used to be.
Validation is now a held-out slice of the mixture itself, so **editing the
mixture edits the validation set**: the val loss after the change is measured
on different text than before it, and the two numbers are not comparable. A
reweight that makes the mixture easier lowers val loss without the model
having improved. Use `alpha/generation_evaluation/` after instruction tuning
instead, and say so when reporting results rather than quoting a val loss as
evidence.

Within a single run the val loss is a real held-out number and is worth
watching; it is the comparison *across* mixture edits that is meaningless.

Also watch the run log for `Restarting iterator for <name>`: at training scale
that means the source is too small for its weight and is being repeated.
