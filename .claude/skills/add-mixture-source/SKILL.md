---
name: add-mixture-source
description: Add, remove or reweight a data source in an alpha pretraining mixture config (alpha/mixture_config_*.json), and verify it will actually work before a training run. Use when asked to add a dataset to the mixture, change mixture weights, swap a corpus (e.g. fineweb to fineweb-edu), or check that a mixture config is correct.
---

# Changing an alpha training mixture

A mixture config is the record of what a run trained on. Treat editing it as
changing an experiment definition, not editing a settings file: the shipped
checkpoint in `alpha/release_weights/README.md` is only reproducible if the
config says exactly which corpus subset it read.

Work in `alpha/`. Use `./venv/bin/python` — the venv has `datasets` and JAX.

## 1. Say what register is missing before picking a dataset

Read the current config first. The useful question is not "what dataset is
good" but "what kind of text does this model currently never see". A 124M model
at ~2B tokens has very little capacity to spare, so each source should buy a
register the others do not cover.

The existing three and what each is for:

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
./venv/bin/python check_mixture.py mixture_config_large.json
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
- `alpha/release_weights/README.md` — if a released checkpoint was trained on
  the pre-edit config, that file's command no longer reproduces it. Record the
  old mixture inline there, with explicit config names.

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
