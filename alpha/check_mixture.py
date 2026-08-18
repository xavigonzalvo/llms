#!/usr/bin/env python3
"""Smoke-test a mixture config before committing a training run to it.

Loads the config (which validates every source's hub config name against the
hub), draws one sequence from each source individually, then runs the real
batch iterator for a few steps and reports throughput and the realized mixture.

The per-source pass is the part that earns this tool. The batch loop samples by
weight, so a source at weight 0.05 may not be drawn at all in a short run and a
typo in its text_field would surface hours into training instead of here.

Decoding a sample is the other half. A config name is checked against the hub
when the config loads, but 'wikimedia/wikipedia' with config '20231101.ab' is a
perfectly valid name for the Abkhazian dump -- only reading the text catches
that you meant '.en'.

Handles both mixture kinds. A pretraining config is a token stream; an
instruction-tuning config (sources carrying a 'template') mixes examples and
masks prompts, so for those the sample shows which half of each example
actually reaches the loss -- a wrong 'fields' map usually shows up there as a
supervised span containing the question rather than the answer.

Usage:
  python check_mixture.py mixture_config_pretrain_v1.json
  python check_mixture.py mixture_config_pretrain_v1.json --batches 20
  python check_mixture.py mixture_config_pretrain_v1.json --sample-chars 600
  python check_mixture.py mixture_config_instructions_v1.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np

from lib.data_utils_mixture import (
  DEFAULT_HOLDOUT_FRACTION, DEFAULT_HOLDOUT_SEED, HOLDOUT_EXCLUDE,
  HOLDOUT_MODES, get_mixture_dataset)
from lib.data_utils_sft import IGNORE_INDEX, get_sft_dataset
from lib.tokenizer import get_tokenizer


def is_sft_config(config_path: str) -> bool:
  """Report whether a config file describes an instruction-tuning mixture.

  Keyed on 'template', which every SFT source must carry and no pretraining
  source has. Sniffing beats a --kind flag: the two configs are never
  interchangeable, so asking the user to say which one they passed only
  creates a way to get it wrong.

  Args:
    config_path: Path to a mixture config JSON

  Returns:
    True if the config is an SFT mixture

  Raises:
    OSError, ValueError: If the file cannot be read or parsed as JSON
  """
  with open(config_path, 'r') as f:
    config = json.load(f)
  return any('template' in s for s in config.get('sources', []))


def preview(text: str, limit: int) -> str:
  """Collapse a decoded sequence onto one line for display.

  Args:
    text: Decoded text
    limit: Maximum characters to show

  Returns:
    Single-line excerpt, ellipsized if truncated
  """
  collapsed = " ".join(text.split())
  if len(collapsed) <= limit:
    return collapsed
  return collapsed[:limit] + " ..."


def check_each_source(dataset, tokenizer, sample_chars: int,
                      sft: bool = False) -> list:
  """Draw one sequence from every source and show what it decodes to.

  Every source is exercised regardless of its weight, which is what makes a
  misconfigured low-weight source fail here rather than mid-run.

  Args:
    dataset: MixtureDataset to draw from
    tokenizer: Tokenizer used to decode the drawn sequences
    sample_chars: Characters of decoded text to show per source
    sft: True for an instruction mixture, which also reports the supervised
      span of each sample

  Returns:
    List of source names that failed
  """
  print("=" * 70)
  print("Per-source check (every source, regardless of weight)")
  print("=" * 70)

  failed = []
  for i, info in enumerate(dataset.datasets):
    name = info['name']
    print(f"\n  {name}:")
    started = time.perf_counter()
    targets = None
    try:
      # The library's own single-sequence path, so this exercises exactly what
      # training will run rather than a parallel reimplementation of it.
      inputs, targets = dataset._get_sequence_from_source(i)
    except Exception as e:
      print(f"    FAILED: {type(e).__name__}: {e}")
      failed.append(name)
      continue

    elapsed = time.perf_counter() - started
    read = info.get('docs_processed', info.get('examples_used', 0))
    unit = 'docs' if 'docs_processed' in info else 'examples'
    print(f"    First sequence in {elapsed:.1f}s ({read:,} {unit} read)")
    print(f"    Text: {preview(tokenizer.decode(inputs.tolist()), sample_chars)}")
    if sft:
      show_supervision(targets, tokenizer, sample_chars)

  return failed


def show_supervision(targets, tokenizer, sample_chars: int):
  """Print the span of an SFT sequence that actually reaches the loss.

  This is the check that catches a swapped 'fields' map: if the supervised
  text is the question rather than the answer, the columns are the wrong way
  round and no shape or dtype assertion would have noticed.

  Args:
    targets: Target ids for one sequence, IGNORE_INDEX where masked
    tokenizer: Tokenizer used to decode
    sample_chars: Characters of decoded text to show
  """
  targets = np.asarray(targets)
  kept = targets[targets != IGNORE_INDEX]
  share = 100 * len(kept) / max(len(targets), 1)
  text = tokenizer.decode([int(t) for t in kept if t != tokenizer.eot_token])
  print(f"    Supervised ({len(kept)} of {len(targets)} positions, "
        f"{share:.0f}%): {preview(text, sample_chars)}")


def check_batches(dataset, batches: int, batch_size: int,
                  max_length: int) -> list:
  """Run the real batch iterator and verify shape, dtype and throughput.

  Args:
    dataset: MixtureDataset to iterate
    batches: Number of batches to draw
    batch_size: Expected batch size
    max_length: Expected sequence length

  Returns:
    List of problems found
  """
  print("\n" + "=" * 70)
  print(f"Batch check ({batches} batches)")
  print("=" * 70)

  problems = []
  expected = (batch_size, max_length)
  iterator = iter(dataset)
  started = time.perf_counter()

  for step in range(batches):
    try:
      inputs, targets = next(iterator)
    except Exception as e:
      problems.append(f"batch {step} raised {type(e).__name__}: {e}")
      break

    # A changing shape would silently retrigger a jit compile every step.
    if inputs.shape != expected or targets.shape != expected:
      problems.append(
        f"batch {step} shape {inputs.shape}/{targets.shape}, expected {expected}")
    if inputs.dtype != np.int32:
      problems.append(f"batch {step} dtype {inputs.dtype}, expected int32")

  elapsed = time.perf_counter() - started
  drawn = dataset.batches_generated
  tokens = drawn * batch_size * max_length

  print(f"\n  Drew {drawn} batches in {elapsed:.1f}s")
  if elapsed > 0:
    print(f"  Throughput: {tokens / elapsed:,.0f} tokens/s "
          f"({elapsed / max(drawn, 1):.2f}s per batch)")
  print(f"  Shape: {expected}, dtype: int32")

  sequences = drawn * batch_size
  if sequences < 500:
    # Without this the drift column reads as a real mixture error rather than
    # the sampling noise it is at this many draws.
    print(f"\n  NOTE: {sequences} sequences is too few to judge the realized "
          f"mixture below; expect several points of drift. Use --batches 100+ "
          f"to see it converge.")

  restarted = [d['name'] for d in dataset.datasets if d['epoch'] > 0]
  if restarted:
    # Not an error, but at this sample size it means the source is tiny.
    print(f"\n  NOTE: already restarted (epoch > 0): {', '.join(restarted)}. "
          f"Expected only for small sources.")

  return problems


def main():
  parser = argparse.ArgumentParser(
    description="Smoke-test a mixture config before training on it",
    formatter_class=argparse.RawDescriptionHelpFormatter,
    epilog=__doc__.split("Usage:")[1])

  parser.add_argument('config', nargs='?', default='mixture_config_pretrain_v1.json',
                      help='Mixture config JSON (default: %(default)s)')
  parser.add_argument('--batches', type=int, default=5,
                      help='Batches to draw (default: %(default)s)')
  parser.add_argument('--batch-size', type=int, default=10,
                      help='Batch size (default: %(default)s)')
  parser.add_argument('--max-length', type=int, default=512,
                      help='Sequence length (default: %(default)s)')
  parser.add_argument('--sample-chars', type=int, default=300,
                      help='Characters of sample text per source '
                           '(default: %(default)s)')
  parser.add_argument('--seed', type=int, default=42,
                      help='Sampling seed (default: %(default)s)')
  parser.add_argument('--shuffle-buffer-size', type=int, default=100,
                      help='Shuffle buffer; smaller than training so the '
                           'check starts quickly (default: %(default)s)')
  parser.add_argument('--holdout', choices=HOLDOUT_MODES,
                      default=HOLDOUT_EXCLUDE,
                      help='Which side of the train/validation document split '
                           'to read; the default mirrors training. Use "only" '
                           'to inspect what the validation set is built from '
                           '(default: %(default)s)')
  parser.add_argument('--holdout-fraction', type=float,
                      default=DEFAULT_HOLDOUT_FRACTION,
                      help='Fraction of documents held out (default: %(default)s)')
  parser.add_argument('--holdout-seed', type=int, default=DEFAULT_HOLDOUT_SEED,
                      help='Seed selecting the held-out slice (default: %(default)s)')

  args = parser.parse_args()

  tokenizer = get_tokenizer()
  try:
    sft = is_sft_config(args.config)
  except Exception as e:
    print(f"\nFAILED to read config: {type(e).__name__}: {e}")
    return 1

  print(f"Config kind: {'instruction tuning (SFT)' if sft else 'pretraining'}")
  try:
    # Loading the config is itself a check: it validates every source's config
    # name against the hub before a byte of training data is streamed.
    if sft:
      dataset = get_sft_dataset(
        config_path=args.config,
        tokenizer=tokenizer,
        max_length=args.max_length,
        batch_size=args.batch_size,
        seed=args.seed,
        shuffle_buffer_size=args.shuffle_buffer_size,
        holdout=args.holdout,
        holdout_fraction=args.holdout_fraction,
        holdout_seed=args.holdout_seed,
      )
      # A config's own max_length wins over the flag, and the batch check
      # asserts against whatever the dataset actually pads to.
      args.max_length = dataset.max_length
    else:
      dataset = get_mixture_dataset(
        config_path=args.config,
        tokenizer=tokenizer,
        max_length=args.max_length,
        batch_size=args.batch_size,
        stride=args.max_length,
        seed=args.seed,
        shuffle_buffer_size=args.shuffle_buffer_size,
        holdout=args.holdout,
        holdout_fraction=args.holdout_fraction,
        holdout_seed=args.holdout_seed,
      )
  except Exception as e:
    print(f"\nFAILED to load mixture: {type(e).__name__}: {e}")
    return 1

  failed = check_each_source(dataset, tokenizer, args.sample_chars, sft=sft)
  problems = check_batches(dataset, args.batches, args.batch_size,
                           args.max_length)
  dataset.print_stats()

  print("=" * 70)
  if failed or problems:
    for name in failed:
      print(f"  FAIL  source '{name}' produced no data")
    for problem in problems:
      print(f"  FAIL  {problem}")
    print("=" * 70)
    return 1

  print(f"  OK  {len(dataset.datasets)} sources, {dataset.batches_generated} "
        f"batches, shapes and dtypes as expected.")
  print("      Read the sample text above: a valid config name can still be "
        "the wrong corpus.")
  print("=" * 70)
  return 0


if __name__ == "__main__":
  code = main()
  # Streaming datasets leave prefetch threads that can abort the interpreter
  # during finalization, which would replace this exit code with a crash and
  # make the tool useless in a script. Nothing here needs cleanup at this
  # point, so leave without running it.
  sys.stdout.flush()
  sys.stderr.flush()
  os._exit(code)
