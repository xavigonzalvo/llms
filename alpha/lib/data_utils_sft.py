"""Mixture-of-datasets utilities for instruction fine-tuning.

The pretraining mixture in data_utils_mixture treats a corpus as one long token
stream: documents are concatenated into a per-source buffer and sliced into
fixed windows. That is the wrong unit here. An instruction example is an atom --
it must not be split across sequences, it must not share a sequence with an
unrelated example, and only the assistant's half of it should contribute loss.

So this module mixes *examples* rather than token windows, and adds three
things the pretraining schema has no slot for:

  * a per-source template and field map, because SFT corpora disagree on what
    the fields are called ('output' vs 'response') and on their shape (a flat
    instruction/input/output triple vs a list of chat turns);
  * prompt masking, so the loss is computed over responses only;
  * a length policy, because an example that does not fit the context window
    has to be dropped or truncated rather than windowed.

Everything else -- weighted sampling, the hash-based holdout, exact
apportionment of the validation set -- is shared with the pretraining mixture.

The wire format is a JSON file; see mixture_config_instructions_v1.json.
"""

import json
import numpy as np
import jax.numpy as jnp
from pathlib import Path
from typing import Dict, List, Iterator, Tuple, Any, Optional
from datasets import load_dataset

from lib.data_utils_mixture import (
  DEFAULT_HOLDOUT_FRACTION, DEFAULT_HOLDOUT_SEED, HOLDOUT_ALL,
  HOLDOUT_EXCLUDE, HOLDOUT_ONLY, HOLDOUT_MODES, _allocate_sequences,
  check_config_name, is_holdout)


# Role markers. These are *not* tokenizer special tokens -- the GPT-2 encoding
# only knows '<|endoftext|>', so these encode as five ordinary tokens each.
# That is fine as long as training and inference use byte-identical strings,
# which is the entire reason they are defined here and imported by chat_jax
# rather than written out at each call site.
USER_MARK = "<|user|>"
ASSISTANT_MARK = "<|assistant|>"

# Loss-masking sentinel; model.compute_loss drops these from both the
# numerator and the denominator.
IGNORE_INDEX = -100

# How an example longer than max_length is handled.
OVERFLOW_DROP = 'drop'          # skip it entirely
OVERFLOW_TRUNCATE = 'truncate'  # keep the first max_length tokens
OVERFLOW_MODES = (OVERFLOW_DROP, OVERFLOW_TRUNCATE)

# Templates a source can declare.
TEMPLATE_ALPACA = 'alpaca'      # flat instruction / input / output triple
TEMPLATE_MESSAGES = 'messages'  # list of {role, content} chat turns
TEMPLATES = (TEMPLATE_ALPACA, TEMPLATE_MESSAGES)

# Required field-map keys per template. A source must name the column each of
# these reads from, so a corpus that calls its answer 'response' works without
# code changes.
_TEMPLATE_FIELDS = {
  TEMPLATE_ALPACA: ('instruction', 'output'),  # 'input' is optional
  TEMPLATE_MESSAGES: ('messages',),
}

# Consecutive examples a source may fail to yield anything usable for before
# we conclude it is misconfigured rather than merely picky. Length filtering
# and the holdout filter legitimately reject long runs of examples, so this is
# deliberately generous.
_MAX_REJECTED = 50_000

# Consecutive full passes over a source that yield no usable example before we
# conclude restarting it again would just spin. This is the guard that catches
# a small source, where every example can be rejected long before _MAX_REJECTED.
_MAX_EMPTY_PASSES = 2


def render_prompt(instruction: str, user_input: str = "") -> str:
  """Render the prompt half of a single-turn example.

  Ends with a newline after the assistant marker because that is what the
  model is trained to condition on: the response always begins on a fresh
  line. Inference must reproduce this byte for byte, so chat_jax builds its
  prompt through this function rather than formatting its own string.

  The instruction and input are joined with a single space only when there is
  an input to join -- 775 of the 1100 examples in data/instruction-data.json
  have an empty one, and unconditional joining left a trailing space before
  the newline that no inference-time prompt ever reproduced.

  Args:
    instruction: The instruction text
    user_input: Optional input or context the instruction operates on

  Returns:
    Prompt text, ending in ASSISTANT_MARK and a newline
  """
  user_turn = instruction.strip()
  extra = user_input.strip() if user_input else ""
  if extra:
    user_turn = f"{user_turn} {extra}"
  return f"{USER_MARK}\n{user_turn}\n{ASSISTANT_MARK}\n"


def render_chat(history: List[Dict[str, str]]) -> str:
  """Render a multi-turn conversation up to the point of the next response.

  Args:
    history: Turns as {'role': 'user'|'assistant', 'content': str}, ending
      with a user turn

  Returns:
    Prompt text, ending in ASSISTANT_MARK and a newline
  """
  parts = []
  for turn in history:
    mark = USER_MARK if turn['role'] == 'user' else ASSISTANT_MARK
    parts.append(f"{mark}\n{turn['content'].strip()}\n")
  return "".join(parts) + f"{ASSISTANT_MARK}\n"


def _segments_alpaca(example: Dict[str, Any],
                     fields: Dict[str, str]) -> List[Tuple[str, bool]]:
  """Split a flat instruction example into (text, is_response) segments.

  Args:
    example: Raw dataset row
    fields: Field map from template key to column name

  Returns:
    List of (text, is_response) segments, or [] if the example is unusable
  """
  instruction = example.get(fields['instruction']) or ""
  output = example.get(fields['output']) or ""
  user_input = example.get(fields['input']) or "" if 'input' in fields else ""

  if not instruction.strip() or not output.strip():
    return []
  return [
    (render_prompt(instruction, user_input), False),
    (output.strip(), True),
  ]


def _segments_messages(example: Dict[str, Any],
                       fields: Dict[str, str]) -> List[Tuple[str, bool]]:
  """Split a chat example into (text, is_response) segments.

  Every assistant turn is a response segment, so a five-turn conversation
  trains on all five answers rather than only the last -- the turns before it
  are context the model has to condition on either way, and masking them out
  would throw away most of the supervision the example carries.

  Args:
    example: Raw dataset row
    fields: Field map from template key to column name

  Returns:
    List of (text, is_response) segments, or [] if the example is unusable
  """
  turns = example.get(fields['messages']) or []
  segments = []
  for turn in turns:
    role, content = turn.get('role'), (turn.get('content') or "").strip()
    if not content:
      continue
    if role == 'user':
      segments.append((f"{USER_MARK}\n{content}\n", False))
    elif role == 'assistant':
      # The marker is part of the prompt: the model is asked to produce the
      # answer given that it is the assistant's turn, not to predict whose
      # turn it is.
      segments.append((f"{ASSISTANT_MARK}\n", False))
      segments.append((f"{content}\n", True))
    # Any other role (a system turn, say) is dropped rather than guessed at.

  # Without a response there is nothing to learn from, and a conversation that
  # ends on a user turn has a dangling prompt.
  if not any(is_response for _, is_response in segments):
    return []
  return segments


_SEGMENTERS = {
  TEMPLATE_ALPACA: _segments_alpaca,
  TEMPLATE_MESSAGES: _segments_messages,
}


def format_example(example: Dict[str, Any],
                   source: Dict[str, Any]) -> List[Tuple[str, bool]]:
  """Render a raw dataset row into (text, is_response) segments.

  Args:
    example: Raw dataset row
    source: Source config, supplying 'template' and 'fields'

  Returns:
    List of segments, or [] if the row carries no usable supervision
  """
  return _SEGMENTERS[source['template']](example, source['fields'])


def encode_segments(segments: List[Tuple[str, bool]], tokenizer,
                    mask_prompt: bool = True) -> Tuple[List[int], List[bool]]:
  """Tokenize segments into ids plus a per-token supervision mask.

  Segments are encoded separately and concatenated, which is only equivalent
  to encoding the joined string because every prompt segment ends on a newline
  and GPT-2's pre-tokenizer always breaks there. test_data_utils_sft asserts
  that equivalence rather than leaving it to trust.

  The end-of-text token is appended as a *supervised* token: stopping is the
  behaviour instruction tuning most needs to teach, and a model that never
  sees EOT as a target runs on past the end of its answer.

  Args:
    segments: (text, is_response) pairs
    tokenizer: Tokenizer to encode with
    mask_prompt: If True, only response tokens are supervised; if False,
      every token is (the pretraining objective, kept for comparison)

  Returns:
    Tuple of (token ids, supervised flags) of equal length
  """
  ids, supervised = [], []
  for text, is_response in segments:
    segment_ids = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
    ids.extend(segment_ids)
    supervised.extend([is_response or not mask_prompt] * len(segment_ids))
  ids.append(tokenizer.eot_token)
  supervised.append(True)
  return ids, supervised


class SFTMixtureConfig:
  """Configuration for a mixture of instruction-tuning datasets."""

  def __init__(self, config_path: str):
    """Load an SFT mixture configuration from a JSON file.

    Expected format:
    {
      "max_length": 512,
      "mask_prompt": true,
      "on_overflow": "drop",
      "sources": [
        {
          "name": "source_id",
          "dataset": "yahma/alpaca-cleaned",   # or "local"
          "path": "data/instruction-data.json", # local sources only
          "config_name": null,
          "split": "train",
          "template": "alpaca",
          "fields": {"instruction": "instruction",
                     "input": "input",
                     "output": "output"},
          "weight": 0.35
        }
      ]
    }

    Args:
      config_path: Path to the JSON config file

    Raises:
      FileNotFoundError: If the config file does not exist
      ValueError: If the config is empty or a source is malformed
    """
    config_path = Path(config_path)
    if not config_path.exists():
      raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, 'r') as f:
      config = json.load(f)

    self.path = config_path
    self.sources = config.get('sources', [])
    if not self.sources:
      raise ValueError("Config must contain at least one source")

    self.max_length = config.get('max_length')
    self.mask_prompt = config.get('mask_prompt', True)
    self.on_overflow = config.get('on_overflow', OVERFLOW_DROP)
    if self.on_overflow not in OVERFLOW_MODES:
      raise ValueError(
        f"'on_overflow' must be one of {OVERFLOW_MODES}, "
        f"got {self.on_overflow!r}")

    total_weight = sum(s.get('weight', 1.0) for s in self.sources)
    for source in self.sources:
      source['weight'] = source.get('weight', 1.0) / total_weight

    for i, source in enumerate(self.sources):
      self._validate_source(i, source)

    self._print_config()

  def _validate_source(self, index: int, source: Dict[str, Any]):
    """Check one source's shape and resolve its defaults.

    Args:
      index: Position in the source list, for error messages
      source: Source configuration dict, mutated in place

    Raises:
      ValueError: If a required field is missing or a template/field map is
        not one this module can render
    """
    for field in ('name', 'dataset', 'template'):
      if field not in source:
        raise ValueError(f"Source {index} missing required field: {field}")

    name, template = source['name'], source['template']
    if template not in TEMPLATES:
      raise ValueError(
        f"Source '{name}' sets template={template!r}; known templates are "
        f"{TEMPLATES}")

    fields = source.setdefault('fields', {})
    missing = [k for k in _TEMPLATE_FIELDS[template] if k not in fields]
    if missing:
      raise ValueError(
        f"Source '{name}' uses template '{template}' but its 'fields' map "
        f"does not name a column for {missing}. Corpora disagree on these "
        f"names, so the mapping is explicit rather than guessed.")

    source.setdefault('split', 'train')
    source.setdefault('config_name', None)

    if source['dataset'] == 'local':
      if 'path' not in source:
        raise ValueError(
          f"Source '{name}' has dataset='local' but no 'path' to a JSON file")
      # Resolved against the config file's directory, so a config is portable
      # with the tree rather than tied to a working directory.
      resolved = (self.path.parent / source['path']).resolve()
      if not resolved.exists():
        raise FileNotFoundError(
          f"Source '{name}' points at {resolved}, which does not exist")
      source['resolved_path'] = str(resolved)

    check_config_name(source)

  def _print_config(self):
    """Print the mixture configuration."""
    print("\n" + "=" * 60)
    print("SFT Mixture Configuration")
    print("=" * 60)
    print(f"  mask_prompt: {self.mask_prompt}   "
          f"on_overflow: {self.on_overflow}")
    for source in self.sources:
      print(f"\n  {source['name']}:")
      print(f"    Dataset: {source['dataset']}")
      if source['dataset'] == 'local':
        print(f"    Path: {source['resolved_path']}")
      if source['config_name'] is not None:
        print(f"    Config: {source['config_name']} "
              f"[{source['config_status']}]")
      print(f"    Split: {source['split']}")
      print(f"    Template: {source['template']} "
            f"({', '.join(f'{k}<-{v}' for k, v in source['fields'].items())})")
      print(f"    Weight: {source['weight']:.4f} "
            f"({source['weight'] * 100:.1f}%)")
    print("\n" + "=" * 60 + "\n")

  def get_weights(self) -> List[float]:
    """Get normalized weights for all sources."""
    return [s['weight'] for s in self.sources]


class SFTMixtureDataset:
  """Samples instruction examples from multiple sources by weight.

  One example fills one sequence. Sequences are right-padded to a single fixed
  length so every batch has the same shape and the jitted train step is traced
  once, instead of once per distinct batch length.
  """

  def __init__(
      self,
      config: SFTMixtureConfig,
      tokenizer,
      max_length: int,
      batch_size: int,
      seed: int = 42,
      shuffle_buffer_size: int = 10_000,
      holdout: str = HOLDOUT_ALL,
      holdout_fraction: float = DEFAULT_HOLDOUT_FRACTION,
      holdout_seed: int = DEFAULT_HOLDOUT_SEED
  ):
    """Initialize the SFT mixture.

    Args:
      config: SFTMixtureConfig object
      tokenizer: Tokenizer for encoding text
      max_length: Sequence length every batch is padded to; examples longer
        than this are dropped or truncated per the config's 'on_overflow'.
        The config's own 'max_length' wins when it sets one, because it also
        decides which examples overflow and is therefore part of what the run
        trained on rather than a runtime knob.
      batch_size: Sequences per batch
      seed: Random seed for source sampling and per-source shuffling
      shuffle_buffer_size: Examples held in each streaming source's shuffle
        buffer; 0 reads shards in on-disk order
      holdout: One of HOLDOUT_ALL, HOLDOUT_EXCLUDE (training) or HOLDOUT_ONLY
        (validation). Two datasets over the same config with EXCLUDE and ONLY
        are disjoint by construction, provided the fraction and seed match.
      holdout_fraction: Share of examples in the held-out slice, in [0, 1)
      holdout_seed: Seed selecting which examples are held out

    Raises:
      ValueError: If holdout or holdout_fraction is out of range
    """
    if holdout not in HOLDOUT_MODES:
      raise ValueError(
        f"holdout must be one of {HOLDOUT_MODES}, got {holdout!r}")
    if not 0.0 <= holdout_fraction < 1.0:
      raise ValueError(
        f"holdout_fraction must be in [0, 1), got {holdout_fraction}")
    if holdout == HOLDOUT_ONLY and holdout_fraction <= 0.0:
      raise ValueError(
        f"holdout={HOLDOUT_ONLY!r} needs a non-zero holdout_fraction, "
        f"otherwise no example is ever held out")

    self.config = config
    self.tokenizer = tokenizer
    self.max_length = config.max_length or max_length
    if config.max_length and config.max_length != max_length:
      # Silently ignoring --max-length would be worse than the override: the
      # first thing anyone tries when a run is too slow is shortening the
      # sequence, and they would see no effect and no explanation.
      print(f"  NOTE: padding to max_length={config.max_length} from "
            f"{config.path.name}, which overrides the requested "
            f"{max_length}. Edit the config to change it.")
    self.batch_size = batch_size
    self.seed = seed
    self.shuffle_buffer_size = shuffle_buffer_size
    self.holdout = holdout
    self.holdout_fraction = holdout_fraction
    self.holdout_seed = holdout_seed
    self.weights = config.get_weights()
    self.rng = np.random.RandomState(seed)
    self.batches_generated = 0

    self.datasets = []
    print("Loading SFT mixture sources...")
    for i, source in enumerate(config.sources):
      print(f"  Loading {source['name']}...")
      self.datasets.append({
        'name': source['name'],
        'source': source,
        'dataset': self._load_dataset(source, seed=seed + i),
        'iterator': None,
        'epoch': 0,
        'examples_used': 0,
        'examples_skipped': 0,   # dropped by the holdout filter
        'examples_dropped': 0,   # too long, or carrying no response
        'prompt_tokens': 0,
        'response_tokens': 0,
      })

    if holdout != HOLDOUT_ALL:
      print(f"Holdout: {holdout} ({holdout_fraction * 100:.2f}% of examples, "
            f"seed {holdout_seed})")
    print(f"Loaded {len(self.datasets)} sources, "
          f"padding to {self.max_length} tokens\n")

  def _load_dataset(self, source: Dict[str, Any], seed: int):
    """Open one source.

    Args:
      source: Source configuration dict
      seed: Shuffle seed for this source

    Returns:
      A streaming HuggingFace dataset, or a list of rows for a local file
    """
    if source['dataset'] == 'local':
      with open(source['resolved_path'], 'r', encoding='utf-8') as f:
        rows = json.load(f)
      print(f"    {len(rows):,} examples from {source['resolved_path']}")
      # A local file is small enough to shuffle outright; doing it here rather
      # than at batch time keeps the epoch boundary meaningful.
      if self.shuffle_buffer_size > 0:
        np.random.RandomState(seed).shuffle(rows)
      return rows

    ds = load_dataset(source['dataset'], name=source['config_name'],
                      split=source['split'], streaming=True)
    if self.shuffle_buffer_size > 0:
      ds = ds.shuffle(seed=seed, buffer_size=self.shuffle_buffer_size)
    return ds

  def _restart_iterator(self, info: Dict):
    """Restart an exhausted source with a fresh shuffle order.

    Args:
      info: Per-source bookkeeping dict, mutated in place
    """
    info['epoch'] += 1
    dataset = info['dataset']
    if hasattr(dataset, 'set_epoch'):
      dataset.set_epoch(info['epoch'])
    info['iterator'] = iter(dataset)

  def _skip_example(self, text: str) -> bool:
    """Report whether the holdout filter drops this example.

    Keyed on the rendered text rather than on stream position, so the split
    survives shuffling, restarts and separate processes -- see
    data_utils_mixture.holdout_bucket.

    Args:
      text: Rendered example text

    Returns:
      True if the example belongs to the other side of the split
    """
    if self.holdout == HOLDOUT_ALL:
      return False
    held_out = is_holdout(text, self.holdout_seed, self.holdout_fraction)
    return held_out if self.holdout == HOLDOUT_EXCLUDE else not held_out

  def _get_sequence_from_source(
      self, source_idx: int) -> Tuple[np.ndarray, np.ndarray]:
    """Draw one padded, masked training sequence from a source.

    Args:
      source_idx: Index of the source to draw from

    Returns:
      Tuple of (inputs, targets), each of length max_length. Targets are
      IGNORE_INDEX wherever the token is prompt or padding.

    Raises:
      RuntimeError: If the source yields nothing usable for _MAX_REJECTED
        consecutive examples, which means it is misconfigured rather than
        merely picky
    """
    info = self.datasets[source_idx]
    if info['iterator'] is None:
      info['iterator'] = iter(info['dataset'])

    source = info['source']
    rejected = 0
    empty_passes = 0

    while True:
      try:
        example = next(info['iterator'])
      except StopIteration:
        # A whole pass that produced nothing means restarting cannot help --
        # the split is empty, or every example is unusable. Without this a
        # source with no rows would restart forever at zero throughput.
        empty_passes += 1
        if empty_passes > _MAX_EMPTY_PASSES:
          raise RuntimeError(
            f"SFT source '{info['name']}' completed {empty_passes} "
            f"consecutive passes without yielding a usable example, so it "
            f"cannot produce data. Check that split '{source['split']}' of "
            f"'{source['dataset']}' is non-empty, that its 'fields' map "
            f"names real columns, and that max_length "
            f"({self.max_length}) is not shorter than every example."
          ) from None
        print(f"  Restarting {info['name']} (epoch {info['epoch'] + 1})")
        self._restart_iterator(info)
        continue

      segments = format_example(example, source)
      if not segments:
        info['examples_dropped'] += 1
        rejected += 1
      else:
        text = "".join(part for part, _ in segments)
        if self._skip_example(text):
          info['examples_skipped'] += 1
          rejected += 1
        else:
          ids, supervised = encode_segments(
            segments, self.tokenizer, mask_prompt=self.config.mask_prompt)

          # Inputs and targets are the usual shift-by-one, so a sequence of n
          # tokens yields n-1 positions and needs max_length + 1 to fill a
          # full window.
          if len(ids) > self.max_length + 1:
            if self.config.on_overflow == OVERFLOW_DROP:
              info['examples_dropped'] += 1
              rejected += 1
              if rejected >= _MAX_REJECTED:
                break
              continue
            ids = ids[:self.max_length + 1]
            supervised = supervised[:self.max_length + 1]

          info['examples_used'] += 1
          info['response_tokens'] += sum(supervised)
          info['prompt_tokens'] += len(supervised) - sum(supervised)
          return self._pad(ids, supervised)

      if rejected >= _MAX_REJECTED:
        break

    raise RuntimeError(
      f"SFT source '{info['name']}' rejected {rejected:,} consecutive "
      f"examples (holdout={self.holdout!r}, on_overflow="
      f"{self.config.on_overflow!r}, max_length={self.max_length}), so it "
      f"cannot produce data. Check the 'fields' map for this source against "
      f"the columns the dataset actually publishes, and check that "
      f"max_length is not shorter than every example.")

  def _pad(self, ids: List[int],
           supervised: List[bool]) -> Tuple[np.ndarray, np.ndarray]:
    """Shift, pad to max_length and apply the supervision mask.

    Padding runs to a fixed length rather than to the longest example in the
    batch, so every batch has the same shape and the jitted train step is
    traced once. Padding positions never reach the loss, so their input value
    only has to be a valid token id.

    Args:
      ids: Token ids for one example, EOT-terminated
      supervised: Per-token supervision flags, same length as ids

    Returns:
      Tuple of (inputs, targets) as int32 arrays of length max_length
    """
    inputs = np.full(self.max_length, self.tokenizer.eot_token, dtype=np.int32)
    targets = np.full(self.max_length, IGNORE_INDEX, dtype=np.int32)

    n = min(len(ids) - 1, self.max_length)
    inputs[:n] = ids[:n]
    # supervised[i + 1] is the flag for the token being *predicted* at
    # position i, which is the one the loss is taken over.
    target_ids = np.asarray(ids[1:n + 1], dtype=np.int32)
    target_flags = np.asarray(supervised[1:n + 1], dtype=bool)
    targets[:n] = np.where(target_flags, target_ids, IGNORE_INDEX)
    return inputs, targets

  def _get_batch(self) -> Dict[str, np.ndarray]:
    """Draw one batch, sampling a source independently per sequence.

    Returns:
      Dict with 'inputs' and 'targets' arrays of shape
      (batch_size, max_length)
    """
    batch_inputs, batch_targets = [], []
    for _ in range(self.batch_size):
      source_idx = self.rng.choice(len(self.datasets), p=self.weights)
      inputs, targets = self._get_sequence_from_source(source_idx)
      batch_inputs.append(inputs)
      batch_targets.append(targets)
    self.batches_generated += 1
    return {
      "inputs": np.stack(batch_inputs),
      "targets": np.stack(batch_targets),
    }

  def __iter__(self) -> Iterator[Tuple[jnp.ndarray, jnp.ndarray]]:
    """Iterate over fixed-shape batches indefinitely.

    Yields:
      Tuple of (inputs, targets) as JAX arrays
    """
    while True:
      batch = self._get_batch()
      yield jnp.array(batch["inputs"]), jnp.array(batch["targets"])

  # Keys get_stats() reports that map straight back onto a counter, so a
  # previous run's statistics can be loaded back in. 'sequences_generated',
  # 'trained_tokens' and 'tokens_read' are derived from these and so are not
  # listed here.
  _STATS_TO_COUNTER = {
    'examples_used': 'examples_used',
    'examples_skipped': 'examples_skipped',
    'examples_dropped': 'examples_dropped',
    'prompt_tokens': 'prompt_tokens',
    'response_tokens': 'response_tokens',
    'epoch': 'epoch',
  }

  def seed_stats(self, sources: Dict[str, Any], batches: int = 0):
    """Continue the usage counters from a previous run's statistics.

    See MixtureDataset.seed_stats: a resumed run rebuilds the mixture, so
    without this its tallies restart at zero mid-run. Sources that are no
    longer in the config are ignored.

    Args:
      sources: Per-source statistics as returned by get_stats().
      batches: Batches the earlier run generated.
    """
    for info in self.datasets:
      prior = sources.get(info['name'])
      if not isinstance(prior, dict):
        continue
      for stat_key, counter in self._STATS_TO_COUNTER.items():
        value = prior.get(stat_key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
          info[counter] = int(value)
    self.batches_generated = int(batches)

  def get_stats(self) -> Dict[str, Any]:
    """Get per-source usage statistics.

    Shaped to match MixtureDataset.get_stats() closely enough that
    stats_logger and stats_viewer read it unchanged, with the token counts
    split into the half that is supervised and the half that is not --
    'trained_tokens' here means tokens that actually reached the loss, not
    tokens that passed through the model.

    Returns:
      Dict mapping source name to its statistics
    """
    total = sum(d['examples_used'] for d in self.datasets)
    stats = {}
    for i, info in enumerate(self.datasets):
      used = info['examples_used']
      stats[info['name']] = {
        'examples_used': used,
        'examples_skipped': info['examples_skipped'],
        'examples_dropped': info['examples_dropped'],
        'sequences_generated': used,
        'prompt_tokens': info['prompt_tokens'],
        'response_tokens': info['response_tokens'],
        'trained_tokens': info['response_tokens'],
        'tokens_read': info['prompt_tokens'] + info['response_tokens'],
        'actual_weight': (used / total) if total else 0.0,
        'target_weight': self.weights[i],
        'epoch': info['epoch'],
      }
    return stats

  def print_stats(self):
    """Print per-source usage statistics."""
    stats = self.get_stats()
    print("\n" + "=" * 60)
    print("SFT Mixture Statistics")
    print("=" * 60)
    for name, s in stats.items():
      actual, target = s['actual_weight'] * 100, s['target_weight'] * 100
      print(f"\n  {name}:")
      print(f"    Mixture:        {actual:5.1f}% actual vs {target:5.1f}% "
            f"target ({actual - target:+.1f} pts)")
      print(f"    Examples used:  {s['examples_used']:,} "
            f"(epoch {s['epoch']})")
      if s['examples_skipped']:
        print(f"    Held out:       {s['examples_skipped']:,}")
      if s['examples_dropped']:
        print(f"    Dropped:        {s['examples_dropped']:,} "
              f"(too long, or no response)")
      print(f"    Supervised:     {s['response_tokens']:,} of "
            f"{s['tokens_read']:,} tokens "
            f"({100 * s['response_tokens'] / max(s['tokens_read'], 1):.0f}%)")
    print(f"\n  Total:")
    print(f"    Batches:        {self.batches_generated:,}")
    print(f"    Examples:       "
          f"{sum(s['examples_used'] for s in stats.values()):,}")
    print(f"    Loss tokens:    "
          f"{sum(s['response_tokens'] for s in stats.values()):,}")
    print("\n" + "=" * 60 + "\n")


def get_sft_dataset(
    config_path: str,
    tokenizer,
    max_length: int,
    batch_size: int,
    seed: int = 42,
    shuffle_buffer_size: int = 10_000,
    holdout: str = HOLDOUT_EXCLUDE,
    holdout_fraction: float = DEFAULT_HOLDOUT_FRACTION,
    holdout_seed: int = DEFAULT_HOLDOUT_SEED
) -> SFTMixtureDataset:
  """Create an SFT mixture dataset from a config file.

  Args:
    config_path: Path to the SFT mixture JSON config
    tokenizer: Tokenizer for encoding text
    max_length: Sequence length to pad to, unless the config overrides it
    batch_size: Sequences per batch
    seed: Random seed for sampling and shuffling
    shuffle_buffer_size: Examples per streaming shuffle buffer; 0 disables
    holdout: Holdout mode; see SFTMixtureDataset
    holdout_fraction: Share of examples in the held-out slice
    holdout_seed: Seed selecting the held-out slice

  Returns:
    SFTMixtureDataset iterator
  """
  return SFTMixtureDataset(
    config=SFTMixtureConfig(config_path),
    tokenizer=tokenizer,
    max_length=max_length,
    batch_size=batch_size,
    seed=seed,
    shuffle_buffer_size=shuffle_buffer_size,
    holdout=holdout,
    holdout_fraction=holdout_fraction,
    holdout_seed=holdout_seed)


def get_sft_holdout_batches(
    config_path: str,
    tokenizer,
    max_length: int,
    batch_size: int,
    num_batches: int,
    holdout_fraction: float = DEFAULT_HOLDOUT_FRACTION,
    holdout_seed: int = DEFAULT_HOLDOUT_SEED,
    seed: int = 42
) -> List[Tuple[jnp.ndarray, jnp.ndarray]]:
  """Build a fixed validation set from the mixture's held-out examples.

  The counterpart to a training mixture built with HOLDOUT_EXCLUDE over the
  same config, fraction and seed: no example here is ever trained on. This
  replaces the old index-arithmetic split in data_utils.get_dataset, whose
  "validation" set was a subset of its own training set.

  Sources are apportioned by weight rather than sampled, so the validation
  mixture matches the training mixture exactly instead of drifting.

  Args:
    config_path: Path to the same config the run trains on
    tokenizer: Tokenizer for encoding text
    max_length: Sequence length to pad to
    batch_size: Sequences per batch
    num_batches: Number of validation batches to materialize
    holdout_fraction: Share of examples held out; must match training
    holdout_seed: Seed selecting the held-out slice; must match training
    seed: Seed for interleaving sources across batches

  Returns:
    List of (inputs, targets) batches as JAX arrays

  Raises:
    ValueError: If num_batches or batch_size is not positive
  """
  if num_batches <= 0 or batch_size <= 0:
    raise ValueError(
      f"num_batches and batch_size must be positive, got "
      f"{num_batches} and {batch_size}")

  config = SFTMixtureConfig(config_path)
  dataset = SFTMixtureDataset(
    config=config,
    tokenizer=tokenizer,
    max_length=max_length,
    batch_size=batch_size,
    seed=seed,
    # Reading in on-disk order makes the set reproducible across runs and
    # skips the shuffle buffer fill, which would dominate a set this small.
    shuffle_buffer_size=0,
    holdout=HOLDOUT_ONLY,
    holdout_fraction=holdout_fraction,
    holdout_seed=holdout_seed)

  total = num_batches * batch_size
  counts = _allocate_sequences(dataset.weights, total)

  print(f"Building held-out SFT validation set: {num_batches} batches "
        f"({total} examples)")
  for source, count in zip(config.sources, counts):
    print(f"  {source['name']}: {count} examples "
          f"({source['weight'] * 100:.1f}%)")

  slots = np.repeat(np.arange(len(counts)), counts)
  np.random.RandomState(seed).shuffle(slots)

  inputs, targets = [], []
  for source_idx in slots:
    seq_inputs, seq_targets = dataset._get_sequence_from_source(int(source_idx))
    inputs.append(seq_inputs)
    targets.append(seq_targets)

  return [
    (jnp.array(np.stack(inputs[i:i + batch_size])),
     jnp.array(np.stack(targets[i:i + batch_size])))
    for i in range(0, total, batch_size)
  ]
