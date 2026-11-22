"""Mixture-of-datasets utilities for training with multiple data sources.

This module provides functionality to train on multiple datasets simultaneously,
sampling from each source according to specified weights. This is the approach
used in large-scale language model training (e.g., GPT-3, PaLM).
"""

import hashlib
import json
import numpy as np
import jax.numpy as jnp
from pathlib import Path
from typing import Dict, List, Iterator, Tuple, Any, Optional
from datasets import load_dataset, get_dataset_config_names


# Configs whose presence means the dataset can be loaded without naming one.
_UNNAMED_CONFIGS = frozenset({"default"})

# How a mixture treats the held-out slice of its own documents.
HOLDOUT_ALL = 'all'          # no split: every document is used
HOLDOUT_EXCLUDE = 'exclude'  # training: everything except the held-out slice
HOLDOUT_ONLY = 'only'        # validation: the held-out slice only
HOLDOUT_MODES = (HOLDOUT_ALL, HOLDOUT_EXCLUDE, HOLDOUT_ONLY)

# Defaults shared by the training and validation halves of a run. They have to
# match for the two to be complementary, so they live here rather than being
# repeated at each call site.
DEFAULT_HOLDOUT_FRACTION = 0.01
DEFAULT_HOLDOUT_SEED = 20240

# Documents are assigned to one of this many buckets, and the lowest
# fraction * _HOLDOUT_BUCKETS of them form the held-out slice.
_HOLDOUT_BUCKETS = 10_000


def holdout_bucket(text: str, seed: int) -> int:
  """Map a document to a stable bucket in [0, _HOLDOUT_BUCKETS).

  Keyed on the document text rather than on its position in the stream, which
  is what makes the split survive shuffling, shard reordering, restarts and
  separate processes: the training and validation iterators are two different
  passes over the same corpus and must agree on which documents belong to
  which side. Python's built-in hash() is salted per process and would give a
  different split on every run.

  Args:
    text: Document text
    seed: Split seed; changing it draws a different held-out slice

  Returns:
    Bucket index for this document
  """
  digest = hashlib.blake2b(
    text.encode('utf-8'),
    digest_size=8,
    salt=(seed % 2**64).to_bytes(8, 'little')).digest()
  return int.from_bytes(digest, 'little') % _HOLDOUT_BUCKETS


def is_holdout(text: str, seed: int, fraction: float) -> bool:
  """Report whether a document falls in the held-out slice.

  Args:
    text: Document text
    seed: Split seed
    fraction: Share of documents to hold out, in [0, 1)

  Returns:
    True if this document is held out from training
  """
  return holdout_bucket(text, seed) < fraction * _HOLDOUT_BUCKETS


def _summarize(names: List[str], like: Optional[str] = None,
               limit: int = 12) -> str:
  """Render a config list for an error message, long lists truncated.

  Args:
    names: Available config names
    like: If given, configs sharing its leading token are listed first, so a
      mistyped snapshot appears next to the snapshots it was meant to be
    limit: Maximum number of names to show

  Returns:
    Comma-separated names, with a count of whatever was elided
  """
  ordered = sorted(names)
  if like:
    stem = like.split("-")[0].split(".")[0]
    ordered.sort(key=lambda n: not n.startswith(stem))
  shown = ordered[:limit]
  elided = len(ordered) - len(shown)
  return ", ".join(shown) + (f", ... (+{elided} more)" if elided else "")


def check_config_name(source: Dict[str, Any]):
  """Verify a source names a hub config whenever the dataset has several.

  Runs before any data is streamed, so a missing or mistyped config fails in
  the first second of a run rather than after the datasets are opened. The
  hub is only consulted for the list of names; nothing is downloaded.

  Shared with the instruction-tuning mixture in data_utils_sft, which has a
  different notion of a source but the same hub-config ambiguity.

  Args:
    source: Source configuration dict, mutated to record the check outcome

  Raises:
    ValueError: If the dataset publishes several configs and the source
      either names none or names one that does not exist
  """
  dataset, requested = source['dataset'], source['config_name']

  if dataset == "local":
    source['config_status'] = 'not applicable'
    return

  try:
    available = get_dataset_config_names(dataset)
  except Exception as e:
    # No network, a private dataset, a hub outage. This is a check, not the
    # load itself, so it must not be the thing that stops a run: an explicit
    # config still reaches load_dataset, which reports its own errors.
    source['config_status'] = f"unverified ({type(e).__name__})"
    print(f"  WARNING: could not list configs for '{dataset}' "
          f"({type(e).__name__}: {e}). Proceeding with "
          f"config_name={requested!r} unverified.")
    return

  ambiguous = [c for c in available if c not in _UNNAMED_CONFIGS]

  if requested is None:
    if len(ambiguous) > 1:
      raise ValueError(
        f"Source '{source['name']}' must set 'config_name': dataset "
        f"'{dataset}' publishes {len(available)} configs, so naming only "
        f"the dataset does not say what would be trained on. Available: "
        f"{_summarize(available)}")
    source['config_status'] = 'single-config dataset'
    return

  if requested not in available:
    raise ValueError(
      f"Source '{source['name']}' sets config_name='{requested}', which "
      f"'{dataset}' does not publish. Available: "
      f"{_summarize(available, like=requested)}")

  source['config_status'] = f"verified against {len(available)} on the hub"


class MixtureDatasetConfig:
  """Configuration for a mixture of datasets."""

  def __init__(self, config_path: str):
    """Load mixture configuration from JSON file.

    Expected JSON format:
    {
      "sources": [
        {
          "name": "source_id",
          "dataset": "huggingface/dataset-name",
          "split": "train",
          "text_field": "text",
          "weight": 0.5,
          "config_name": "CC-MAIN-2024-10"
        },
        ...
      ]
    }

    'config_name' names the hub config (a Wikipedia dump, a FineWeb snapshot)
    to stream. It is required for any dataset that publishes more than one,
    because those datasets are not one corpus: 'wikimedia/wikipedia' alone is
    ambiguous between hundreds of per-language dumps. Requiring it keeps this
    file a complete description of what a run trained on.

    Args:
      config_path: Path to JSON config file
    """
    config_path = Path(config_path)
    if not config_path.exists():
      raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, 'r') as f:
      config = json.load(f)

    self.sources = config.get('sources', [])

    if not self.sources:
      raise ValueError("Config must contain at least one source")

    # Normalize weights to sum to 1.0
    total_weight = sum(s.get('weight', 1.0) for s in self.sources)
    for source in self.sources:
      source['weight'] = source.get('weight', 1.0) / total_weight

    # Validate required fields
    for i, source in enumerate(self.sources):
      required = ['name', 'dataset', 'split']
      for field in required:
        if field not in source:
          raise ValueError(f"Source {i} missing required field: {field}")
      # Set default text_field if not provided
      if 'text_field' not in source:
        source['text_field'] = 'text'
      source.setdefault('config_name', None)
      self._check_config_name(source)

    self._print_config()

  def _check_config_name(self, source: Dict[str, Any]):
    """Verify a source names a hub config whenever the dataset has several.

    Thin wrapper over the module-level check, kept as a method because that is
    how this class has always exposed it.

    Args:
      source: Source configuration dict, mutated to record the check outcome
    """
    check_config_name(source)

  def _print_config(self):
    """Print the mixture configuration."""
    print("\n" + "="*60)
    print("Mixture Dataset Configuration")
    print("="*60)
    for source in self.sources:
      print(f"\n  {source['name']}:")
      print(f"    Dataset: {source['dataset']}")
      if source['config_name'] is not None:
        print(f"    Config: {source['config_name']} "
              f"[{source['config_status']}]")
      print(f"    Split: {source['split']}")
      print(f"    Text field: {source['text_field']}")
      print(f"    Weight: {source['weight']:.4f} ({source['weight']*100:.1f}%)")
    print("\n" + "="*60 + "\n")

  def get_weights(self) -> List[float]:
    """Get normalized weights for all sources."""
    return [s['weight'] for s in self.sources]


class MixtureDataset:
  """Dataset that samples from multiple sources according to weights."""

  # A source that completes this many consecutive passes without producing a
  # single usable token is dead; restarting it again would just spin.
  MAX_EMPTY_PASSES = 2

  # Consecutive unusable documents within one pass before we conclude the
  # source is misconfigured (almost always a wrong text_field).
  MAX_EMPTY_DOCS = 10_000

  # Consecutive documents skipped by the holdout filter before we conclude the
  # filter can never match. At the smallest sensible fraction this many misses
  # in a row is astronomically unlikely, so hitting it means the source cannot
  # produce data for this side of the split (see _get_sequence_from_source).
  MAX_SKIPPED_DOCS = 50_000

  def __init__(
      self,
      config: MixtureDatasetConfig,
      tokenizer,
      max_length: int,
      batch_size: int,
      stride: int,
      seed: int = 42,
      shuffle_buffer_size: int = 10_000,
      holdout: str = HOLDOUT_ALL,
      holdout_fraction: float = DEFAULT_HOLDOUT_FRACTION,
      holdout_seed: int = DEFAULT_HOLDOUT_SEED
  ):
    """Initialize mixture dataset.

    Args:
      config: MixtureDatasetConfig object
      tokenizer: Tokenizer for encoding text
      max_length: Maximum sequence length
      batch_size: Batch size
      stride: Stride for sliding window
      seed: Random seed for sampling and for shuffling each source
      shuffle_buffer_size: Number of documents held in each source's shuffle
        buffer. Larger values decorrelate the stream better but hold more
        documents in memory. Set to 0 to disable shuffling and read shards in
        their on-disk order.
      holdout: One of HOLDOUT_ALL (use every document), HOLDOUT_EXCLUDE (drop
        the held-out slice, for training) or HOLDOUT_ONLY (keep only the
        held-out slice, for validation). Two datasets built over the same
        config with EXCLUDE and ONLY are disjoint by construction, provided
        holdout_fraction and holdout_seed match.
      holdout_fraction: Share of documents in the held-out slice, in [0, 1)
      holdout_seed: Seed selecting which documents are held out

    Raises:
      ValueError: If holdout is not a known mode, if holdout_fraction is
        outside [0, 1), or if HOLDOUT_ONLY is asked for a zero-sized slice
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
        f"otherwise no document is ever held out")

    self.config = config
    self.tokenizer = tokenizer
    self.holdout = holdout
    self.holdout_fraction = holdout_fraction
    self.holdout_seed = holdout_seed
    # Appended after every document so sequences carry a boundary signal.
    self.eot_id = tokenizer.encode(
      "<|endoftext|>", allowed_special={"<|endoftext|>"})[0]
    self.max_length = max_length
    self.batch_size = batch_size
    self.stride = stride
    self.seed = seed
    self.shuffle_buffer_size = shuffle_buffer_size
    self.rng = np.random.RandomState(seed)

    # Load all streaming datasets
    self.datasets = []
    self.weights = config.get_weights()
    self.batches_generated = 0  # Batches are mixed, so this is not per-source

    print("Loading mixture datasets...")
    for i, source in enumerate(config.sources):
      print(f"  Loading {source['name']}...")
      # Offset the seed per source so sources do not shuffle in lockstep.
      ds = self._load_dataset(source, seed=seed + i)
      self.datasets.append({
        'name': source['name'],
        'dataset': ds,
        'text_field': source['text_field'],
        'iterator': None,  # Will be initialized on first use
        'epoch': 0,
        'token_buffer': [],
        'docs_processed': 0,
        'docs_skipped': 0,
        'tokens_processed': 0,
        'sequences_generated': 0,
      })

    if holdout != HOLDOUT_ALL:
      print(f"Holdout: {holdout} "
            f"({holdout_fraction * 100:.2f}% of documents, "
            f"seed {holdout_seed})")
    print(f"Loaded {len(self.datasets)} datasets\n")

  def _skip_document(self, text: str) -> bool:
    """Report whether the holdout filter drops this document.

    Args:
      text: Document text

    Returns:
      True if the document belongs to the other side of the split
    """
    if self.holdout == HOLDOUT_ALL:
      return False
    held_out = is_holdout(text, self.holdout_seed, self.holdout_fraction)
    return held_out if self.holdout == HOLDOUT_EXCLUDE else not held_out

  def _load_dataset(self, source: Dict[str, Any], seed: int):
    """Load a single dataset source.

    Args:
      source: Source configuration dict
      seed: Shuffle seed for this source

    Returns:
      HuggingFace dataset (streaming, shuffled) or local file iterator
    """
    dataset_name = source['dataset']
    split = source['split']

    # Handle local files
    if dataset_name == "local":
      # Return a simple iterator that yields the local file text repeatedly
      import os
      current_dir = os.path.dirname(os.path.abspath(__file__))
      data_path = os.path.join(current_dir, '../data/the-verdict.txt')

      def local_file_generator():
        while True:  # Infinite loop for training
          with open(data_path, 'r', encoding='utf-8') as f:
            text = f.read()
            # Split into documents (by double newline or other delimiter)
            # For simplicity, treat whole file as one document
            yield {source['text_field']: text}

      return local_file_generator()

    # config_name was validated against the hub when the config was loaded, so
    # no dataset needs special-casing here. It is None only for datasets that
    # publish a single config, which is what load_dataset expects in that case.
    ds = load_dataset(dataset_name, name=source['config_name'], split=split,
                      streaming=True)

    # Streaming datasets yield documents in fixed shard order, so without this
    # every run (and every iterator restart) replays the exact same prefix.
    # shuffle() also shuffles the shard order itself, not just the buffer.
    if self.shuffle_buffer_size > 0:
      ds = ds.shuffle(seed=seed, buffer_size=self.shuffle_buffer_size)

    return ds

  def _initialize_iterator(self, dataset_info: Dict):
    """Initialize or reset an iterator for a dataset."""
    if dataset_info['iterator'] is None:
      dataset_info['iterator'] = iter(dataset_info['dataset'])

  def _restart_iterator(self, dataset_info: Dict):
    """Restart an exhausted iterator with a fresh shuffle order.

    A shuffled streaming dataset reuses its seed on every pass, so a plain
    iter() would replay the previous epoch verbatim. set_epoch() reseeds the
    shuffle (and the shard order) per pass. Local generators do not have it.
    """
    dataset_info['epoch'] += 1
    dataset = dataset_info['dataset']
    if hasattr(dataset, 'set_epoch'):
      dataset.set_epoch(dataset_info['epoch'])
    dataset_info['iterator'] = iter(dataset)

  def _get_sequence_from_source(self, source_idx: int) -> Tuple[np.ndarray, np.ndarray]:
    """Get a single sequence from the specified source.

    Args:
      source_idx: Index of the source to sample from

    Returns:
      Tuple of (inputs, targets) as numpy arrays

    Raises:
      RuntimeError: If the source can no longer produce usable tokens. Failing
        here is deliberate: the alternative is looping at zero throughput with
        no indication that anything is wrong.
    """
    dataset_info = self.datasets[source_idx]
    self._initialize_iterator(dataset_info)

    name = dataset_info['name']
    text_field = dataset_info['text_field']
    token_buffer = dataset_info['token_buffer']

    # These counters guard against looping forever on a source that yields
    # nothing usable. Each resets as soon as a document contributes tokens.
    empty_docs = 0    # consecutive unusable documents
    empty_passes = 0  # consecutive full passes that added no tokens
    skipped_docs = 0  # consecutive documents dropped by the holdout filter

    # Fill buffer until we have enough tokens for a sequence
    while len(token_buffer) < self.max_length + 1:
      try:
        example = next(dataset_info['iterator'])
        # The field may be missing or explicitly null, so the get() default is
        # not enough on its own: None has no .strip().
        text = example.get(text_field) or ""

        if not text.strip():
          empty_docs += 1
          if empty_docs >= self.MAX_EMPTY_DOCS:
            raise RuntimeError(
              f"Mixture source '{name}' yielded {empty_docs:,} consecutive "
              f"documents with no text in field '{text_field}'. Fields seen "
              f"on the last document: {sorted(example.keys())}. Check "
              f"'text_field' for this source in the mixture config.")
          continue

        # The holdout check runs after the empty-text check so that skipping
        # the other side of the split never masks a wrong text_field, and is
        # counted separately: in HOLDOUT_ONLY mode skipping ~99% of documents
        # in a row is the normal case, not a failure.
        if self._skip_document(text):
          dataset_info['docs_skipped'] += 1
          skipped_docs += 1
          if skipped_docs >= self.MAX_SKIPPED_DOCS:
            raise RuntimeError(
              f"Mixture source '{name}' skipped {skipped_docs:,} consecutive "
              f"documents under holdout={self.holdout!r} "
              f"(fraction {self.holdout_fraction}, seed {self.holdout_seed}), "
              f"so this side of the split has no data to draw from. A source "
              f"that repeats a single document (dataset='local') cannot be "
              f"split by document and will always fail on one side.")
          continue

        # Tokenize and add to buffer
        doc_tokens = self.tokenizer.encode(text, allowed_special={"<|endoftext|>"})
        doc_tokens.append(self.eot_id)
        token_buffer.extend(doc_tokens)

        empty_docs = 0
        empty_passes = 0
        skipped_docs = 0
        dataset_info['docs_processed'] += 1
        dataset_info['tokens_processed'] += len(doc_tokens)

      except StopIteration:
        # A full pass that added no tokens means restarting cannot help: the
        # split is empty or every document is unusable. Without this the loop
        # would restart forever at zero throughput.
        empty_passes += 1
        if empty_passes > self.MAX_EMPTY_PASSES:
          raise RuntimeError(
            f"Mixture source '{name}' completed {empty_passes} consecutive "
            f"passes without yielding a single token, so it can no longer "
            f"produce data. Check that dataset "
            f"'{self.config.sources[source_idx]['dataset']}' split "
            f"'{self.config.sources[source_idx]['split']}' is non-empty and "
            f"reachable.") from None

        # Dataset exhausted, restart iterator
        print(f"  Restarting iterator for {name} "
              f"(epoch {dataset_info['epoch'] + 1})")
        self._restart_iterator(dataset_info)

    # Extract sequence from buffer
    inputs = np.array(token_buffer[:self.max_length], dtype=np.int32)
    targets = np.array(token_buffer[1:self.max_length + 1], dtype=np.int32)

    # Slide the window
    dataset_info['token_buffer'] = token_buffer[self.stride:]

    return inputs, targets

  def _get_batch_from_source(self) -> Dict[str, np.ndarray]:
    """Get a batch, drawing each sequence from an independently sampled source.

    Returns:
      Dict with 'inputs' and 'targets' arrays, always of length batch_size.
      A source that cannot produce a sequence raises rather than returning a
      short batch, which keeps the shape static for the jitted train step.
    """
    batch_inputs = []
    batch_targets = []

    for _ in range(self.batch_size):
      # Sample a source according to weights
      source_idx = self.rng.choice(len(self.datasets), p=self.weights)
      inputs, targets = self._get_sequence_from_source(source_idx)
      batch_inputs.append(inputs)
      batch_targets.append(targets)
      # Batches are mixed, so the sequence is the unit that can be attributed
      # to a source. This is what the realized mixture is measured from.
      self.datasets[source_idx]['sequences_generated'] += 1

    self.batches_generated += 1

    return {
      "inputs": np.stack(batch_inputs),
      "targets": np.stack(batch_targets)
    }

  def __iter__(self) -> Iterator[Tuple[jnp.ndarray, jnp.ndarray]]:
    """Iterate over batches, sampling sources according to weights.

    Every iteration yields a batch or raises. There is deliberately no retry
    loop here: a source that cannot produce data raises from below, so this
    can never spin silently at zero throughput.

    Yields:
      Tuple of (inputs, targets) as JAX arrays
    """
    while True:
      batch = self._get_batch_from_source()

      # Convert to JAX arrays and yield as tuple
      yield (
        jnp.array(batch["inputs"]),
        jnp.array(batch["targets"])
      )

  # Maps the keys get_stats() reports back onto the counters they came from,
  # so a previous run's statistics can be loaded back in.
  _STATS_TO_COUNTER = {
    'docs_read': 'docs_processed',
    'docs_skipped': 'docs_skipped',
    'tokens_read': 'tokens_processed',
    'sequences_generated': 'sequences_generated',
    'epoch': 'epoch',
  }

  def seed_stats(self, sources: Dict[str, Any], batches: int = 0):
    """Continue the usage counters from a previous run's statistics.

    A resumed run builds a fresh mixture, so its counters start at zero even
    though the model has already trained on the tokens the earlier run
    streamed. Seeding them keeps 'trained tokens' and the realized mixture
    weights cumulative across restarts. Only the tallies are restored -- the
    streams themselves still start from the beginning of their shards.

    Sources in the statistics that are no longer in the mixture are ignored,
    which is what makes it safe to resume after editing the mixture config.

    Args:
      sources: Per-source statistics as returned by get_stats().
      batches: Batches the earlier run generated.
    """
    for ds_info in self.datasets:
      prior = sources.get(ds_info['name'])
      if not isinstance(prior, dict):
        continue
      for stat_key, counter in self._STATS_TO_COUNTER.items():
        value = prior.get(stat_key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
          ds_info[counter] = int(value)
    self.batches_generated = int(batches)

  def get_stats(self) -> Dict[str, Any]:
    """Get statistics about dataset usage.

    The realized mixture is measured in sequences, not in tokens read from the
    source: a sequence contributes exactly max_length tokens to training
    regardless of how many raw tokens were read to build it, so
    'tokens_read' reflects document lengths rather than training exposure.

    Returns:
      Dict mapping source name to its statistics
    """
    total_sequences = sum(ds['sequences_generated'] for ds in self.datasets)

    stats = {}
    for i, ds_info in enumerate(self.datasets):
      sequences = ds_info['sequences_generated']
      stats[ds_info['name']] = {
        'docs_read': ds_info['docs_processed'],
        # Documents the holdout filter dropped; 0 when holdout is HOLDOUT_ALL.
        'docs_skipped': ds_info['docs_skipped'],
        'tokens_read': ds_info['tokens_processed'],
        'sequences_generated': sequences,
        # What the model actually trained on from this source.
        'trained_tokens': sequences * self.max_length,
        # Realized vs configured share, both as fractions in [0, 1].
        'actual_weight': (sequences / total_sequences) if total_sequences else 0.0,
        'target_weight': self.weights[i],
        'buffer_size': len(ds_info['token_buffer']),
        'epoch': ds_info['epoch'],
      }
    return stats

  def print_stats(self):
    """Print statistics about dataset usage."""
    stats = self.get_stats()
    total_sequences = sum(s['sequences_generated'] for s in stats.values())
    total_trained = sum(s['trained_tokens'] for s in stats.values())
    total_read = sum(s['tokens_read'] for s in stats.values())

    print("\n" + "="*60)
    print("Dataset Mixture Statistics")
    print("="*60)

    for name, s in stats.items():
      actual = s['actual_weight'] * 100
      target = s['target_weight'] * 100
      # Signed drift makes it obvious whether a source is over- or
      # under-represented relative to what the config asked for.
      drift = actual - target

      print(f"\n  {name}:")
      print(f"    Mixture:       {actual:5.1f}% actual vs {target:5.1f}% target "
            f"({drift:+.1f} pts)")
      print(f"    Sequences:     {s['sequences_generated']:,}")
      print(f"    Trained tokens:{s['trained_tokens']:>14,}")
      print(f"    Docs read:     {s['docs_read']:,} "
            f"({s['tokens_read']:,} tokens, epoch {s['epoch']})")
      if s['docs_skipped']:
        print(f"    Docs skipped:  {s['docs_skipped']:,} (holdout={self.holdout})")
      print(f"    Buffer:        {s['buffer_size']:,} tokens")

    print(f"\n  Total:")
    print(f"    Batches:        {self.batches_generated:,}")
    print(f"    Sequences:      {total_sequences:,}")
    print(f"    Trained tokens: {total_trained:,}")
    print(f"    Tokens read:    {total_read:,}")
    print("\n" + "="*60 + "\n")


def get_mixture_dataset(
    config_path: str,
    tokenizer,
    max_length: int,
    batch_size: int,
    stride: int,
    seed: int = 42,
    shuffle_buffer_size: int = 10_000,
    holdout: str = HOLDOUT_ALL,
    holdout_fraction: float = DEFAULT_HOLDOUT_FRACTION,
    holdout_seed: int = DEFAULT_HOLDOUT_SEED
) -> MixtureDataset:
  """Create a mixture dataset from a config file.

  Args:
    config_path: Path to JSON config file
    tokenizer: Tokenizer for encoding text
    max_length: Maximum sequence length
    batch_size: Batch size
    stride: Stride for sliding window
    seed: Random seed for sampling and for shuffling each source
    shuffle_buffer_size: Documents held in each source's shuffle buffer;
      0 disables shuffling
    holdout: Holdout mode; see MixtureDataset
    holdout_fraction: Share of documents in the held-out slice
    holdout_seed: Seed selecting which documents are held out

  Returns:
    MixtureDataset iterator
  """
  config = MixtureDatasetConfig(config_path)
  return MixtureDataset(
    config=config,
    tokenizer=tokenizer,
    max_length=max_length,
    batch_size=batch_size,
    stride=stride,
    seed=seed,
    shuffle_buffer_size=shuffle_buffer_size,
    holdout=holdout,
    holdout_fraction=holdout_fraction,
    holdout_seed=holdout_seed
  )


def _allocate_sequences(weights: List[float], total: int) -> List[int]:
  """Split a sequence count across sources by weight, exactly.

  Largest-remainder apportionment, so the counts sum to `total` rather than to
  whatever rounding each weight happens to produce. A fixed allocation is what
  makes the validation set's composition exact instead of a weighted sample
  that drifts by several points at a few hundred draws.

  Args:
    weights: Normalized source weights
    total: Number of sequences to allocate

  Returns:
    Per-source sequence counts, summing to total
  """
  exact = [w * total for w in weights]
  counts = [int(e) for e in exact]
  remaining = total - sum(counts)

  # Hand the leftovers to the largest fractional parts, ties by source order.
  order = sorted(range(len(weights)), key=lambda i: (-(exact[i] - counts[i]), i))
  for i in order[:remaining]:
    counts[i] += 1
  return counts


def get_holdout_batches(
    config_path: str,
    tokenizer,
    max_length: int,
    batch_size: int,
    stride: int,
    num_batches: int,
    holdout_fraction: float = DEFAULT_HOLDOUT_FRACTION,
    holdout_seed: int = DEFAULT_HOLDOUT_SEED,
    seed: int = 42
) -> List[Tuple[jnp.ndarray, jnp.ndarray]]:
  """Build a fixed validation set from the mixture's held-out documents.

  This is the in-distribution counterpart to a training mixture built with
  holdout=HOLDOUT_EXCLUDE: the same config, the same fraction and the same
  seed, so no document here is ever trained on. It reports loss on the data
  the model is actually being fit to, which a fixed out-of-distribution text
  cannot.

  The set is materialized rather than returned as an iterator, and is drawn
  with shuffling disabled, so the same batches are evaluated at every step of
  a run and are reproducible across runs. Sources are apportioned by weight
  instead of sampled, so the validation mixture matches the training mixture
  exactly rather than approximately.

  Args:
    config_path: Path to the same JSON config the run trains on
    tokenizer: Tokenizer for encoding text
    max_length: Maximum sequence length
    batch_size: Sequences per batch
    stride: Stride for sliding window
    num_batches: Number of validation batches to materialize
    holdout_fraction: Share of documents held out; must match training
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

  config = MixtureDatasetConfig(config_path)
  dataset = MixtureDataset(
    config=config,
    tokenizer=tokenizer,
    max_length=max_length,
    batch_size=batch_size,
    stride=stride,
    seed=seed,
    # Reading shards in their on-disk order makes the set reproducible and
    # skips the shuffle buffer fill, which would otherwise dominate the cost
    # of a set this small.
    shuffle_buffer_size=0,
    holdout=HOLDOUT_ONLY,
    holdout_fraction=holdout_fraction,
    holdout_seed=holdout_seed
  )

  total_sequences = num_batches * batch_size
  counts = _allocate_sequences(dataset.weights, total_sequences)

  print(f"Building held-out validation set: {num_batches} batches "
        f"({total_sequences} sequences, "
        f"{total_sequences * max_length:,} tokens)")
  for source, count in zip(config.sources, counts):
    print(f"  {source['name']}: {count} sequences "
          f"({source['weight'] * 100:.1f}%)")

  # Interleave the per-source draws so a batch is a mixture rather than a
  # block of one source, matching how training batches are composed.
  slots = np.repeat(np.arange(len(counts)), counts)
  np.random.RandomState(seed).shuffle(slots)

  inputs, targets = [], []
  for source_idx in slots:
    seq_inputs, seq_targets = dataset._get_sequence_from_source(int(source_idx))
    inputs.append(seq_inputs)
    targets.append(seq_targets)

  batches = []
  for start in range(0, total_sequences, batch_size):
    batches.append((
      jnp.array(np.stack(inputs[start:start + batch_size])),
      jnp.array(np.stack(targets[start:start + batch_size]))
    ))

  scanned = sum(d['docs_processed'] + d['docs_skipped'] for d in dataset.datasets)
  kept = sum(d['docs_processed'] for d in dataset.datasets)
  print(f"  Built {len(batches)} batches from {kept:,} held-out documents "
        f"({scanned:,} scanned)")

  return batches
