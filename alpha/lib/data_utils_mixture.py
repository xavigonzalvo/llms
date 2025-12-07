"""Mixture-of-datasets utilities for training with multiple data sources.

This module provides functionality to train on multiple datasets simultaneously,
sampling from each source according to specified weights. This is the approach
used in large-scale language model training (e.g., GPT-3, PaLM).
"""

import json
import numpy as np
import jax.numpy as jnp
from pathlib import Path
from typing import Dict, List, Iterator, Tuple, Any
from datasets import load_dataset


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
          "weight": 0.5
        },
        ...
      ]
    }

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

    self._print_config()

  def _print_config(self):
    """Print the mixture configuration."""
    print("\n" + "="*60)
    print("Mixture Dataset Configuration")
    print("="*60)
    for source in self.sources:
      print(f"\n  {source['name']}:")
      print(f"    Dataset: {source['dataset']}")
      print(f"    Split: {source['split']}")
      print(f"    Text field: {source['text_field']}")
      print(f"    Weight: {source['weight']:.4f} ({source['weight']*100:.1f}%)")
    print("\n" + "="*60 + "\n")

  def get_weights(self) -> List[float]:
    """Get normalized weights for all sources."""
    return [s['weight'] for s in self.sources]


class MixtureDataset:
  """Dataset that samples from multiple sources according to weights."""

  def __init__(
      self,
      config: MixtureDatasetConfig,
      tokenizer,
      max_length: int,
      batch_size: int,
      stride: int,
      seed: int = 42
  ):
    """Initialize mixture dataset.

    Args:
      config: MixtureDatasetConfig object
      tokenizer: Tokenizer for encoding text
      max_length: Maximum sequence length
      batch_size: Batch size
      stride: Stride for sliding window
      seed: Random seed for sampling
    """
    self.config = config
    self.tokenizer = tokenizer
    self.max_length = max_length
    self.batch_size = batch_size
    self.stride = stride
    self.rng = np.random.RandomState(seed)

    # Load all streaming datasets
    self.datasets = []
    self.weights = config.get_weights()

    print("Loading mixture datasets...")
    for source in config.sources:
      print(f"  Loading {source['name']}...")
      ds = self._load_dataset(source)
      self.datasets.append({
        'name': source['name'],
        'dataset': ds,
        'text_field': source['text_field'],
        'iterator': None,  # Will be initialized on first use
        'token_buffer': [],
        'docs_processed': 0,
        'tokens_processed': 0,
        'batches_generated': 0,
      })

    print(f"Loaded {len(self.datasets)} datasets\n")

  def _load_dataset(self, source: Dict[str, Any]):
    """Load a single dataset source.

    Args:
      source: Source configuration dict

    Returns:
      HuggingFace dataset (streaming) or local file iterator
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

    # Handle special datasets with configurations
    if dataset_name == "wikimedia/wikipedia":
      ds = load_dataset(dataset_name, "20231101.en", split=split, streaming=True)
    elif dataset_name.startswith("HuggingFaceFW/fineweb"):
      # Allow specifying fineweb snapshot in dataset name or use default
      if "/" in dataset_name.split("/")[-1]:
        ds = load_dataset(dataset_name, split=split, streaming=True)
      else:
        ds = load_dataset(dataset_name, name="CC-MAIN-2024-10", split=split, streaming=True)
    else:
      ds = load_dataset(dataset_name, split=split, streaming=True)

    return ds

  def _initialize_iterator(self, dataset_info: Dict):
    """Initialize or reset an iterator for a dataset."""
    if dataset_info['iterator'] is None:
      dataset_info['iterator'] = iter(dataset_info['dataset'])

  def _get_sequence_from_source(self, source_idx: int) -> Tuple[np.ndarray, np.ndarray]:
    """Get a single sequence from the specified source.

    Args:
      source_idx: Index of the source to sample from

    Returns:
      Tuple of (inputs, targets) as numpy arrays
    """
    dataset_info = self.datasets[source_idx]
    self._initialize_iterator(dataset_info)

    text_field = dataset_info['text_field']
    token_buffer = dataset_info['token_buffer']

    # Fill buffer until we have enough tokens for a sequence
    while len(token_buffer) < self.max_length + 1:
      try:
        example = next(dataset_info['iterator'])
        text = example.get(text_field, "")

        if not text.strip():
          continue

        # Tokenize and add to buffer
        doc_tokens = self.tokenizer.encode(text, allowed_special={"<|endoftext|>"})
        token_buffer.extend(doc_tokens)

        dataset_info['docs_processed'] += 1
        dataset_info['tokens_processed'] += len(doc_tokens)

      except StopIteration:
        # Dataset exhausted, restart iterator
        print(f"  Restarting iterator for {dataset_info['name']}")
        dataset_info['iterator'] = iter(dataset_info['dataset'])
        # If buffer is still empty after restart, skip this source
        if len(token_buffer) == 0:
          # Return None to signal we should try another source
          return None, None

    # Extract sequence from buffer
    inputs = np.array(token_buffer[:self.max_length], dtype=np.int32)
    targets = np.array(token_buffer[1:self.max_length + 1], dtype=np.int32)

    # Slide the window
    dataset_info['token_buffer'] = token_buffer[self.stride:]

    return inputs, targets

  def _get_batch_from_source(self, source_idx: int) -> Dict[str, np.ndarray]:
    """Get a full batch from a single source.

    Args:
      source_idx: Index of the source

    Returns:
      Dict with 'inputs' and 'targets' arrays
    """
    batch_inputs = []
    batch_targets = []

    for _ in range(self.batch_size):
      inputs, targets = self._get_sequence_from_source(source_idx)

      # Handle case where source is exhausted
      if inputs is None:
        # Try to get from buffer or skip
        if len(batch_inputs) > 0:
          break
        else:
          return None

      batch_inputs.append(inputs)
      batch_targets.append(targets)

    if len(batch_inputs) == 0:
      return None

    self.datasets[source_idx]['batches_generated'] += 1

    return {
      "inputs": np.stack(batch_inputs),
      "targets": np.stack(batch_targets)
    }

  def __iter__(self) -> Iterator[Tuple[jnp.ndarray, jnp.ndarray]]:
    """Iterate over batches, sampling sources according to weights.

    Yields:
      Tuple of (inputs, targets) as JAX arrays
    """
    while True:
      # Sample a source according to weights
      source_idx = self.rng.choice(len(self.datasets), p=self.weights)

      # Get batch from selected source
      batch = self._get_batch_from_source(source_idx)

      if batch is None:
        # Source exhausted, try another
        continue

      # Convert to JAX arrays and yield as tuple
      yield (
        jnp.array(batch["inputs"]),
        jnp.array(batch["targets"])
      )

  def get_stats(self) -> Dict[str, Any]:
    """Get statistics about dataset usage.

    Returns:
      Dict with statistics for each source
    """
    stats = {}
    for ds_info in self.datasets:
      stats[ds_info['name']] = {
        'docs_processed': ds_info['docs_processed'],
        'tokens_processed': ds_info['tokens_processed'],
        'batches_generated': ds_info['batches_generated'],
        'buffer_size': len(ds_info['token_buffer'])
      }
    return stats

  def print_stats(self):
    """Print statistics about dataset usage."""
    print("\n" + "="*60)
    print("Dataset Mixture Statistics")
    print("="*60)

    total_batches = sum(ds['batches_generated'] for ds in self.datasets)
    total_tokens = sum(ds['tokens_processed'] for ds in self.datasets)

    for ds_info in self.datasets:
      name = ds_info['name']
      docs = ds_info['docs_processed']
      tokens = ds_info['tokens_processed']
      batches = ds_info['batches_generated']
      buffer = len(ds_info['token_buffer'])

      batch_pct = (batches / total_batches * 100) if total_batches > 0 else 0
      token_pct = (tokens / total_tokens * 100) if total_tokens > 0 else 0

      print(f"\n  {name}:")
      print(f"    Documents: {docs:,}")
      print(f"    Tokens: {tokens:,} ({token_pct:.1f}%)")
      print(f"    Batches: {batches:,} ({batch_pct:.1f}%)")
      print(f"    Buffer: {buffer} tokens")

    print(f"\n  Total:")
    print(f"    Batches: {total_batches:,}")
    print(f"    Tokens: {total_tokens:,}")
    print("\n" + "="*60 + "\n")


def get_mixture_dataset(
    config_path: str,
    tokenizer,
    max_length: int,
    batch_size: int,
    stride: int,
    seed: int = 42
) -> MixtureDataset:
  """Create a mixture dataset from a config file.

  Args:
    config_path: Path to JSON config file
    tokenizer: Tokenizer for encoding text
    max_length: Maximum sequence length
    batch_size: Batch size
    stride: Stride for sliding window
    seed: Random seed for sampling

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
    seed=seed
  )
