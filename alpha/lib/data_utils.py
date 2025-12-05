"""Data utilities for loading and processing datasets."""

import os
import jax
import jax.numpy as jnp
import numpy as np
from datasets import Dataset, load_dataset
from itertools import cycle


def get_data(source="local", dataset_name=None, split="train", max_tokens=100000, text_field="text"):
    """Load and return the dataset.
    
    Args:
        source: Either "local" for local file or "huggingface" for HF datasets
        dataset_name: Name of HuggingFace dataset (e.g., "wikipedia", "wikitext")
        split: Dataset split to use (default: "train")
        max_tokens: Approximate number of tokens to load (default: 100000)
        text_field: Name of the text field in the dataset (default: "text")
    
    Returns:
        Raw text string
    """
    if source == "local":
        # Get the directory where this file is located
        current_dir = os.path.dirname(os.path.abspath(__file__))
        data_path = os.path.join(current_dir, '../data/the-verdict.txt')

        with open(data_path, 'r', encoding="utf-8") as f:
            raw_text = f.read()
        print('Total number of characters', len(raw_text))
        return raw_text
    
    elif source == "huggingface":
        if dataset_name is None:
            raise ValueError("dataset_name must be provided when source='huggingface'")
        
        print(f"Loading HuggingFace dataset: {dataset_name} (split={split})")
        
        # Load dataset - streaming for large datasets like Wikipedia
        if dataset_name == "wikipedia":
            # Wikipedia requires configuration
            ds = load_dataset("wikimedia/wikipedia", "20231101.en", split=split, streaming=True)
        else:
            ds = load_dataset(dataset_name, split=split, streaming=True)
        
        # Collect text until we reach approximately max_tokens
        # Assuming ~4 chars per token as rough estimate
        target_chars = max_tokens * 4
        collected_text = []
        total_chars = 0
        
        for example in ds:
            text = example.get(text_field, "")
            if text.strip():  # Skip empty texts
                collected_text.append(text)
                total_chars += len(text)
                
                if total_chars >= target_chars:
                    break
        
        raw_text = "\n\n".join(collected_text)
        print(f'Loaded {len(collected_text)} documents')
        print(f'Total number of characters: {len(raw_text)}')
        return raw_text
    
    else:
        raise ValueError(f"Unknown source: {source}. Use 'local' or 'huggingface'")


def get_dataset(text_data, tokenizer, train_ratio, max_length, batch_size, stride):
    split_idx = int(train_ratio * len(text_data))
    train_text = text_data[:split_idx]
    val_text = text_data[split_idx:]
    
    # Print token counts
    total_tokens = len(tokenizer.encode(text_data))
    train_tokens = len(tokenizer.encode(train_text))
    val_tokens = len(tokenizer.encode(val_text))
    print(f"Token counts:")
    print(f"  Total tokens: {total_tokens:,}")
    print(f"  Train tokens: {train_tokens:,}")
    print(f"  Val tokens: {val_tokens:,}")

    def sliding_window_generator(text_source):
        full_token_ids = np.array(tokenizer.encode(text_source))
        inputs_full = full_token_ids[:-1]
        targets_full = full_token_ids[1:]
        total_len = len(inputs_full)
        
        for i in range(0, total_len, stride):
            if i + max_length > total_len:
                break
            
            yield {
                "inputs": inputs_full[i : i + max_length],
                "targets": targets_full[i : i + max_length]
            }

    ds_train = Dataset.from_generator(
        sliding_window_generator, 
        gen_kwargs={"text_source": train_text}
    )
    
    ds_val = Dataset.from_generator(
        sliding_window_generator, 
        gen_kwargs={"text_source": val_text}
    )

    # Check if we have enough sequences
    num_train_sequences = len(ds_train)
    num_val_sequences = len(ds_val)
    
    print(f"Dataset info:")
    print(f"  Train sequences: {num_train_sequences}")
    print(f"  Val sequences: {num_val_sequences}")
    
    # Determine if we should drop incomplete batches
    # Only drop for training if we have enough data
    drop_train = num_train_sequences >= batch_size
    # For validation, keep incomplete batches if dataset is small
    drop_val = num_val_sequences >= batch_size * 2

    def prepare_final_iterator(ds, shuffle, repeat, drop_last):
        if shuffle:
            ds = ds.shuffle(seed=42)  # Shuffles the entire dataset
        
        # Batch and set format
        ds_batched = ds.batch(batch_size, drop_last_batch=drop_last)
        ds_batched = ds_batched.with_format("numpy")
        
        if repeat:
            # Proper infinite iterator for training
            def infinite_generator():
                while True:
                    for batch in ds_batched:
                        yield batch
            return infinite_generator()
        else:
            return iter(ds_batched)

    train_iter = prepare_final_iterator(ds_train, shuffle=True, repeat=True, drop_last=drop_train)
    val_iter = prepare_final_iterator(ds_val, shuffle=False, repeat=False, drop_last=drop_val)
    
    if num_val_sequences == 0:
        print(f"  ⚠️  WARNING: No validation sequences generated!")
        print(f"  Validation requires at least {max_length + 1} tokens, but only {len(tokenizer.encode(val_text))} available.")
    elif num_val_sequences < batch_size:
        print(f"  ⚠️  WARNING: Only {num_val_sequences} validation sequences, less than batch_size={batch_size}")
        print(f"  Validation batches will have incomplete batches.")

    return train_iter, val_iter, num_train_sequences


def ds_as_jax(dataset_iterator):
    """Consumes the iterator, converts to JAX arrays, and yields tuples."""
    for batch in dataset_iterator:
        # Yield a TUPLE (inputs, targets) to match: 
        # for inputs, targets in train_iter:
        yield (
            jnp.array(batch["inputs"]), 
            jnp.array(batch["targets"])
        )
