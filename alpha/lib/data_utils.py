"""Data utilities for loading and processing datasets."""

import os
import jax.numpy as jnp
import numpy as np
from datasets import Dataset, load_dataset


def get_data(source="local", dataset_name=None, split="train", text_field="text"):
    """Load and return the dataset.
    
    Args:
        source: Either "local" for local file or "huggingface" for HF datasets
        dataset_name: Name of HuggingFace dataset (e.g., "wikipedia", "wikitext")
        split: Dataset split to use (e.g., "train", "validation", "test")
        text_field: Name of the text field in the dataset (default: "text")
    
    Returns:
        Raw text string or streaming dataset metadata dict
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
        
        # Load dataset - streaming for large datasets
        if dataset_name == "wikipedia":
            # Wikipedia requires configuration
            ds = load_dataset("wikimedia/wikipedia", "20231101.en", split=split, streaming=True)
        elif dataset_name == "fineweb":
            ds = load_dataset("HuggingFaceFW/fineweb", name="CC-MAIN-2024-10", split=split, streaming=True)
        else:
            ds = load_dataset(dataset_name, split=split, streaming=True)
        
        # For streaming datasets, return the iterator directly with metadata
        return {"type": "streaming", "dataset": ds, "text_field": text_field}
    
    else:
        raise ValueError(f"Unknown source: {source}. Use 'local' or 'huggingface'")


def _get_streaming_dataset(dataset_stream, tokenizer, max_length, batch_size, stride, text_field, repeat=False):
    """Handle streaming datasets by tokenizing on-the-fly without materializing in memory.
    
    Args:
        dataset_stream: HuggingFace streaming dataset iterator
        tokenizer: Tokenizer to encode text
        max_length: Maximum sequence length
        batch_size: Number of sequences per batch
        stride: Stride for sliding window
        text_field: Name of text field in dataset
        repeat: If True, loop infinitely through dataset (for training)
    
    Returns:
        Iterator yielding batches of {"inputs": array, "targets": array}
    """
    def batch_generator():
        while True:  # Outer loop for repeat
            token_buffer = []
            docs_processed = 0
            tokens_processed = 0
            
            batch_inputs = []
            batch_targets = []
            
            for example in dataset_stream:
                text = example.get(text_field, "")
                if not text.strip():
                    continue
                
                # Tokenize the document
                doc_tokens = tokenizer.encode(text)
                token_buffer.extend(doc_tokens)
                docs_processed += 1
                tokens_processed += len(doc_tokens)
                
                # Generate sequences from the buffer using sliding window
                while len(token_buffer) >= max_length + 1:
                    inputs = np.array(token_buffer[:max_length], dtype=np.int32)
                    targets = np.array(token_buffer[1:max_length + 1], dtype=np.int32)
                    
                    batch_inputs.append(inputs)
                    batch_targets.append(targets)
                    
                    # Yield batch when ready
                    if len(batch_inputs) == batch_size:
                        yield {
                            "inputs": np.stack(batch_inputs),
                            "targets": np.stack(batch_targets)
                        }
                        batch_inputs = []
                        batch_targets = []
                    
                    # Slide the window
                    token_buffer = token_buffer[stride:]
            
            # Yield any remaining partial batch
            if len(batch_inputs) > 0:
                yield {
                    "inputs": np.stack(batch_inputs),
                    "targets": np.stack(batch_targets)
                }
            
            print(f"  Processed {docs_processed} documents, {tokens_processed:,} tokens")
            
            # Break if not repeating
            if not repeat:
                break
    
    return batch_generator()


def get_dataset(text_data, tokenizer, max_length, batch_size, stride, train_ratio=0.9, repeat=False):
    """Create dataset iterator from text data or streaming dataset.
    
    Args:
        text_data: Raw text string or streaming dataset metadata dict
        tokenizer: Tokenizer to encode text
        max_length: Maximum sequence length
        batch_size: Number of sequences per batch
        stride: Stride for sliding window
        train_ratio: Ratio for train/val split (only used for local text files)
        repeat: If True, loop infinitely through dataset (for training)
    
    Returns:
        Iterator yielding batches
    """
    # Check if text_data is a streaming dataset or raw text
    if isinstance(text_data, dict) and text_data.get("type") == "streaming":
        # Handle streaming datasets
        return _get_streaming_dataset(
            text_data["dataset"], 
            tokenizer, 
            max_length, 
            batch_size, 
            stride,
            text_data["text_field"],
            repeat=repeat
        )
    
    # Handle raw text (local files) - use train_ratio for split
    split_idx = int(train_ratio * len(text_data))
    split_text = text_data[:split_idx] if train_ratio < 1.0 else text_data
    
    # Print token counts
    total_tokens = len(tokenizer.encode(split_text))
    print(f"Token counts: {total_tokens:,}")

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

    ds = Dataset.from_generator(
        sliding_window_generator, 
        gen_kwargs={"text_source": split_text}
    )

    num_sequences = len(ds)
    print(f"Dataset info: {num_sequences} sequences")
    
    # Determine if we should drop incomplete batches
    drop_last = num_sequences >= batch_size

    def prepare_iterator(ds, shuffle, repeat, drop_last):
        if shuffle:
            ds = ds.shuffle(seed=42)
        
        ds_batched = ds.batch(batch_size, drop_last_batch=drop_last)
        ds_batched = ds_batched.with_format("numpy")
        
        if repeat:
            def infinite_generator():
                while True:
                    for batch in ds_batched:
                        yield batch
            return infinite_generator()
        else:
            return iter(ds_batched)

    iterator = prepare_iterator(ds, shuffle=repeat, repeat=repeat, drop_last=drop_last)
    
    if num_sequences == 0:
        print(f"  ⚠️  WARNING: No sequences generated!")
        print(f"  Requires at least {max_length + 1} tokens.")
    elif num_sequences < batch_size:
        print(f"  ⚠️  WARNING: Only {num_sequences} sequences, less than batch_size={batch_size}")

    return iterator


def ds_as_jax(dataset_iterator):
    """Consumes the iterator, converts to JAX arrays, and yields tuples."""
    for batch in dataset_iterator:
        # Yield a TUPLE (inputs, targets) to match: 
        # for inputs, targets in train_iter:
        yield (
            jnp.array(batch["inputs"]), 
            jnp.array(batch["targets"])
        )
