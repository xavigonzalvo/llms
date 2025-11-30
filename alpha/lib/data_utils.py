"""Data utilities for loading and processing datasets."""

import os
import tensorflow as tf
import jax.numpy as jnp
import jax


def get_data():
    """Load and return the dataset."""
    # Get the directory where this file is located
    current_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(current_dir, '../data/the-verdict.txt')

    with open(data_path, 'r', encoding="utf-8") as f:
        raw_text = f.read()
    print('Total number of characters', len(raw_text))
    return raw_text


def get_dataset(text_data, tokenizer, train_ratio, max_length, batch_size, stride):
    split_idx = int(train_ratio * len(text_data))
    train_data = text_data[:split_idx]
    val_data = text_data[split_idx:]

    def prepare_dataset(data, drop_last, repeat=True):
        token_ids = tokenizer.encode(data)
        inputs = token_ids[:-1]
        targets = token_ids[1:]
        with tf.device("/CPU:0"):
            ds = (
              tf.data.Dataset.from_tensor_slices((inputs, targets))
                .window(max_length, shift=stride, drop_remainder=True)
                .flat_map(lambda x, y: tf.data.Dataset.zip((
                    x.batch(max_length, drop_remainder=True),
                    y.batch(max_length, drop_remainder=True)
                )))
                .shuffle(10_000)
                .batch(batch_size, drop_remainder=drop_last)
            )
            if repeat:
                ds = ds.repeat()
            ds = ds.prefetch(tf.data.AUTOTUNE)
        return ds

    ds_train = prepare_dataset(train_data, drop_last=True, repeat=True)
    ds_val = prepare_dataset(val_data, drop_last=False, repeat=False)
    return ds_train, ds_val


def ds_as_jax(dataset):
  for batch in dataset:
    yield jax.tree.map(lambda t: jnp.asarray(t), batch)
