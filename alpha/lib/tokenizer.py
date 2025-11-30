"""Tokenizer utilities."""

import tiktoken
import jax.numpy as jnp
from flax import linen as nn


def get_tokenizer():
    """Get the tokenizer for a given model name."""
    return tiktoken.get_encoding("gpt2")


def text_to_token_ids(tokenizer, text: str) -> jnp.ndarray:
    """Convert text to a list of token IDs as a JAX array with batch dimension."""
    ids = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
    return jnp.expand_dims(jnp.array(ids, dtype=jnp.int32), axis=0)


def token_ids_to_text(tokenizer, token_ids: jnp.ndarray) -> str:
    """Convert a list of token IDs back to text."""
    squeezed = jnp.squeeze(token_ids)
    # Ensure we have a list even for single tokens
    ids_list = squeezed.tolist() if squeezed.ndim > 0 else [squeezed.tolist()]
    return tokenizer.decode(ids_list)


def generate_text_simple(model, params, token_ids: jnp.ndarray,
                         max_new_tokens: int, context_length: int) -> jnp.ndarray:
    """Generate text by autoregressively predicting new tokens.
    
    Output: (1, original_seq_len + max_new_tokens)
    """
    predicted_token_ids = token_ids
    for _ in range(max_new_tokens):
        logits = model.apply(params, predicted_token_ids[:, -context_length:], train=False)
        probs = nn.softmax(logits[:, -1, :])  # output: (1, vocab_size)
        new_token_ids = jnp.argmax(probs, axis=-1, keepdims=True)
        predicted_token_ids = jnp.concatenate([predicted_token_ids, new_token_ids], axis=1)

    return predicted_token_ids
