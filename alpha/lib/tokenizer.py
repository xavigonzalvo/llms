"""Tokenizer utilities."""

import jax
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


def build_generator(model, max_new_tokens: int, context_length: int, temperature: float = 1.0):
  """
  Returns a JIT-compiled generation function with static arguments 
  baked into the closure.
  
  Args:
    model: The model to use for generation
    max_new_tokens: Maximum number of tokens to generate
    context_length: Context window size
    temperature: Sampling temperature (default 1.0). Higher values make output more random,
                 lower values make it more deterministic. Use 0.0 for greedy sampling.
  """
  
  def _generate_impl(params, buffers, token_ids, rng_key):
    # 1. Setup shapes and buffers
    batch_size, current_len = token_ids.shape
    
    # Create sequence with space for generation
    # Pad left to ensure we always have at least context_length tokens for slicing
    # Pad right to have room for new tokens
    left_pad = max(0, context_length - current_len)
    padded_seq = jnp.pad(token_ids, ((0, 0), (left_pad, max_new_tokens)))
    
    # Adjust current_len to account for left padding
    current_len = current_len + left_pad

    def step_fn(carry, _):
      current_seq, idx, rng = carry
      rng, step_rng = jax.random.split(rng)

      # 2. Dynamic Windowing  
      # Mimic PyTorch's behavior: current_seq[:, -context_length:]
      # This takes the last context_length tokens from the sequence up to position idx
      
      # We want: current_seq[:, :idx][:, -context_length:]
      # Which is: current_seq[:, max(0, idx-context_length):idx]
      
      # Calculate where to start the slice
      # If idx < context_length, start at 0, otherwise start at idx-context_length
      start_idx = jnp.maximum(0, idx - context_length)
      
      # Always slice context_length tokens (dynamic_slice requires static size)
      # We'll mask out invalid positions afterward
      input_window = jax.lax.dynamic_slice(
          current_seq, 
          (0, start_idx), 
          (batch_size, context_length)
      )
      
      # When idx < context_length, we need to mask out the "future" tokens
      # that haven't been generated yet (they're still padding from initialization)
      # Tokens at positions [idx - start_idx, context_length) should be masked
      valid_length = jnp.minimum(idx - start_idx, context_length)
      positions = jnp.arange(context_length)
      mask = positions < valid_length
      input_window = jnp.where(mask[None, :], input_window, 0)

      # 3. Model Inference
      logits = model.apply({'params': params, 'buffers': buffers}, input_window, train=False)
      
      # Take the last token's logits to predict the next step
      next_token_logits = logits[:, -1, :] 
      
      # 4. Temperature Sampling
      if temperature == 0.0:
        # Greedy sampling (argmax)
        new_token = jnp.argmax(next_token_logits, axis=-1, keepdims=True)
      else:
        # Apply temperature scaling
        scaled_logits = next_token_logits / temperature
        # Sample from the distribution
        new_token = jax.random.categorical(step_rng, scaled_logits, axis=-1, shape=(batch_size, 1))
      
      # 5. In-place Update
      # Write the new token into the specific index of the sequence
      next_seq = jax.lax.dynamic_update_slice(current_seq, new_token, (0, idx))
      
      return (next_seq, idx + 1, rng), None

    # 6. Execute Scan
    # We scan exactly 'max_new_tokens' times
    init_val = (padded_seq, current_len, rng_key)
    (final_seq, final_idx, _), _ = jax.lax.scan(step_fn, init_val, None, length=max_new_tokens)

    # Return only the original + generated tokens, removing left padding
    # Use dynamic_slice since final_idx is dynamic
    total_length = current_len + max_new_tokens - left_pad
    return jax.lax.dynamic_slice(final_seq, (0, left_pad), (batch_size, total_length))

  # Return the JIT-compiled version of the inner function
  return jax.jit(_generate_impl)
