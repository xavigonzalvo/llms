"""Tokenizer utilities."""

import jax
import tiktoken
import jax.numpy as jnp
from typing import Optional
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


def build_generator(model, max_new_tokens: int, context_length: int,
                    temperature: float = 1.0, top_k: Optional[int] = None,
                    stop_token: Optional[int] = None):
  """
  Returns a JIT-compiled generation function with static arguments
  baked into the closure.

  Args:
    model: The model to use for generation
    max_new_tokens: Maximum number of tokens to generate
    context_length: Context window size
    temperature: Sampling temperature (default 1.0). Higher values make output more random,
                 lower values make it more deterministic. Use 0.0 for greedy sampling.
    top_k: If set, sample only from the k highest-scoring tokens. Without it a
           small model spends a real share of its probability mass on the tail
           of a 50k vocabulary, which is where most visibly broken tokens come
           from. Ignored when temperature is 0, since argmax already picks the
           single best token.
    stop_token: If set, generation ends as soon as every sequence in the batch
           has emitted this token (it is included in the output). Instruction
           tuning supervises the end-of-text token as the stop signal, so a
           generator that always ran the full max_new_tokens would keep
           sampling past the end of the answer.
  """

  def _generate_impl(params, buffers, token_ids, initial_length, rng_key):
    # 1. Setup shapes and buffers
    batch_size = token_ids.shape[0]

    # token_ids is already padded to the right size outside this function
    current_seq = token_ids
    start_index = jnp.asarray(initial_length, dtype=jnp.int32)
    limit = start_index + max_new_tokens

    def cond_fn(carry):
      _, idx, _, done = carry
      return jnp.logical_and(idx < limit, jnp.logical_not(done))

    def body_fn(carry):
      current_seq, idx, rng, done = carry
      rng, step_rng = jax.random.split(rng)

      # 2. Dynamic Windowing
      # Take the last context_length tokens from the sequence up to position idx
      # We want: current_seq[:, :idx][:, -context_length:]

      # Calculate where to start the slice
      start_idx = jnp.maximum(0, idx - context_length)

      # When idx < context_length: start_idx = 0, window is [0:context_length], valid is [0:idx]
      # When idx >= context_length: start_idx = idx - context_length, window is [start_idx:start_idx+context_length], all valid

      # Use dynamic_slice which requires static size, so always slice context_length tokens
      input_window = jax.lax.dynamic_slice(
          current_seq,
          (0, start_idx),
          (batch_size, context_length)
      )

      # When idx < context_length, we have valid tokens in positions [0:idx] of the original sequence
      # In the window (which starts at start_idx=0), valid positions are [0:idx]
      # Positions [idx:context_length] contain future padding (zeros) that should be masked
      valid_length = jnp.minimum(idx - start_idx, context_length)
      positions = jnp.arange(context_length)
      mask = positions < valid_length
      input_window = jnp.where(mask[None, :], input_window, 0)

      # 3. Model Inference
      logits = model.apply({'params': params, 'buffers': buffers}, input_window, train=False)

      # The logits are (batch_size, context_length, vocab_size)
      # We need the logits corresponding to the LAST VALID token in the window
      # When valid_length < context_length, we want logits[:, valid_length-1, :]
      # When valid_length == context_length, we want logits[:, context_length-1, :] = logits[:, -1, :]
      # So in general: logits[:, valid_length-1, :]

      # Let's use dynamic indexing to get the right position
      last_valid_pos_in_window = valid_length - 1  # This is where our last real token is
      # For batch operations, we need to index correctly
      # logits shape: (batch_size, context_length, vocab_size)
      # We want: for each batch b, take logits[b, last_valid_pos_in_window, :]
      batch_indices = jnp.arange(batch_size)
      next_token_logits = logits[batch_indices, last_valid_pos_in_window, :]

      # 4. Top-k filtering, then temperature sampling.
      # Filtering before the temperature divide rather than after keeps the
      # two independent: temperature reshapes the surviving k, it does not
      # decide which tokens survive.
      if top_k is not None and temperature != 0.0:
        # top_k needs a static k no larger than the vocabulary.
        k = min(top_k, next_token_logits.shape[-1])
        kth_best = jax.lax.top_k(next_token_logits, k)[0][:, -1:]
        next_token_logits = jnp.where(
            next_token_logits < kth_best, -jnp.inf, next_token_logits)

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

      # 6. Stop condition. Every sequence in the batch has to be finished
      # before the loop can end, so a batched call runs until its slowest row
      # stops; the rows that finished early keep sampling past their stop
      # token and the caller trims them from the decoded text.
      if stop_token is None:
        next_done = done
      else:
        next_done = jnp.all(new_token == stop_token)

      return (next_seq, idx + 1, rng, next_done)

    # 7. Execute the loop
    # A while_loop rather than a scan of max_new_tokens steps, so that hitting
    # stop_token actually stops the work instead of masking it out.
    init_val = (current_seq, start_index, rng_key, jnp.bool_(False))
    final_seq, final_idx, _, _ = jax.lax.while_loop(cond_fn, body_fn, init_val)

    # Return the full sequence and the final index (we'll trim outside JIT)
    return final_seq, final_idx

  # Create a wrapper that handles padding and trimming outside of JIT
  def generator_wrapper(params, buffers, token_ids, rng_key):
    batch_size, current_len = token_ids.shape
    # Pad to context_length + max_new_tokens
    max_seq_length = context_length + max_new_tokens
    # Generation writes at positions [current_len, current_len +
    # max_new_tokens), so a prompt longer than the context window would write
    # past the buffer -- which dynamic_update_slice clamps rather than
    # reporting, silently overwriting the tail of the prompt instead.
    if current_len > context_length:
      raise ValueError(
        f"Prompt is {current_len} tokens but the context window is "
        f"{context_length}. Shorten the prompt before calling the generator.")
    pad_amount = max_seq_length - current_len
    if pad_amount > 0:
      padded_token_ids = jnp.pad(token_ids, ((0, 0), (0, pad_amount)))
    else:
      padded_token_ids = token_ids

    final_seq, final_idx = jitted_impl(params, buffers, padded_token_ids, current_len, rng_key)
    # Trim to the actual length (original + however many tokens were
    # generated, which is fewer than max_new_tokens when stop_token was hit).
    return final_seq[:, :final_idx]

  # JIT compile the inner implementation
  jitted_impl = jax.jit(_generate_impl)

  return generator_wrapper
