from flax import linen as nn
import jax
import jax.numpy as jnp


def pytorch_linear_init(fan_in):
  """Create initializers matching PyTorch's nn.Linear default initialization.

  PyTorch uses uniform initialization: U(-bound, bound) where bound = 1/sqrt(fan_in)
  """
  bound = 1.0 / jnp.sqrt(fan_in)

  def shifted_kernel_init(key, shape, dtype=jnp.float32):
    return jax.random.uniform(key, shape, dtype, minval=-bound, maxval=bound)

  def shifted_bias_init(key, shape, dtype=jnp.float32):
    return jax.random.uniform(key, shape, dtype, minval=-bound, maxval=bound)

  return shifted_kernel_init, shifted_bias_init


class CasualAttention(nn.Module):
  hidden: int
  dropout_rate: float = 0.0
  use_bias: bool = False

  @nn.compact
  def __call__(self, q, k, v, train: bool):
    # Attention scores are batch_size x seq_len x seq_len
    mask = self.variable(
      "buffers", "mask", lambda: jnp.tril(jnp.ones((q.shape[1], q.shape[1]))))

    # Get PyTorch-style initializers
    fan_in = q.shape[-1]
    kernel_init, bias_init = pytorch_linear_init(fan_in)

    # dimensions: batch_size x seq_len x hidden
    q_proj = nn.Dense(self.hidden, use_bias=self.use_bias,
            kernel_init=kernel_init, bias_init=bias_init)(q)
    k_proj = nn.Dense(self.hidden, use_bias=self.use_bias,
            kernel_init=kernel_init, bias_init=bias_init)(k)
    v_proj = nn.Dense(self.hidden, use_bias=self.use_bias,
            kernel_init=kernel_init, bias_init=bias_init)(v)
    # (batch_size x seq_len x hidden) x (batch_size x hidden x seq_len)
    attention_scores = q_proj @ jnp.transpose(k_proj, axes=(0, 2, 1))
    d_k = k_proj.shape[-1]
    seq_len = q.shape[1]
    masked_attention_scores = jnp.where(mask.value[:seq_len, :seq_len], attention_scores, -jnp.inf)
    attention_weights = nn.softmax(masked_attention_scores / d_k ** 0.5, axis=-1)
    attention_weights = nn.Dropout(self.dropout_rate)(attention_weights, deterministic=not train)
    return attention_weights @ v_proj


class MultiHeadAttentionSequential(nn.Module):
  num_heads: int
  hidden: int
  dropout_rate: float = 0.0
  use_bias: bool = False

  def setup(self):
    self.heads = [CasualAttention(self.hidden, self.dropout_rate, self.use_bias)
           for _ in range(self.num_heads)]

  @nn.compact
  def __call__(self, q, k, v, train: bool):
    output = [head(q, k, v, train) for head in self.heads]
    return jnp.concatenate(output, axis=-1)


class MultiHeadAttention(nn.Module):
  num_heads: int
  hidden: int
  use_bias: bool = False
  dropout_rate: float = 0.0
  output_project: bool = True
  # Compute dtype. Parameters stay float32 (param_dtype is left at its default)
  # so only the activations and matmuls drop to this precision.
  dtype: jnp.dtype = jnp.float32

  @nn.compact
  def __call__(self, q, k, v, train: bool):
    batch_size, seq_len, _ = q.shape
    # Attention scores are batch_size x seq_len x seq_len
    mask = self.variable(
      "buffers", "mask", lambda: jnp.tril(jnp.ones((seq_len, seq_len))))

    # Get PyTorch-style initializers
    fan_in = q.shape[-1]
    kernel_init, bias_init = pytorch_linear_init(fan_in)

    q_proj = nn.Dense(self.hidden * self.num_heads, use_bias=self.use_bias,
            kernel_init=kernel_init, bias_init=bias_init, dtype=self.dtype)(q)
    k_proj = nn.Dense(self.hidden * self.num_heads, use_bias=self.use_bias,
            kernel_init=kernel_init, bias_init=bias_init, dtype=self.dtype)(k)
    v_proj = nn.Dense(self.hidden * self.num_heads, use_bias=self.use_bias,
            kernel_init=kernel_init, bias_init=bias_init, dtype=self.dtype)(v)

    # projection dimensions: batch_size x seq_len x num_heads x hidden
    q_proj = jnp.reshape(q_proj, (batch_size, seq_len, self.num_heads, self.hidden))
    k_proj = jnp.reshape(k_proj, (batch_size, seq_len, self.num_heads, self.hidden))
    v_proj = jnp.reshape(v_proj, (batch_size, seq_len, self.num_heads, self.hidden))
    # projection dimensions: batch_size x num_heads x seq_len x hidden
    q_proj = jnp.transpose(q_proj, axes=(0, 2, 1, 3))
    k_proj = jnp.transpose(k_proj, axes=(0, 2, 1, 3))
    v_proj = jnp.transpose(v_proj, axes=(0, 2, 1, 3))

    # (batch_size x num_heads x seq_len x hidden) x (batch_size x num_heads x hidden x seq_len)
    # batch_size x num_heads x seq_len x seq_len
    attention_scores = q_proj @ jnp.transpose(k_proj, axes=(0, 1, 3, 2))

    d_k = k_proj.shape[-1]
    # Mask, scale and normalize in float32 even under a half-precision dtype.
    # The softmax sums 512 exponentials per row, which bfloat16's 8-bit mantissa
    # cannot hold accurately; the two big tensors either side of it (the scores
    # and the weights) still live in the compute dtype, so this costs fused
    # intermediates rather than extra HBM traffic.
    masked_attention_scores = jnp.where(
      mask.value[:seq_len, :seq_len], attention_scores.astype(jnp.float32), -jnp.inf)
    attention_weights = nn.softmax(masked_attention_scores / d_k ** 0.5, axis=-1)
    attention_weights = attention_weights.astype(attention_scores.dtype)
    attention_weights = nn.Dropout(self.dropout_rate)(attention_weights, deterministic=not train)
    # batch_size x num_heads x seq_len x hidden -> batch_size x seq_len x num_heads x hidden
    context_weights = jnp.transpose(attention_weights @ v_proj, axes=(0, 2, 1, 3)).reshape(
      batch_size, seq_len, self.num_heads * self.hidden)

    if self.output_project:
      # Output projection uses same fan_in as context_weights
      out_fan_in = self.num_heads * self.hidden
      out_kernel_init, out_bias_init = pytorch_linear_init(out_fan_in)
      return nn.Dense(self.hidden * self.num_heads, dtype=self.dtype,
             kernel_init=out_kernel_init, bias_init=out_bias_init)(context_weights)
    else:
      return context_weights
