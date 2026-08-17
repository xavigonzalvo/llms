from flax import linen as nn
import jax
import jax.numpy as jnp
import optax

from . import model_configs
from . import transformer


def pytorch_linear_init(fan_in):
  """Create initializers matching PyTorch's nn.Linear default initialization.

  PyTorch uses uniform initialization: U(-bound, bound) where bound = 1/sqrt(fan_in)
  for both weights and biases.

  Returns:
    tuple: (kernel_init, bias_init)
  """
  bound = 1.0 / jnp.sqrt(fan_in)

  # Create uniform distribution on [-bound, bound]
  def shifted_kernel_init(key, shape, dtype=jnp.float32):
    return jax.random.uniform(key, shape, dtype, minval=-bound, maxval=bound)

  def shifted_bias_init(key, shape, dtype=jnp.float32):
    return jax.random.uniform(key, shape, dtype, minval=-bound, maxval=bound)

  return shifted_kernel_init, shifted_bias_init


class GPTModel(nn.Module):
  config: dict

  def setup(self):
    super().setup()
    dtype = model_configs.compute_dtype(self.config)
    # Use normal(stddev=1.0) to match PyTorch's nn.Embedding default initialization
    self.token_embed = nn.Embed(
      num_embeddings=self.config["vocab_size"],
      features=self.config["emb_dim"],
      embedding_init=nn.initializers.normal(stddev=1.0),
      dtype=dtype)
    self.pos_embed = nn.Embed(
      num_embeddings=self.config["context_length"],
      features=self.config["emb_dim"],
      embedding_init=nn.initializers.normal(stddev=1.0),
      dtype=dtype)
    self.transformers = [
      transformer.Transformer(self.config)
      for _ in range(self.config["num_layers"])]
    self.dropout = nn.Dropout(self.config["dropout_rate"])
    self.layer_norm = nn.LayerNorm(epsilon=1e-5, dtype=dtype)
    # Output projection with PyTorch-style initialization
    fan_in = self.config["emb_dim"]
    kernel_init, _ = pytorch_linear_init(fan_in)
    self.output_proj = nn.Dense(self.config["vocab_size"], use_bias=False,
                  kernel_init=kernel_init, dtype=dtype)

  def __call__(self, x, train: bool):
    """Forward pass.

    Output: (batch_size, seq_len, vocab_size)
    """
    _, seq_len = x.shape
    token_embeds = self.token_embed(x)
    pos_embeds = self.pos_embed(jnp.arange(seq_len))
    out = token_embeds + pos_embeds
    out = self.dropout(out, deterministic=not train)
    for transformer_layer in self.transformers:
      out = transformer_layer(out, train)
    out = self.layer_norm(out)
    return self.output_proj(out)

  def compute_loss(self, params, inputs, targets, dropout_rng=None, train=True, ignore_index=-100):
    """Compute cross-entropy loss for language modeling.

    Args:
      params: Model parameters
      inputs: Input token IDs [batch_size, seq_len]
      targets: Target token IDs [batch_size, seq_len]
      dropout_rng: Random key for dropout (only needed when train=True)
      train: Whether in training mode (enables dropout)
      ignore_index: Target value to ignore in loss computation (default: -100)

    Returns:
      Loss scalar value
    """
    if train:
      logits = self.apply(params, inputs, train=True, rngs={'dropout': dropout_rng})
    else:
      logits = self.apply(params, inputs, train=False)
    # Flatten batch and sequence dimensions. The loss runs in float32 even when
    # the forward pass is bfloat16: the cross-entropy reduces over 50257 logits
    # per token, which is far past what an 8-bit mantissa can sum accurately.
    # This does not force the matmuls back to float32 -- the cotangent flowing
    # back into output_proj is cast down again by the transpose of this cast.
    logits_flat = logits.reshape(-1, logits.shape[-1]).astype(jnp.float32)
    targets_flat = targets.reshape(-1)

    # Create mask for valid targets (ignore ignore_index tokens)
    valid_mask = targets_flat != ignore_index

    # Compute cross-entropy loss only for valid targets
    loss = optax.softmax_cross_entropy_with_integer_labels(logits_flat, targets_flat)

    # Apply mask and compute mean only over valid tokens
    masked_loss = jnp.where(valid_mask, loss, 0.0)
    num_valid = jnp.sum(valid_mask)

    # Avoid division by zero
    return jnp.where(num_valid > 0, jnp.sum(masked_loss) / num_valid, 0.0)

  def count_trainable_parameters(self, params) -> tuple[int, float]:
    """Count trainable parameters excluding token_embed and output_proj.

    Args:
      params: The model parameters (from model.init())

    Returns:
      tuple: (total_params, size_in_megabytes)
        - total_params: Total number of trainable parameters (excluding embeddings and output projection)
        - size_in_megabytes: Size in MB based on actual parameter dtypes
    """
    total = 0
    total_bytes = 0
    for key, value in params['params'].items():
      if key not in ['output_proj']:
        for x in jax.tree.leaves(value):
          total += x.size
          total_bytes += x.nbytes
    size_mb = total_bytes / (1024 ** 2)
    return total, size_mb


def create_model_params(rng, model, config) -> dict:
  """Create and initialize model parameters.

  Note: To match PyTorch initialization, use jax.random.PRNGKey(123)
  as PyTorch uses torch.manual_seed(123) in the reference implementation.
  """
  dummy_input = jnp.zeros((1, config["context_length"]), dtype=jnp.int32)
  params = model.init(rng, dummy_input, train=False)
  return params
