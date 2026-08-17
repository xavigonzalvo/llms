"""Model configuration dictionaries for various GPT architectures."""

import jax.numpy as jnp

# Dtype used for activations and matmuls. Parameters are always *stored* in
# float32 (see compute_dtype below), so switching this does not change the
# checkpoint format and does not break resuming.
COMPUTE_DTYPES = {
  "float32": jnp.float32,
  "bfloat16": jnp.bfloat16,
  "float16": jnp.float16,
}

DEFAULT_DTYPE = "float32"


def compute_dtype(config: dict):
  """Resolve a config's forward-pass dtype to a jnp dtype.

  Mixed precision here means compute-only: `param_dtype` stays float32
  everywhere, so the optimizer keeps float32 master weights and Flax casts a
  float32 parameter down to this dtype on each use. Casting the parameters
  themselves would lose the small updates that Adam accumulates between steps.
  """
  name = config.get("dtype", DEFAULT_DTYPE)
  if name not in COMPUTE_DTYPES:
    raise ValueError(
      f"Unknown dtype {name!r}, expected one of {sorted(COMPUTE_DTYPES)}")
  return COMPUTE_DTYPES[name]


GPT_CONFIG_TEST = {
  "vocab_size": 50257,
  "context_length": 64,
  "emb_dim": 90,
  "num_heads": 3,
  "num_layers": 2,
  "dropout_rate": 0.1,
  "qkv_bias": False,
}

GPT_CONFIG_124_SHORT_CONTEXT = {
  "vocab_size": 50257,
  "context_length": 512,
  "emb_dim": 768,
  "num_heads": 12,
  "num_layers": 12,
  "dropout_rate": 0.1,
  "qkv_bias": False,
}

GPT_CONFIG_124M = {
  "vocab_size": 50257,
  "context_length": 1024,
  "emb_dim": 768,
  "num_heads": 12,
  "num_layers": 12,
  "dropout_rate": 0.1,
  "qkv_bias": True,  # HuggingFace GPT-2 uses qkv_bias=True
}


def get_config(name: str, dtype: str = DEFAULT_DTYPE) -> dict:
  """Retrieve model configuration by name.

  Returns a copy, so callers can add run-specific keys such as `dtype` without
  mutating the shared module-level dicts.
  """
  configs = {
    "gpt-test": GPT_CONFIG_TEST,
    "gpt-124m-short-context": GPT_CONFIG_124_SHORT_CONTEXT,
    "gpt-124m": GPT_CONFIG_124M,
  }
  # Make sure emb_dim is divisible by num_heads
  for config in configs.values():
    assert config["emb_dim"] % config["num_heads"] == 0, (
      f"emb_dim {config['emb_dim']} not divisible by num_heads {config['num_heads']}"
    )
  config = dict(configs[name])
  config["dtype"] = dtype
  compute_dtype(config)  # Validate early rather than at first forward pass.
  return config
