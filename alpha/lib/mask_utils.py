"""Create decay mask function for optimizer."""

import jax


def decay_mask(trainable_params):
  """Create mask for weight decay - True = apply decay, False = no decay.

  PyTorch AdamW by default excludes bias and layer norm parameters from decay.
  We need to match this behavior by recursively traversing the param tree.
  """
  def _make_mask(path, value):
    # path is a tuple of keys leading to this parameter
    path_str = '/'.join(str(p) for p in path)

    # Don't decay any biases (check if 'bias' appears anywhere in path)
    if 'bias' in path_str:
      return False

    # Don't decay layer norm scale parameters
    if 'layer_norm' in path_str.lower() or 'layernorm' in path_str.lower():
      return False

    # Don't decay embeddings (token_embed and pos_embed)
    if 'embed' in path_str and 'embedding' in path_str:
      return False

    # Apply decay to all other parameters (kernels/weights only)
    return True

  # Use jax.tree_util to traverse the entire parameter tree
  return jax.tree_util.tree_map_with_path(
    lambda path, x: _make_mask(path, x),
    trainable_params
  )
