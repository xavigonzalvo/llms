"""Tests for bfloat16 mixed-precision compute.

The contract these pin down: `--dtype` changes only the precision of the
forward pass. Parameters, gradients and the loss stay float32, so a checkpoint
written by a bfloat16 run is byte-compatible with a float32 run and vice versa.
"""

import numpy as np
import jax
import jax.numpy as jnp
import pytest

from lib import model
from lib import model_configs


def _leaf_dtypes(tree):
  return {str(leaf.dtype) for leaf in jax.tree.leaves(tree)}


def _grads(gpt_model, params, inputs, targets, train=False, rng=None):
  def loss_fn(trainable):
    return gpt_model.compute_loss(
      {'params': trainable, 'buffers': params['buffers']},
      inputs, targets, rng, train=train)
  return jax.grad(loss_fn)(params['params'])


class TestConfigDtype:
  """Config plumbing for the compute dtype."""

  def test_defaults_to_float32(self):
    config = model_configs.get_config('gpt-test')
    assert config['dtype'] == 'float32'
    assert model_configs.compute_dtype(config) == jnp.float32

  def test_selects_bfloat16(self):
    config = model_configs.get_config('gpt-test', dtype='bfloat16')
    assert model_configs.compute_dtype(config) == jnp.bfloat16

  def test_rejects_unknown_dtype(self):
    with pytest.raises(ValueError, match='Unknown dtype'):
      model_configs.get_config('gpt-test', dtype='float8')

  def test_returns_a_copy(self):
    """get_config must not hand out the shared module-level dict.

    It now injects a run-specific 'dtype' key, so returning the global would let
    one call's dtype leak into every later one.
    """
    first = model_configs.get_config('gpt-test', dtype='bfloat16')
    second = model_configs.get_config('gpt-test')
    assert first['dtype'] == 'bfloat16'
    assert second['dtype'] == 'float32'
    assert first is not model_configs.GPT_CONFIG_TEST
    assert 'dtype' not in model_configs.GPT_CONFIG_TEST


class TestMixedPrecision:
  """Parameters stay float32; only activations drop to bfloat16."""

  @pytest.fixture
  def batch(self):
    config = model_configs.get_config('gpt-test')
    shape = (2, config['context_length'])
    inputs = jax.random.randint(jax.random.PRNGKey(1), shape, 0,
                                config['vocab_size'], dtype=jnp.int32)
    targets = jax.random.randint(jax.random.PRNGKey(2), shape, 0,
                                 config['vocab_size'], dtype=jnp.int32)
    return inputs, targets

  @pytest.fixture
  def models_and_params(self):
    cfg32 = model_configs.get_config('gpt-test', dtype='float32')
    cfg16 = model_configs.get_config('gpt-test', dtype='bfloat16')
    m32, m16 = model.GPTModel(cfg32), model.GPTModel(cfg16)
    rng = jax.random.PRNGKey(42)
    return m32, m16, model.create_model_params(rng, m32, cfg32)

  def test_params_are_float32_under_bfloat16(self, models_and_params):
    _, m16, _ = models_and_params
    cfg16 = model_configs.get_config('gpt-test', dtype='bfloat16')
    params = model.create_model_params(jax.random.PRNGKey(42), m16, cfg16)
    assert _leaf_dtypes(params['params']) == {'float32'}

  def test_param_tree_is_identical_across_dtypes(self, models_and_params):
    """Checkpoint compatibility: same names, shapes and dtypes either way."""
    m32, m16, params32 = models_and_params
    cfg16 = model_configs.get_config('gpt-test', dtype='bfloat16')
    params16 = model.create_model_params(jax.random.PRNGKey(42), m16, cfg16)
    shapes = lambda t: jax.tree.map(lambda x: (x.shape, x.dtype), t)
    assert shapes(params32) == shapes(params16)
    for a, b in zip(jax.tree.leaves(params32), jax.tree.leaves(params16)):
      np.testing.assert_array_equal(a, b)

  def test_activations_are_bfloat16(self, models_and_params, batch):
    m32, m16, params = models_and_params
    inputs, _ = batch
    assert m32.apply(params, inputs, train=False).dtype == jnp.float32
    assert m16.apply(params, inputs, train=False).dtype == jnp.bfloat16

  def test_loss_is_float32_under_bfloat16(self, models_and_params, batch):
    """The cross-entropy reduces over the whole vocabulary, so it stays fp32."""
    _, m16, params = models_and_params
    inputs, targets = batch
    assert m16.compute_loss(params, inputs, targets, train=False).dtype == jnp.float32

  def test_loss_matches_float32(self, models_and_params, batch):
    m32, m16, params = models_and_params
    inputs, targets = batch
    l32 = float(m32.compute_loss(params, inputs, targets, train=False))
    l16 = float(m16.compute_loss(params, inputs, targets, train=False))
    assert abs(l16 - l32) / l32 < 1e-3

  def test_gradients_are_float32(self, models_and_params, batch):
    """What the optimizer sees must stay float32, or Adam loses small updates."""
    _, m16, params = models_and_params
    inputs, targets = batch
    assert _leaf_dtypes(_grads(m16, params, inputs, targets)) == {'float32'}

  def test_gradients_point_the_same_way(self, models_and_params, batch):
    m32, m16, params = models_and_params
    inputs, targets = batch
    g32 = _grads(m32, params, inputs, targets)
    g16 = _grads(m16, params, inputs, targets)
    # Accumulate in float64: a float32 dot over the flattened gradient loses
    # enough significance to badly understate the agreement.
    dot = n32 = n16 = 0.0
    for a, b in zip(jax.tree.leaves(g32), jax.tree.leaves(g16)):
      a = np.asarray(a, np.float64).ravel()
      b = np.asarray(b, np.float64).ravel()
      dot += float(a @ b)
      n32 += float(a @ a)
      n16 += float(b @ b)
    cosine = dot / (n32 ** 0.5 * n16 ** 0.5)
    assert cosine > 0.99, f'gradient cosine {cosine}'

  def test_dropout_still_applies_under_bfloat16(self, models_and_params, batch):
    _, m16, params = models_and_params
    inputs, _ = batch
    a = m16.apply(params, inputs, train=True,
                  rngs={'dropout': jax.random.PRNGKey(0)})
    b = m16.apply(params, inputs, train=True,
                  rngs={'dropout': jax.random.PRNGKey(1)})
    assert not np.array_equal(np.asarray(a), np.asarray(b))

  def test_no_nan_or_inf(self, models_and_params, batch):
    """The -inf attention mask is a live NaN hazard; bfloat16 must not trip it."""
    _, m16, params = models_and_params
    inputs, targets = batch
    logits = m16.apply(params, inputs, train=False)
    assert jnp.isfinite(logits).all()
    grads = _grads(m16, params, inputs, targets)
    for leaf in jax.tree.leaves(grads):
      assert jnp.isfinite(leaf).all()
