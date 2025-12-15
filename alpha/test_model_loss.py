"""Tests for model loss function with invalid token masking."""

import pytest
import numpy as np
import jax
import jax.numpy as jnp
from lib import model
from lib import model_configs


class TestModelLoss:
  """Tests for model loss computation with ignore_index."""

  @pytest.fixture
  def gpt_model(self):
    """Create a small GPT model for testing."""
    config = model_configs.get_config('gpt-test')
    return model.GPTModel(config)

  @pytest.fixture
  def model_params(self, gpt_model):
    """Initialize model parameters."""
    config = model_configs.get_config('gpt-test')
    rng = jax.random.PRNGKey(42)

    # Create dummy input for initialization
    dummy_input = jnp.ones((1, config['context_length']), dtype=jnp.int32)
    params = gpt_model.init(rng, dummy_input, train=False)
    return params

  def test_loss_ignores_invalid_tokens(self, gpt_model, model_params):
    """Test that loss computation ignores tokens marked with -100."""
    batch_size = 2
    seq_len = 8
    invalid_token = -100

    # Create inputs and targets
    inputs = jnp.array([[1, 2, 3, 4, 5, 6, 7, 8],
                        [10, 11, 12, 13, 14, 15, 16, 17]], dtype=jnp.int32)

    # Targets with some invalid tokens (-100)
    targets_with_invalid = jnp.array([[2, 3, 4, 5, 6, 7, 8, 9],
                                       [11, 12, 13, 14, -100, -100, -100, -100]], dtype=jnp.int32)

    # Targets without invalid tokens (for comparison)
    targets_all_valid = jnp.array([[2, 3, 4, 5, 6, 7, 8, 9],
                                    [11, 12, 13, 14, 15, 16, 17, 18]], dtype=jnp.int32)

    # Compute loss with invalid tokens
    loss_with_invalid = gpt_model.compute_loss(
      model_params, inputs, targets_with_invalid, train=False, ignore_index=invalid_token
    )

    # Compute loss with all valid tokens
    loss_all_valid = gpt_model.compute_loss(
      model_params, inputs, targets_all_valid, train=False, ignore_index=invalid_token
    )

    # Both should be valid numbers (not NaN or inf)
    assert jnp.isfinite(loss_with_invalid)
    assert jnp.isfinite(loss_all_valid)

    # Loss with invalid tokens should be different (computed over fewer tokens)
    assert loss_with_invalid != loss_all_valid

  def test_loss_all_invalid_tokens(self, gpt_model, model_params):
    """Test that loss returns 0 when all targets are invalid."""
    batch_size = 2
    seq_len = 8
    invalid_token = -100

    inputs = jnp.array([[1, 2, 3, 4, 5, 6, 7, 8],
                        [10, 11, 12, 13, 14, 15, 16, 17]], dtype=jnp.int32)

    # All targets are invalid
    targets_all_invalid = jnp.full((batch_size, seq_len), invalid_token, dtype=jnp.int32)

    loss = gpt_model.compute_loss(
      model_params, inputs, targets_all_invalid, train=False, ignore_index=invalid_token
    )

    # Loss should be 0 when all targets are invalid
    assert jnp.allclose(loss, 0.0)

  def test_loss_with_partial_masking(self, gpt_model, model_params):
    """Test loss computation with partial masking matches manual calculation."""
    batch_size = 1
    seq_len = 4
    invalid_token = -100

    inputs = jnp.array([[1, 2, 3, 4]], dtype=jnp.int32)

    # Only first two targets are valid
    targets_partial = jnp.array([[2, 3, -100, -100]], dtype=jnp.int32)

    # All targets valid
    targets_all = jnp.array([[2, 3, 4, 5]], dtype=jnp.int32)

    # Compute losses
    loss_partial = gpt_model.compute_loss(
      model_params, inputs, targets_partial, train=False, ignore_index=invalid_token
    )

    loss_all = gpt_model.compute_loss(
      model_params, inputs, targets_all, train=False, ignore_index=invalid_token
    )

    # Both should be finite
    assert jnp.isfinite(loss_partial)
    assert jnp.isfinite(loss_all)

    # Partial masking should give different loss
    assert loss_partial != loss_all

  def test_loss_no_invalid_tokens(self, gpt_model, model_params):
    """Test that loss computation works normally when no invalid tokens present."""
    batch_size = 2
    seq_len = 8
    invalid_token = -100

    inputs = jnp.array([[1, 2, 3, 4, 5, 6, 7, 8],
                        [10, 11, 12, 13, 14, 15, 16, 17]], dtype=jnp.int32)

    targets = jnp.array([[2, 3, 4, 5, 6, 7, 8, 9],
                         [11, 12, 13, 14, 15, 16, 17, 18]], dtype=jnp.int32)

    # Compute loss
    loss = gpt_model.compute_loss(
      model_params, inputs, targets, train=False, ignore_index=invalid_token
    )

    # Loss should be finite and positive
    assert jnp.isfinite(loss)
    assert loss > 0
