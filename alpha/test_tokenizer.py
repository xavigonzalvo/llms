"""Tests for tokenizer utilities."""

import pytest
import jax.numpy as jnp
from lib.tokenizer import get_tokenizer, text_to_token_ids, token_ids_to_text


@pytest.fixture
def tokenizer():
  """Create a tokenizer for testing."""
  return get_tokenizer()


class TestGetTokenizer:
  """Tests for get_tokenizer function."""

  def test_get_tokenizer_returns_gpt2_encoding(self, tokenizer):
    """Test that get_tokenizer returns a valid tokenizer."""
    assert tokenizer is not None
    assert hasattr(tokenizer, 'encode')
    assert hasattr(tokenizer, 'decode')
    assert tokenizer.name == "gpt2"

  def test_get_tokenizer_is_stable(self):
    """Test that repeated calls return the same encoding."""
    assert get_tokenizer().name == get_tokenizer().name == "gpt2"


class TestTextToTokenIds:
  """Tests for text_to_token_ids function."""

  def test_simple_text_encoding(self, tokenizer):
    """Test encoding simple text."""
    text = "Hello, world!"
    token_ids = text_to_token_ids(tokenizer, text)

    # Check return type
    assert isinstance(token_ids, jnp.ndarray)
    # Check dtype
    assert token_ids.dtype == jnp.int32
    # Check shape has batch dimension
    assert len(token_ids.shape) == 2
    assert token_ids.shape[0] == 1
    # Check it has tokens
    assert token_ids.shape[1] > 0

  def test_empty_string_encoding(self, tokenizer):
    """Test encoding empty string."""
    text = ""
    token_ids = text_to_token_ids(tokenizer, text)

    assert isinstance(token_ids, jnp.ndarray)
    assert token_ids.shape[0] == 1
    assert token_ids.shape[1] == 0

  def test_special_token_encoding(self, tokenizer):
    """Test encoding with special tokens."""
    text = "<|endoftext|>"
    token_ids = text_to_token_ids(tokenizer, text)

    assert isinstance(token_ids, jnp.ndarray)
    assert token_ids.shape[0] == 1
    assert token_ids.shape[1] == 1  # Should encode as single token

  def test_long_text_encoding(self, tokenizer):
    """Test encoding longer text."""
    text = "The quick brown fox jumps over the lazy dog. " * 10
    token_ids = text_to_token_ids(tokenizer, text)

    assert isinstance(token_ids, jnp.ndarray)
    assert token_ids.shape[0] == 1
    assert token_ids.shape[1] > 10  # Should have many tokens


class TestTokenIdsToText:
  """Tests for token_ids_to_text function."""

  def test_simple_decoding(self, tokenizer):
    """Test decoding simple token IDs."""
    text = "Hello, world!"

    # Encode then decode
    token_ids = text_to_token_ids(tokenizer, text)
    decoded_text = token_ids_to_text(tokenizer, token_ids)

    assert decoded_text == text

  def test_empty_token_ids(self, tokenizer):
    """Test decoding empty token IDs."""
    token_ids = jnp.array([[]], dtype=jnp.int32)

    decoded_text = token_ids_to_text(tokenizer, token_ids)
    assert decoded_text == ""

  def test_special_token_decoding(self, tokenizer):
    """Test decoding special tokens."""
    text = "<|endoftext|>"

    token_ids = text_to_token_ids(tokenizer, text)
    decoded_text = token_ids_to_text(tokenizer, token_ids)

    assert decoded_text == text

  def test_unicode_text(self, tokenizer):
    """Test encoding and decoding unicode text."""
    text = "Hello 世界! 🌍"

    token_ids = text_to_token_ids(tokenizer, text)
    decoded_text = token_ids_to_text(tokenizer, token_ids)

    assert decoded_text == text


class TestRoundTrip:
  """Tests for round-trip encoding and decoding."""

  def test_roundtrip_various_texts(self, tokenizer):
    """Test that encoding then decoding preserves text."""
    test_texts = [
      "Simple text",
      "Text with numbers: 123, 456, 789",
      "Text with punctuation!!! ???",
      "Text\nwith\nnewlines",
      "Text\twith\ttabs",
      "CamelCase and snake_case and kebab-case",
      "   Leading and trailing spaces   ",
    ]

    for text in test_texts:
      token_ids = text_to_token_ids(tokenizer, text)
      decoded_text = token_ids_to_text(tokenizer, token_ids)
      assert decoded_text == text, f"Failed for text: {text}"

  def test_roundtrip_with_manual_token_ids(self, tokenizer):
    """Test decoding manually created token IDs."""
    # Create token IDs for "Hello"
    manual_ids = jnp.array([[15496]], dtype=jnp.int32)  # Token ID for "Hello"
    decoded_text = token_ids_to_text(tokenizer, manual_ids)

    # Should decode to "Hello"
    assert "Hello" in decoded_text or "hello" in decoded_text.lower()


class TestTokenizerProperties:
  """Tests for tokenizer properties and edge cases."""

  def test_token_ids_are_valid_integers(self, tokenizer):
    """Test that token IDs are valid integers."""
    text = "Test text"
    token_ids = text_to_token_ids(tokenizer, text)

    # Check all values are non-negative
    assert jnp.all(token_ids >= 0)
    # Check all values are within vocabulary size (GPT-2 has 50257 tokens)
    assert jnp.all(token_ids < 50257)

  def test_batch_dimension_consistency(self, tokenizer):
    """Test that batch dimension is always present and equals 1."""
    texts = ["short", "a much longer text with more words", ""]

    for text in texts:
      token_ids = text_to_token_ids(tokenizer, text)
      assert token_ids.shape[0] == 1, f"Batch dimension should be 1 for text: {text}"

  def test_dtype_consistency(self, tokenizer):
    """Test that dtype is always int32."""
    texts = ["text1", "text2", "text3"]

    for text in texts:
      token_ids = text_to_token_ids(tokenizer, text)
      assert token_ids.dtype == jnp.int32


if __name__ == "__main__":
  pytest.main([__file__, "-v"])
