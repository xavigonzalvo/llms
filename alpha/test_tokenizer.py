"""Tests for tokenizer utilities."""

import pytest
import jax.numpy as jnp
from lib.tokenizer import get_tokenizer, text_to_token_ids, token_ids_to_text


class TestGetTokenizer:
    """Tests for get_tokenizer function."""
    
    def test_get_tokenizer_returns_gpt2_encoding(self):
        """Test that get_tokenizer returns a valid tokenizer."""
        tokenizer = get_tokenizer("gpt2")
        assert tokenizer is not None
        assert hasattr(tokenizer, 'encode')
        assert hasattr(tokenizer, 'decode')
    
    def test_get_tokenizer_with_different_model_name(self):
        """Test that get_tokenizer always returns gpt2 encoding regardless of model name."""
        tokenizer1 = get_tokenizer("gpt2")
        tokenizer2 = get_tokenizer("different-model")
        # Both should return the same encoding since implementation always uses gpt2
        assert tokenizer1.name == tokenizer2.name == "gpt2"


class TestTextToTokenIds:
    """Tests for text_to_token_ids function."""
    
    def test_simple_text_encoding(self):
        """Test encoding simple text."""
        tokenizer = get_tokenizer("gpt2")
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
    
    def test_empty_string_encoding(self):
        """Test encoding empty string."""
        tokenizer = get_tokenizer("gpt2")
        text = ""
        token_ids = text_to_token_ids(tokenizer, text)
        
        assert isinstance(token_ids, jnp.ndarray)
        assert token_ids.shape[0] == 1
        assert token_ids.shape[1] == 0
    
    def test_special_token_encoding(self):
        """Test encoding with special tokens."""
        tokenizer = get_tokenizer("gpt2")
        text = "<|endoftext|>"
        token_ids = text_to_token_ids(tokenizer, text)
        
        assert isinstance(token_ids, jnp.ndarray)
        assert token_ids.shape[0] == 1
        assert token_ids.shape[1] == 1  # Should encode as single token
    
    def test_long_text_encoding(self):
        """Test encoding longer text."""
        tokenizer = get_tokenizer("gpt2")
        text = "The quick brown fox jumps over the lazy dog. " * 10
        token_ids = text_to_token_ids(tokenizer, text)
        
        assert isinstance(token_ids, jnp.ndarray)
        assert token_ids.shape[0] == 1
        assert token_ids.shape[1] > 10  # Should have many tokens


class TestTokenIdsToText:
    """Tests for token_ids_to_text function."""
    
    def test_simple_decoding(self):
        """Test decoding simple token IDs."""
        tokenizer = get_tokenizer("gpt2")
        text = "Hello, world!"
        
        # Encode then decode
        token_ids = text_to_token_ids(tokenizer, text)
        decoded_text = token_ids_to_text(tokenizer, token_ids)
        
        assert decoded_text == text
    
    def test_empty_token_ids(self):
        """Test decoding empty token IDs."""
        tokenizer = get_tokenizer("gpt2")
        token_ids = jnp.array([[]], dtype=jnp.int32)
        
        decoded_text = token_ids_to_text(tokenizer, token_ids)
        assert decoded_text == ""
    
    def test_special_token_decoding(self):
        """Test decoding special tokens."""
        tokenizer = get_tokenizer("gpt2")
        text = "<|endoftext|>"
        
        token_ids = text_to_token_ids(tokenizer, text)
        decoded_text = token_ids_to_text(tokenizer, token_ids)
        
        assert decoded_text == text
    
    def test_unicode_text(self):
        """Test encoding and decoding unicode text."""
        tokenizer = get_tokenizer("gpt2")
        text = "Hello 世界! 🌍"
        
        token_ids = text_to_token_ids(tokenizer, text)
        decoded_text = token_ids_to_text(tokenizer, token_ids)
        
        assert decoded_text == text


class TestRoundTrip:
    """Tests for round-trip encoding and decoding."""
    
    def test_roundtrip_various_texts(self):
        """Test that encoding then decoding preserves text."""
        tokenizer = get_tokenizer("gpt2")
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
    
    def test_roundtrip_with_manual_token_ids(self):
        """Test decoding manually created token IDs."""
        tokenizer = get_tokenizer("gpt2")
        
        # Create token IDs for "Hello"
        manual_ids = jnp.array([[15496]], dtype=jnp.int32)  # Token ID for "Hello"
        decoded_text = token_ids_to_text(tokenizer, manual_ids)
        
        # Should decode to "Hello"
        assert "Hello" in decoded_text or "hello" in decoded_text.lower()


class TestTokenizerProperties:
    """Tests for tokenizer properties and edge cases."""
    
    def test_token_ids_are_valid_integers(self):
        """Test that token IDs are valid integers."""
        tokenizer = get_tokenizer("gpt2")
        text = "Test text"
        token_ids = text_to_token_ids(tokenizer, text)
        
        # Check all values are non-negative
        assert jnp.all(token_ids >= 0)
        # Check all values are within vocabulary size (GPT-2 has 50257 tokens)
        assert jnp.all(token_ids < 50257)
    
    def test_batch_dimension_consistency(self):
        """Test that batch dimension is always present and equals 1."""
        tokenizer = get_tokenizer("gpt2")
        texts = ["short", "a much longer text with more words", ""]
        
        for text in texts:
            token_ids = text_to_token_ids(tokenizer, text)
            assert token_ids.shape[0] == 1, f"Batch dimension should be 1 for text: {text}"
    
    def test_dtype_consistency(self):
        """Test that dtype is always int32."""
        tokenizer = get_tokenizer("gpt2")
        texts = ["text1", "text2", "text3"]
        
        for text in texts:
            token_ids = text_to_token_ids(tokenizer, text)
            assert token_ids.dtype == jnp.int32


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
