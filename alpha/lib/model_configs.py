"""Model configuration dictionaries for various GPT architectures."""

GPT_CONFIG_124_SHORT_CONTEXT = {
    "vocab_size": 50257,
    "context_length": 256,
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
    "qkv_bias": False,
}


def get_config(name: str) -> dict:
    """Retrieve model configuration by name."""
    configs = {
        "gpt-124m-short": GPT_CONFIG_124_SHORT_CONTEXT,
        "gpt-124m": GPT_CONFIG_124M,
    }
    return configs[name]
