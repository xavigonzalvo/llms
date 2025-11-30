"""Model configuration dictionaries for various GPT architectures."""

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
        "gpt-test": GPT_CONFIG_TEST,
        "gpt-124m-short-context": GPT_CONFIG_124_SHORT_CONTEXT,
        "gpt-124m": GPT_CONFIG_124M,
    }
    # Make sure emb_dim is divisible by num_heads
    for config in configs.values():
        assert config["emb_dim"] % config["num_heads"] == 0, (
            f"emb_dim {config['emb_dim']} not divisible by num_heads {config['num_heads']}"
        )
    return configs[name]
