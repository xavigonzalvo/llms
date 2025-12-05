from flax import linen as nn
import jax.numpy as jnp

from . import attention


def pytorch_linear_init(fan_in):
    """Create initializers matching PyTorch's nn.Linear default initialization."""
    import jax
    bound = 1.0 / jnp.sqrt(fan_in)
    
    def shifted_kernel_init(key, shape, dtype=jnp.float32):
        return jax.random.uniform(key, shape, dtype, minval=-bound, maxval=bound)
    
    def shifted_bias_init(key, shape, dtype=jnp.float32):
        return jax.random.uniform(key, shape, dtype, minval=-bound, maxval=bound)
    
    return shifted_kernel_init, shifted_bias_init


class FeedForward(nn.Module):
    hidden: int

    @nn.compact
    def __call__(self, x):
        fan_in = x.shape[-1]
        kernel_init1, bias_init1 = pytorch_linear_init(fan_in)
        x = nn.Dense(4 * self.hidden, kernel_init=kernel_init1, bias_init=bias_init1)(x)
        x = nn.gelu(x)
        kernel_init2, bias_init2 = pytorch_linear_init(4 * self.hidden)
        return nn.Dense(self.hidden, kernel_init=kernel_init2, bias_init=bias_init2)(x)


class Transformer(nn.Module):
    config: dict

    def setup(self):
        super().setup()
        self.layer_norm1 = nn.LayerNorm(epsilon=1e-5)
        self.layer_norm2 = nn.LayerNorm(epsilon=1e-5)
        mha_hidden_dim = self.config["emb_dim"] // self.config["num_heads"]
        self.mha =  attention.MultiHeadAttention(num_heads=self.config["num_heads"],
                                                 hidden=mha_hidden_dim,
                                                 use_bias=self.config["qkv_bias"],
                                                 dropout_rate=self.config["dropout_rate"])
        self.dropout = nn.Dropout(self.config["dropout_rate"])
        self.ffn = FeedForward(self.config["emb_dim"])

    def __call__(self, x, train: bool):
        out = self.layer_norm1(x)
        out = self.mha(out, out, out, train)
        out = self.dropout(out, deterministic=not train)
        out1 = out + x
        out2 = self.layer_norm2(out1)
        out2 = self.ffn(out2)
        out2 = self.dropout(out2, deterministic=not train)
        return out2 + out1
