from flax import linen as nn

from . import attention


class FeedForward(nn.Module):
    hidden: int

    @nn.compact
    def __call__(self, x):
        x = nn.Dense(4 * self.hidden)(x)
        x = nn.gelu(x)
        return nn.Dense(self.hidden)(x)


class Transformer(nn.Module):
    config: dict

    def setup(self):
        super().setup()
        self.layer_norm1 = nn.LayerNorm()
        self.layer_norm2 = nn.LayerNorm()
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
