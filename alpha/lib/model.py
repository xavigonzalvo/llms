from flax import linen as nn
import jax.numpy as jnp

from . import transformer


class GPTModel(nn.Module):
    config: dict

    def setup(self):
        super().setup()
        self.token_embed = nn.Embed(
            num_embeddings=self.config["vocab_size"],
            features=self.config["emb_dim"])
        self.pos_embed = nn.Embed(
            num_embeddings=self.config["context_length"],
            features=self.config["emb_dim"])
        self.transformers = [
            transformer.Transformer(self.config)
            for _ in range(self.config["num_layers"])]
        self.dropout = nn.Dropout(self.config["dropout_rate"])
        self.layer_norm = nn.LayerNorm()
        self.output_proj = nn.Dense(self.config["vocab_size"], use_bias=False)
    
    def __call__(self, x, train: bool):
        batch_size, seq_len = x.shape
        token_embeds = self.token_embed(x)
        pos_embeds = self.pos_embed(jnp.arange(seq_len))
        out = token_embeds + pos_embeds
        out = self.dropout(out, deterministic=not train)
        for transformer_layer in self.transformers:
            out = transformer_layer(out, train)
        out = self.layer_norm(out)
        return self.output_proj(out)
