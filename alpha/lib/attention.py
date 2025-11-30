from flax import linen as nn
import jax.numpy as jnp


class CasualAttention(nn.Module):
    hidden: int
    dropout_rate: float = 0.0
    use_bias: bool = False

    @nn.compact
    def __call__(self, q, k, v, train: bool):
        # Attention scores are batch_size x seq_len x seq_len
        mask = self.variable(
            "buffers", "mask", lambda: jnp.tril(jnp.ones((q.shape[1], q.shape[1]))))

        # dimensions: batch_size x seq_len x hidden
        q_proj = nn.Dense(self.hidden, use_bias=self.use_bias)(q)
        k_proj = nn.Dense(self.hidden, use_bias=self.use_bias)(k)
        v_proj = nn.Dense(self.hidden, use_bias=self.use_bias)(v)
        # (batch_size x seq_len x hidden) x (batch_size x hidden x seq_len)
        attention_scores = q_proj @ jnp.transpose(k_proj, axes=(0, 2, 1))
        d_k = k_proj.shape[-1]
        seq_len = q.shape[1]
        masked_attention_scores = jnp.where(mask.value[:seq_len, :seq_len], attention_scores, -jnp.inf)
        attention_weights = nn.softmax(masked_attention_scores / d_k ** 0.5, axis=-1)
        attention_weights = nn.Dropout(self.dropout_rate)(attention_weights, deterministic=not train)
        return attention_weights @ v_proj


class MultiHeadAttentionSequential(nn.Module):
    num_heads: int
    hidden: int
    dropout_rate: float = 0.0
    use_bias: bool = False

    def setup(self):
        self.heads = [CasualAttention(self.hidden, self.dropout_rate, self.use_bias)
                      for _ in range(self.num_heads)]

    @nn.compact
    def __call__(self, q, k, v, train: bool):
        output = [head(q, k, v, train) for head in self.heads]
        return jnp.concatenate(output, axis=-1)


class MultiHeadAttention(nn.Module):
    num_heads: int
    hidden: int
    use_bias: bool = False
    dropout_rate: float = 0.0
    output_project: bool = True

    @nn.compact
    def __call__(self, q, k, v, train: bool):
        batch_size, seq_len, _ = q.shape
        # Attention scores are batch_size x seq_len x seq_len
        mask = self.variable(
            "buffers", "mask", lambda: jnp.tril(jnp.ones((seq_len, seq_len))))

        q_proj = nn.Dense(self.hidden * self.num_heads, use_bias=self.use_bias)(q)
        k_proj = nn.Dense(self.hidden * self.num_heads, use_bias=self.use_bias)(k)
        v_proj = nn.Dense(self.hidden * self.num_heads, use_bias=self.use_bias)(v)

        # projection dimensions: batch_size x seq_len x num_heads x hidden
        q_proj = jnp.reshape(q_proj, (batch_size, seq_len, self.num_heads, self.hidden))
        k_proj = jnp.reshape(k_proj, (batch_size, seq_len, self.num_heads, self.hidden))
        v_proj = jnp.reshape(v_proj, (batch_size, seq_len, self.num_heads, self.hidden))
        # projection dimensions: batch_size x num_heads x seq_len x hidden
        q_proj = jnp.transpose(q_proj, axes=(0, 2, 1, 3))
        k_proj = jnp.transpose(k_proj, axes=(0, 2, 1, 3))
        v_proj = jnp.transpose(v_proj, axes=(0, 2, 1, 3))

        # (batch_size x num_heads x seq_len x hidden) x (batch_size x num_heads x hidden x seq_len)
        # batch_size x num_heads x seq_len x seq_len
        attention_scores = q_proj @ jnp.transpose(k_proj, axes=(0, 1, 3, 2))

        d_k = k_proj.shape[-1]
        masked_attention_scores = jnp.where(mask.value[:seq_len, :seq_len], attention_scores, -jnp.inf)
        attention_weights = nn.softmax(masked_attention_scores / d_k ** 0.5, axis=-1)
        attention_weights = nn.Dropout(self.dropout_rate)(attention_weights, deterministic=not train)
        # batch_size x num_heads x seq_len x hidden -> batch_size x seq_len x num_heads x hidden
        context_weights = jnp.transpose(attention_weights @ v_proj, axes=(0, 2, 1, 3)).reshape(
            batch_size, seq_len, self.num_heads * self.hidden)

        if self.output_project:        
            return nn.Dense(self.hidden * self.num_heads)(context_weights)
        else:
            return context_weights
