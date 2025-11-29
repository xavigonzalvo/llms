"""
Comprehensive test comparing MultiHeadAttention and MultiHeadAttentionSequential

This script demonstrates that:
1. Both implementations have the same architecture (output shapes match)
2. With different random initializations, they produce different outputs
3. With the same weights, they produce identical outputs
"""

import jax
import jax.numpy as jnp
from flax.core import freeze, unfreeze
from lib.attention import MultiHeadAttention, MultiHeadAttentionSequential


def test_different_weights():
    """Test with different random initializations"""
    print("=" * 70)
    print("TEST 1: Different Random Initializations")
    print("=" * 70)
    print()
    
    key = jax.random.PRNGKey(42)
    batch_size, seq_len, input_dim = 2, 4, 8
    num_heads, hidden = 2, 4
    
    # Create input
    key, *subkeys = jax.random.split(key, 4)
    q = jax.random.normal(subkeys[0], (batch_size, seq_len, input_dim))
    k = jax.random.normal(subkeys[1], (batch_size, seq_len, input_dim))
    v = jax.random.normal(subkeys[2], (batch_size, seq_len, input_dim))
    
    # Initialize both models with different seeds
    mha = MultiHeadAttention(num_heads=num_heads, hidden=hidden, use_bias=True)
    mha_seq = MultiHeadAttentionSequential(num_heads=num_heads, hidden=hidden, use_bias=True)
    
    key, *subkeys = jax.random.split(key, 3)
    vars_mha = mha.init(subkeys[0], q, k, v, train=False)
    vars_seq = mha_seq.init(subkeys[1], q, k, v, train=False)
    
    # Forward pass
    out_mha = mha.apply(vars_mha, q, k, v, train=False)
    out_seq = mha_seq.apply(vars_seq, q, k, v, train=False)
    
    print(f"Output shapes match: {out_mha.shape == out_seq.shape}")
    print(f"Expected shape: ({batch_size}, {seq_len}, {num_heads * hidden})")
    print(f"MultiHeadAttention shape: {out_mha.shape}")
    print(f"MultiHeadAttentionSequential shape: {out_seq.shape}")
    print()
    print("With different initializations:")
    print(f"  Outputs are identical: {jnp.allclose(out_mha, out_seq)}")
    print(f"  Max difference: {jnp.max(jnp.abs(out_mha - out_seq)):.6f}")
    print(f"  (This is expected - different weights produce different outputs)")
    print()


def test_same_weights():
    """Test with same weights (copied from sequential to parallel)"""
    print("=" * 70)
    print("TEST 2: Same Weights (Verifying Equivalence)")
    print("=" * 70)
    print()
    
    key = jax.random.PRNGKey(123)
    batch_size, seq_len, input_dim = 3, 6, 12
    num_heads, hidden = 3, 8
    
    # Create input
    key, *subkeys = jax.random.split(key, 4)
    q = jax.random.normal(subkeys[0], (batch_size, seq_len, input_dim))
    k = jax.random.normal(subkeys[1], (batch_size, seq_len, input_dim))
    v = jax.random.normal(subkeys[2], (batch_size, seq_len, input_dim))
    
    print(f"Configuration:")
    print(f"  Batch size: {batch_size}, Seq length: {seq_len}, Input dim: {input_dim}")
    print(f"  Num heads: {num_heads}, Hidden per head: {hidden}")
    print()
    
    # Initialize sequential model
    mha_seq = MultiHeadAttentionSequential(num_heads=num_heads, hidden=hidden, dropout_rate=0.0, use_bias=True)
    key, subkey = jax.random.split(key)
    vars_seq = mha_seq.init(subkey, q, k, v, train=False)
    
    # Initialize parallel model
    mha = MultiHeadAttention(num_heads=num_heads, hidden=hidden, dropout_rate=0.0, use_bias=True, output_project=False)
    key, subkey = jax.random.split(key)
    vars_mha = mha.init(subkey, q, k, v, train=False)
    
    # Copy weights from sequential to parallel
    vars_mha_unfreeze = unfreeze(vars_mha)
    seq_params = vars_seq['params']
    head_keys = [k for k in sorted(seq_params.keys()) if k.startswith('heads_')]
    
    for proj_idx, proj_name in enumerate(['Dense_0', 'Dense_1', 'Dense_2']):
        kernels = [seq_params[hk][proj_name]['kernel'] for hk in head_keys]
        
        vars_mha_unfreeze['params'][proj_name]['kernel'] = jnp.concatenate(kernels, axis=-1)
        
        # Only copy bias if it exists (when use_bias=True)
        if 'bias' in seq_params[head_keys[0]][proj_name]:
            biases = [seq_params[hk][proj_name]['bias'] for hk in head_keys]
            vars_mha_unfreeze['params'][proj_name]['bias'] = jnp.concatenate(biases, axis=-1)
    
    vars_mha_shared = freeze(vars_mha_unfreeze)
    
    # Forward pass with shared weights
    out_seq = mha_seq.apply(vars_seq, q, k, v, train=False)
    out_mha = mha.apply(vars_mha_shared, q, k, v, train=False)
    
    # Check equivalence
    are_equal = jnp.allclose(out_mha, out_seq, rtol=1e-6, atol=1e-6)
    max_diff = jnp.max(jnp.abs(out_mha - out_seq))
    mean_diff = jnp.mean(jnp.abs(out_mha - out_seq))
    
    print("Results:")
    print(f"  Output shapes: {out_mha.shape} vs {out_seq.shape}")
    print(f"  Outputs are equivalent: {are_equal}")
    print(f"  Max absolute difference: {max_diff:.15f}")
    print(f"  Mean absolute difference: {mean_diff:.15f}")
    print()
    
    if are_equal:
        print("✓ SUCCESS: Both implementations produce IDENTICAL outputs with same weights!")
    else:
        print("✗ FAILURE: Outputs differ")
        print("\nFirst few values comparison:")
        print(f"Sequential: {out_seq[0, 0, :5]}")
        print(f"Parallel:   {out_mha[0, 0, :5]}")
    print()


def test_attention_properties():
    """Test that both implementations respect attention properties"""
    print("=" * 70)
    print("TEST 3: Attention Properties")
    print("=" * 70)
    print()
    
    key = jax.random.PRNGKey(999)
    batch_size, seq_len, input_dim = 1, 5, 8
    num_heads, hidden = 2, 4
    
    # Create input
    key, *subkeys = jax.random.split(key, 4)
    q = jax.random.normal(subkeys[0], (batch_size, seq_len, input_dim))
    k = jax.random.normal(subkeys[1], (batch_size, seq_len, input_dim))
    v = jax.random.normal(subkeys[2], (batch_size, seq_len, input_dim))
    
    # Test both models
    for name, model_cls in [("MultiHeadAttentionSequential", MultiHeadAttentionSequential),
                            ("MultiHeadAttention", MultiHeadAttention)]:
        model = model_cls(num_heads=num_heads, hidden=hidden, use_bias=True)
        key, subkey = jax.random.split(key)
        variables = model.init(subkey, q, k, v, train=False)
        output = model.apply(variables, q, k, v, train=False)
        
        print(f"{name}:")
        print(f"  Input shape: {q.shape}")
        print(f"  Output shape: {output.shape}")
        print(f"  Output is finite: {jnp.all(jnp.isfinite(output))}")
        print(f"  Output range: [{jnp.min(output):.4f}, {jnp.max(output):.4f}]")
        print()


if __name__ == "__main__":
    print()
    print("╔" + "═" * 68 + "╗")
    print("║" + " " * 10 + "Multi-Head Attention Implementation Comparison" + " " * 12 + "║")
    print("╚" + "═" * 68 + "╝")
    print()
    
    test_different_weights()
    test_same_weights()
    test_attention_properties()
    
    print("=" * 70)
    print("All tests completed!")
    print("=" * 70)
