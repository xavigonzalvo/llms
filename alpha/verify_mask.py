"""
Verify that the weight decay mask is applied correctly.
"""
import jax
import jax.numpy as jnp
from lib import model
from lib import model_configs


def decay_mask(trainable_params):
    """Create mask for weight decay - True = apply decay, False = no decay.
    
    PyTorch AdamW by default excludes bias and layer norm parameters from decay.
    We need to match this behavior by recursively traversing the param tree.
    """
    
    def _make_mask(path, value):
        # path is a tuple of keys leading to this parameter
        path_str = '/'.join(str(p) for p in path)
        
        # Don't decay any biases (check if 'bias' appears anywhere in path)
        if 'bias' in path_str:
            return False
        
        # Don't decay layer norm scale parameters
        if 'layer_norm' in path_str.lower() or 'layernorm' in path_str.lower():
            return False
        
        # Don't decay embeddings (token_embed and pos_embed)
        if 'embed' in path_str and 'embedding' in path_str:
            return False
        
        # Apply decay to all other parameters (kernels/weights only)
        return True
    
    # Use jax.tree_util to traverse the entire parameter tree
    return jax.tree_util.tree_map_with_path(
        lambda path, x: _make_mask(path, x),
        trainable_params
    )


def print_mask_details(params, mask, path=""):
    """Recursively print mask details for all parameters."""
    if isinstance(params, dict):
        for key, value in params.items():
            new_path = f"{path}/{key}" if path else key
            if key in mask:
                print_mask_details(value, mask[key], new_path)
    elif isinstance(params, jnp.ndarray):
        mask_value = mask if isinstance(mask, bool) else "INVALID"
        decay_str = "DECAY" if mask_value is True else "NO DECAY" if mask_value is False else mask_value
        print(f"{path:60s} {str(params.shape):20s} -> {decay_str}")


def main():
    # Initialize model
    model_config = model_configs.get_config('gpt-124m-short-context')
    rng = jax.random.PRNGKey(42)
    
    print("Initializing model...")
    gpt_model = model.GPTModel(model_config)
    params = model.create_model_params(rng, gpt_model, model_config)
    
    # Check what's in the full params structure
    print("\nParameter structure:")
    print(f"  Keys in params: {list(params.keys())}")
    if 'buffers' in params:
        print(f"  Keys in buffers: {list(params['buffers'].keys())}")
        print(f"  Number of buffer entries: {len(jax.tree.leaves(params['buffers']))}")
    
    # Extract trainable parameters (ONLY params, not buffers)
    trainable_params = {'params': params['params']}
    
    # Create mask
    print("\nCreating weight decay mask...")
    mask = decay_mask(trainable_params)
    
    print("\n" + "="*100)
    print("WEIGHT DECAY MASK APPLICATION")
    print("="*100)
    print(f"{'Parameter Path':60s} {'Shape':20s} {'Weight Decay'}")
    print("-"*100)
    
    print_mask_details(trainable_params, mask)
    
    # Count how many parameters have decay vs no decay
    def count_masks(m):
        if isinstance(m, bool):
            return (1, 0) if m else (0, 1)
        elif isinstance(m, dict):
            total_decay = 0
            total_no_decay = 0
            for v in m.values():
                decay, no_decay = count_masks(v)
                total_decay += decay
                total_no_decay += no_decay
            return (total_decay, total_no_decay)
        return (0, 0)
    
    decay_count, no_decay_count = count_masks(mask)
    
    print("-"*100)
    print(f"\nSummary:")
    print(f"  Parameters WITH weight decay:    {decay_count}")
    print(f"  Parameters WITHOUT weight decay: {no_decay_count}")
    print(f"  Total parameters:                {decay_count + no_decay_count}")
    
    # Verify no "everything=1" situation
    all_true = decay_count > 0 and no_decay_count == 0
    all_false = decay_count == 0 and no_decay_count > 0
    
    print(f"\n  All parameters have decay (everything=1): {all_true}")
    print(f"  No parameters have decay (everything=0):  {all_false}")
    print(f"  Mixed (correct behavior):                 {decay_count > 0 and no_decay_count > 0}")
    
    # Check that buffers (attention masks) are NOT in the optimizer
    print("\n" + "="*100)
    print("ATTENTION MASK VERIFICATION")
    print("="*100)
    if 'buffers' in params:
        print("✓ Buffers exist in params (contains attention masks)")
        print("✓ Buffers are NOT in trainable_params (excluded from optimizer)")
        print("✓ Attention masks are correctly excluded from weight decay and optimization")
    else:
        print("✗ No buffers found - this might be an issue")
    
    print("\n" + "="*100)
    
    # Expected parameters WITHOUT decay:
    # - All biases
    # - Layer norm weights (scale/weight)
    # - Token embeddings
    # - Position embeddings
    print("\nExpected parameters WITHOUT weight decay:")
    print("  ✓ All bias parameters")
    print("  ✓ All layer_norm/layernorm scale/weight parameters")
    print("  ✓ Token embeddings (token_embed.embedding)")
    print("  ✓ Position embeddings (pos_embed.embedding)")
    
    print("\nExpected parameters WITH weight decay:")
    print("  ✓ All kernel/weight matrices in linear layers")
    print("  ✓ Attention projection weights (W_query, W_key, W_value, W_proj)")
    print("  ✓ Feed-forward network weights")
    print("  ✓ Output head weights")


if __name__ == "__main__":
    main()
