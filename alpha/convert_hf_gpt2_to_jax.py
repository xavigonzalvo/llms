"""
Convert HuggingFace GPT2 model weights to JAX checkpoint format.

This script loads a pretrained GPT2 model from HuggingFace and converts its weights
to the checkpoint format used by the JAX chat application.
"""
import pickle
import argparse
from pathlib import Path
import numpy as np
from transformers import GPT2Model
import jax.numpy as jnp


def convert_hf_to_jax_params(hf_model):
    """Convert HuggingFace GPT2 model weights to JAX parameter format.

    Args:
        hf_model: HuggingFace GPT2Model instance

    Returns:
        dict: Trainable parameters in JAX format compatible with chat_jax.py
    """
    trainable_params = {}

    # Token embeddings
    trainable_params['token_embed'] = {
        'embedding': np.array(hf_model.wte.weight.detach().cpu().numpy())
    }

    # Position embeddings
    trainable_params['pos_embed'] = {
        'embedding': np.array(hf_model.wpe.weight.detach().cpu().numpy())
    }

    # Transformer layers
    for i, block in enumerate(hf_model.h):
        layer_params = {}

        # Layer norm 1 (before attention)
        layer_params['layer_norm1'] = {
            'scale': np.array(block.ln_1.weight.detach().cpu().numpy()),
            'bias': np.array(block.ln_1.bias.detach().cpu().numpy())
        }

        # Multi-head attention
        # HF uses a single c_attn projection for Q, K, V concatenated
        c_attn_weight = block.attn.c_attn.weight.detach().cpu().numpy()  # [emb_dim, 3*emb_dim]
        c_attn_bias = block.attn.c_attn.bias.detach().cpu().numpy()  # [3*emb_dim]

        emb_dim = c_attn_weight.shape[0]
        # Split into Q, K, V (each is emb_dim x emb_dim)
        q_weight = c_attn_weight[:, :emb_dim]
        k_weight = c_attn_weight[:, emb_dim:2*emb_dim]
        v_weight = c_attn_weight[:, 2*emb_dim:]

        # Split biases for Q, K, V
        q_bias = c_attn_bias[:emb_dim]
        k_bias = c_attn_bias[emb_dim:2*emb_dim]
        v_bias = c_attn_bias[2*emb_dim:]

        # Output projection
        c_proj_weight = block.attn.c_proj.weight.detach().cpu().numpy()  # [emb_dim, emb_dim]
        c_proj_bias = block.attn.c_proj.bias.detach().cpu().numpy()  # [emb_dim]

        layer_params['mha'] = {
            'Dense_0': {  # Q projection (with bias for HF compatibility)
                'kernel': q_weight,
                'bias': q_bias
            },
            'Dense_1': {  # K projection (with bias for HF compatibility)
                'kernel': k_weight,
                'bias': k_bias
            },
            'Dense_2': {  # V projection (with bias for HF compatibility)
                'kernel': v_weight,
                'bias': v_bias
            },
            'Dense_3': {  # Output projection (with bias)
                'kernel': c_proj_weight,
                'bias': c_proj_bias
            }
        }

        # Layer norm 2 (before FFN)
        layer_params['layer_norm2'] = {
            'scale': np.array(block.ln_2.weight.detach().cpu().numpy()),
            'bias': np.array(block.ln_2.bias.detach().cpu().numpy())
        }

        # Feed-forward network
        # First linear layer (expansion) - HF: [emb_dim, 4*emb_dim]
        c_fc_weight = block.mlp.c_fc.weight.detach().cpu().numpy()
        c_fc_bias = block.mlp.c_fc.bias.detach().cpu().numpy()

        # Second linear layer (projection) - HF: [4*emb_dim, emb_dim]
        c_proj2_weight = block.mlp.c_proj.weight.detach().cpu().numpy()
        c_proj2_bias = block.mlp.c_proj.bias.detach().cpu().numpy()

        layer_params['ffn'] = {
            'Dense_0': {
                'kernel': c_fc_weight,
                'bias': c_fc_bias
            },
            'Dense_1': {
                'kernel': c_proj2_weight,
                'bias': c_proj2_bias
            }
        }

        trainable_params[f'transformers_{i}'] = layer_params

    # Final layer norm
    trainable_params['layer_norm'] = {
        'scale': np.array(hf_model.ln_f.weight.detach().cpu().numpy()),
        'bias': np.array(hf_model.ln_f.bias.detach().cpu().numpy())
    }

    # Output projection (uses token embedding weights in GPT2)
    # Note: GPT2 ties weights between token embedding and output projection
    # Shape: [emb_dim, vocab_size] (transposed from embedding)
    trainable_params['output_proj'] = {
        'kernel': np.array(hf_model.wte.weight.detach().cpu().numpy().T)
    }

    # Return just the trainable params
    # load_checkpoint() will handle wrapping with buffers if needed
    return trainable_params


def main():
    parser = argparse.ArgumentParser(
        description='Convert HuggingFace GPT2 model to JAX checkpoint format'
    )
    parser.add_argument(
        '--model-name',
        type=str,
        default='gpt2',
        help='HuggingFace model name (default: gpt2)'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='checkpoints/checkpoints_gpt2/gpt2_hf_converted.pkl',
        help='Output checkpoint path (default: checkpoints/checkpoints_gpt2/gpt2_hf_converted.pkl)'
    )
    args = parser.parse_args()

    print(f"Loading HuggingFace model: {args.model_name}...")
    hf_model = GPT2Model.from_pretrained(args.model_name)

    print("Converting weights to JAX format...")
    jax_params = convert_hf_to_jax_params(hf_model)

    # Create checkpoint in the expected format
    # Store just the trainable params - load_checkpoint() will handle the structure
    checkpoint = {
        'step': 0,  # Pretrained model, not from training
        'params': jax_params,
        'metrics': {}
    }

    # Ensure output directory exists
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Saving checkpoint to {args.output}...")
    with open(args.output, 'wb') as f:
        pickle.dump(checkpoint, f)

    print("Conversion complete!")
    print("\nModel info:")
    print(f"  Vocab size: {jax_params['token_embed']['embedding'].shape[0]}")
    print(f"  Embedding dim: {jax_params['token_embed']['embedding'].shape[1]}")
    print(f"  Context length: {jax_params['pos_embed']['embedding'].shape[0]}")
    print(f"  Number of layers: {sum(1 for k in jax_params.keys() if k.startswith('transformers_'))}")

    # Get number of heads from the attention structure
    attn_kernel_shape = jax_params['transformers_0']['mha']['Dense_0']['kernel'].shape
    emb_dim = attn_kernel_shape[0]
    # GPT2-small has 12 heads with emb_dim=768
    num_heads = 12 if emb_dim == 768 else (8 if emb_dim == 1024 else 16)
    print(f"  Number of heads: {num_heads} (estimated)")

    print("\nYou can now use this checkpoint with chat_jax.py:")
    print(f"  python chat_jax.py --checkpoint {args.output} --model-name gpt-124m --temperature 1.0")


if __name__ == "__main__":
    main()
