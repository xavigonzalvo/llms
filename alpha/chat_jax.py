"""
Interactive chat tool for JAX-trained LLM.
Loads a checkpoint and allows interactive conversation with the model.
"""
import pickle
import argparse
from pathlib import Path
import jax
import jax.numpy as jnp

from lib import tokenizer
from lib import model
from lib import model_configs


def load_checkpoint(checkpoint_path):
    """Load a training checkpoint.
    
    Returns params dict with both trainable params and buffers.
    """
    with open(checkpoint_path, 'rb') as f:
        checkpoint = pickle.load(f)
    
    # Check if this is a TrainState-based checkpoint
    params = checkpoint['params']
    
    # If params is just the trainable params (from TrainState),
    # we need to reconstruct the full params dict
    if 'buffers' not in params and 'params' in params:
        # Old format: params = {'params': {...}, 'buffers': {...}}
        full_params = params
    else:
        # New format: checkpoint['params'] is just trainable params from TrainState.params
        # We don't have buffers saved, so we'll need to regenerate them
        full_params = {'params': params, 'buffers': None}
    
    return checkpoint, full_params


def generate_text_with_temperature(model_instance, params, token_ids, 
                                   max_new_tokens, context_length,
                                   temperature=1.0, top_k=None):
    """Generate text with temperature and optional top-k sampling.
    
    Args:
        model_instance: The GPT model instance
        params: Model parameters dict with 'params' and 'buffers'
        token_ids: Starting token IDs (batch_size=1, seq_len)
        max_new_tokens: Number of tokens to generate
        context_length: Maximum context length
        temperature: Sampling temperature (lower = more deterministic)
        top_k: If set, only sample from top k tokens
        
    Returns:
        Generated token IDs
    """
    predicted_token_ids = token_ids
    rng = jax.random.PRNGKey(42)
    
    for _ in range(max_new_tokens):
        # Get logits for last position
        logits = model_instance.apply(params, predicted_token_ids[:, -context_length:], train=False)
        logits = logits[:, -1, :]  # (1, vocab_size)
        
        # Apply temperature
        if temperature != 1.0:
            logits = logits / temperature
        
        # Apply top-k filtering if requested
        if top_k is not None:
            # Get top k logits and their indices
            top_logits, top_indices = jax.lax.top_k(logits[0], top_k)
            # Create mask for top-k
            mask = jnp.full(logits.shape[-1], float('-inf'))
            mask = mask.at[top_indices].set(0.0)
            logits = logits + mask
        
        # Sample from distribution
        rng, sample_rng = jax.random.split(rng)
        new_token_ids = jax.random.categorical(sample_rng, logits, axis=-1)
        new_token_ids = jnp.expand_dims(new_token_ids, axis=-1)
        
        predicted_token_ids = jnp.concatenate([predicted_token_ids, new_token_ids], axis=1)
    
    return predicted_token_ids


def chat_loop(model_instance, params, gpt_tokenizer, config, 
              temperature=0.7, top_k=50, max_tokens=100):
    """Interactive chat loop."""
    context_length = config['context_length']
    
    print("\n" + "="*60)
    print("JAX LLM Chat Tool")
    print("="*60)
    print(f"Model: {config.get('model_name', 'unknown')}")
    print(f"Context length: {context_length}")
    print(f"Temperature: {temperature}")
    print(f"Top-k: {top_k}")
    print(f"Max tokens: {max_tokens}")
    print("\nType your prompt and press Enter to generate text.")
    print("Commands:")
    print("  /temp <value>  - Set temperature (e.g., /temp 0.8)")
    print("  /topk <value>  - Set top-k (e.g., /topk 40)")
    print("  /tokens <value> - Set max tokens (e.g., /tokens 150)")
    print("  /quit or /exit - Exit the chat")
    print("="*60 + "\n")
    
    current_temp = temperature
    current_topk = top_k
    current_max_tokens = max_tokens
    
    while True:
        try:
            user_input = input("You: ").strip()
            
            if not user_input:
                continue
            
            # Handle commands
            if user_input.startswith('/'):
                parts = user_input.split()
                cmd = parts[0].lower()
                
                if cmd in ['/quit', '/exit']:
                    print("\nGoodbye!")
                    break
                elif cmd == '/temp' and len(parts) == 2:
                    try:
                        current_temp = float(parts[1])
                        print(f"Temperature set to {current_temp}")
                    except ValueError:
                        print("Invalid temperature value")
                    continue
                elif cmd == '/topk' and len(parts) == 2:
                    try:
                        current_topk = int(parts[1])
                        print(f"Top-k set to {current_topk}")
                    except ValueError:
                        print("Invalid top-k value")
                    continue
                elif cmd == '/tokens' and len(parts) == 2:
                    try:
                        current_max_tokens = int(parts[1])
                        print(f"Max tokens set to {current_max_tokens}")
                    except ValueError:
                        print("Invalid max tokens value")
                    continue
                else:
                    print("Unknown command")
                    continue
            
            # Generate response
            token_ids = tokenizer.text_to_token_ids(gpt_tokenizer, user_input)
            
            print("\nGenerating", end="", flush=True)
            predicted_token_ids = generate_text_with_temperature(
                model_instance, params, token_ids, 
                current_max_tokens, context_length,
                temperature=current_temp, top_k=current_topk)
            
            generated_text = tokenizer.token_ids_to_text(gpt_tokenizer, predicted_token_ids)
            
            print("\r" + " " * 20 + "\r", end="")  # Clear "Generating..."
            print(f"Model: {generated_text.replace(chr(10), ' ')}\n")
            
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"\nError: {e}")
            continue


def main():
    parser = argparse.ArgumentParser(description='Interactive chat with JAX-trained LLM')
    parser.add_argument('checkpoint', type=str, 
                       help='Path to checkpoint file (e.g., checkpoints/checkpoint_8000.pkl)')
    parser.add_argument('--model-name', type=str, default='gpt-124m-short-context',
                       help='Model configuration name (default: gpt-124m-short-context)')
    parser.add_argument('--temperature', type=float, default=0.7,
                       help='Sampling temperature (default: 0.7)')
    parser.add_argument('--top-k', type=int, default=50,
                       help='Top-k sampling (default: 50)')
    parser.add_argument('--max-tokens', type=int, default=100,
                       help='Maximum tokens to generate (default: 100)')
    args = parser.parse_args()
    
    # Check if checkpoint exists
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        print(f"Error: Checkpoint not found at {checkpoint_path}")
        print("\nAvailable checkpoints:")
        checkpoint_dir = Path('./checkpoints')
        if checkpoint_dir.exists():
            checkpoints = sorted(checkpoint_dir.glob('checkpoint_*.pkl'))
            for cp in checkpoints:
                print(f"  {cp}")
        return
    
    print(f"\nLoading checkpoint from {checkpoint_path}...")
    checkpoint, params = load_checkpoint(checkpoint_path)
    step = checkpoint.get('step', 'unknown')
    
    print(f"Checkpoint loaded (step: {step})")
    
    # Get model config
    model_config = model_configs.get_config(args.model_name)
    
    # Initialize model
    print(f"Initializing {args.model_name}...")
    gpt_model = model.GPTModel(model_config)
    
    # If buffers are missing, regenerate them
    if params['buffers'] is None:
        print("Regenerating attention mask buffers...")
        rng = jax.random.PRNGKey(0)
        full_params = model.create_model_params(rng, gpt_model, model_config)
        # Replace trainable params with loaded ones, keep generated buffers
        params = {'params': params['params'], 'buffers': full_params['buffers']}
    
    # Get tokenizer
    gpt_tokenizer = tokenizer.get_tokenizer()
    
    # Count parameters
    num_params, size_mb = gpt_model.count_trainable_parameters(params)
    print(f"Model parameters: {num_params:,} ({size_mb:.2f} MB)")
    
    # Check JAX devices
    devices = jax.devices()
    print(f"JAX backend: {jax.default_backend()}")
    print(f"Devices: {devices}")
    
    # Start chat loop
    chat_loop(gpt_model, params, gpt_tokenizer, model_config,
              temperature=args.temperature, 
              top_k=args.top_k,
              max_tokens=args.max_tokens)


if __name__ == "__main__":
    main()
