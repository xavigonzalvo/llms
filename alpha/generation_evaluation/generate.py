"""
Generate text sequences from a checkpoint and save to JSON.
This allows generation to be done separately from comparison.
"""
import pickle
import argparse
import json
from pathlib import Path
from datetime import datetime
import jax
import jax.numpy as jnp
import sys

# Add parent directory to path to import lib
sys.path.insert(0, str(Path(__file__).parent.parent))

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


def generate_text(model_instance, params, gpt_tokenizer, config,
                  prompt, temperature, max_tokens, rng):
    """Generate text with specific parameters."""
    context_length = config['context_length']

    # Create generator
    generator = tokenizer.build_generator(
        model_instance,
        max_new_tokens=max_tokens,
        context_length=context_length,
        temperature=temperature
    )

    # Convert prompt to token IDs
    token_ids = tokenizer.text_to_token_ids(gpt_tokenizer, prompt)

    # Generate
    rng, gen_rng = jax.random.split(rng)
    predicted_token_ids = generator(params['params'], params['buffers'], token_ids, gen_rng)

    # Convert back to text
    generated_text = tokenizer.token_ids_to_text(gpt_tokenizer, predicted_token_ids)

    return generated_text, rng


def main():
    parser = argparse.ArgumentParser(description='Generate text from checkpoint and save to JSON')
    parser.add_argument('checkpoint_path', type=str,
                       help='Path to checkpoint file or directory')
    parser.add_argument('--output', type=str, required=True,
                       help='Output JSON file path')
    parser.add_argument('--model-name', type=str, default='gpt-124m-short-context',
                       help='Model configuration name (default: gpt-124m-short-context)')
    parser.add_argument('--prompts', type=str, nargs='+',
                       default=[
                           "The future of artificial intelligence is",
                           "Once upon a time in a distant land",
                           "The most important discovery in science was",
                           "In the year 2050, humanity will",
                           "The secret to happiness is"
                       ],
                       help='List of prompts to test')
    parser.add_argument('--prompts-file', type=str,
                       help='File containing prompts (one per line)')
    parser.add_argument('--max-tokens', type=int, default=50,
                       help='Maximum tokens to generate (default: 50)')
    parser.add_argument('--temperature', type=float, default=0.7,
                       help='Sampling temperature (default: 0.7)')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed (default: 42)')
    parser.add_argument('--model-label', type=str, default=None,
                       help='Label for this model (e.g., "trained", "gpt2"). If not provided, uses checkpoint name')
    args = parser.parse_args()

    # Load prompts from file if specified
    if args.prompts_file:
        prompts_file = Path(args.prompts_file)
        if prompts_file.exists():
            with open(prompts_file, 'r') as f:
                prompts = [line.strip() for line in f if line.strip()]
            print(f"Loaded {len(prompts)} prompts from {prompts_file}")
        else:
            print(f"Error: Prompts file not found at {prompts_file}")
            return
    else:
        prompts = args.prompts

    # Handle checkpoint path - could be file or directory
    checkpoint_path = Path(args.checkpoint_path)

    if checkpoint_path.is_dir():
        # Find the latest checkpoint in the directory
        checkpoints = list(checkpoint_path.glob('checkpoint_*.pkl'))
        if not checkpoints:
            print(f"Error: No checkpoints found in {checkpoint_path}")
            return

        # Sort by step number (extracted from filename) to get the latest
        def get_step_number(path):
            return int(path.stem.split('_')[1])

        checkpoints = sorted(checkpoints, key=get_step_number)
        checkpoint_path = checkpoints[-1]
        print(f"Using latest checkpoint: {checkpoint_path}")
    elif not checkpoint_path.exists():
        print(f"Error: Checkpoint not found at {checkpoint_path}")
        return

    # Load checkpoint
    print(f"\nLoading checkpoint from {checkpoint_path}...")
    checkpoint, params = load_checkpoint(checkpoint_path)
    step = checkpoint.get('step', 'unknown')
    print(f"Checkpoint loaded (step: {step})")

    # Determine model label
    if args.model_label:
        model_label = args.model_label
    else:
        model_label = checkpoint_path.stem

    # Get model config
    model_config = model_configs.get_config(args.model_name)

    # Initialize model
    print(f"Initializing {args.model_name}...")
    gpt_model = model.GPTModel(model_config)

    # Regenerate buffers if needed
    if params['buffers'] is None:
        print("Regenerating attention mask buffers...")
        rng = jax.random.PRNGKey(0)
        full_params = model.create_model_params(rng, gpt_model, model_config)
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

    # Initialize random key
    rng = jax.random.PRNGKey(args.seed)

    # Generate for each prompt
    print(f"\nGenerating {len(prompts)} sequences...")
    results = []

    for i, prompt in enumerate(prompts, 1):
        print(f"  {i}/{len(prompts)}: {prompt[:50]}...")

        generated_text, rng = generate_text(
            gpt_model, params, gpt_tokenizer, model_config,
            prompt, args.temperature, args.max_tokens, rng
        )

        results.append({
            "prompt": prompt,
            "generated_text": generated_text
        })

    # Create output data
    output_data = {
        "metadata": {
            "checkpoint_path": str(checkpoint_path),
            "model_label": model_label,
            "step": step,
            "model_name": args.model_name,
            "temperature": args.temperature,
            "max_tokens": args.max_tokens,
            "seed": args.seed,
            "num_params": num_params,
            "timestamp": datetime.now().isoformat()
        },
        "generations": results
    }

    # Save to JSON
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w') as f:
        json.dump(output_data, f, indent=2)

    print(f"\nResults saved to {output_path}")
    print(f"Generated {len(results)} sequences")


if __name__ == "__main__":
    main()
