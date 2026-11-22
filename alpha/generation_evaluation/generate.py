"""
Generate text sequences from a checkpoint and save to JSON.
This allows generation to be done separately from comparison.

Takes a single checkpoint file, or a directory to sweep every checkpoint in it:

  # one checkpoint -> one JSON file
  python generate.py ../checkpoints/checkpoints_gpt124m_ctx512_bf16/checkpoint_2380.pkl \\
      --output outputs/step2380.json --model-label step2380

  # every checkpoint in a run -> one JSON file each, in a directory
  python generate.py ../checkpoints/checkpoints_gpt124m_ctx512_bf16 --output outputs/sweep \\
      --model-label bf16 --skip-existing

A sweep loads the model, regenerates the mask buffers and compiles the
generator once, then swaps only the parameters per checkpoint -- so it costs
roughly one checkpoint's startup regardless of how many there are. Every
checkpoint is generated from the same seed, so differences between them are
the model changing rather than the sampling.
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


def generate_text(generator, params, gpt_tokenizer, prompt, rng):
    """Generate text from one prompt using an already-built generator.

    The generator is passed in rather than built here. build_generator wraps a
    fresh jax.jit every time it is called, so building it per prompt made every
    prompt pay a full compilation.

    Args:
        generator: Callable from tokenizer.build_generator
        params: {'params': ..., 'buffers': ...}
        gpt_tokenizer: Tokenizer
        prompt: Prompt string
        rng: JAX PRNG key

    Returns:
        Tuple of (generated text, next rng)
    """
    token_ids = tokenizer.text_to_token_ids(gpt_tokenizer, prompt)

    rng, gen_rng = jax.random.split(rng)
    predicted_token_ids = generator(params['params'], params['buffers'], token_ids, gen_rng)

    generated_text = tokenizer.token_ids_to_text(gpt_tokenizer, predicted_token_ids)

    return generated_text, rng


def checkpoint_sort_key(path):
    """Sort key ordering checkpoints by step, with checkpoint_final.pkl last.

    Sorting is numeric because the names are not zero-padded to a fixed width:
    lexicographically 'checkpoint_1000' sorts before 'checkpoint_952'.

    Args:
        path: Path to a checkpoint file

    Returns:
        Tuple placing numbered checkpoints in step order ahead of the final one
    """
    tail = path.stem.rsplit('_', 1)[-1]
    return (0, int(tail)) if tail.isdigit() else (1, 0)


def find_checkpoints(directory, stride=1):
    """List the checkpoints in a run directory, in step order.

    Args:
        directory: Directory holding checkpoint_*.pkl files
        stride: Take every Nth checkpoint (the final one is always kept)

    Returns:
        List of checkpoint paths
    """
    found = sorted(directory.glob('checkpoint_*.pkl'), key=checkpoint_sort_key)
    if stride > 1:
        # Keep the last one whatever the stride lands on -- it is the most
        # trained model in the directory and the point of the sweep.
        kept = found[::stride]
        if found and found[-1] not in kept:
            kept.append(found[-1])
        return kept
    return found


def main():
    parser = argparse.ArgumentParser(description='Generate text from checkpoint and save to JSON')
    parser.add_argument('checkpoint_path', type=str,
                       help='A checkpoint_*.pkl file, or a run directory to '
                            'sweep every checkpoint in it')
    parser.add_argument('--output', type=str, required=True,
                       help='Output JSON file for a single checkpoint, or an '
                            'output directory when sweeping a run directory')
    parser.add_argument('--stride', type=int, default=1,
                       help='Sweeps only: take every Nth checkpoint (default: '
                            '1). The last checkpoint is always included.')
    parser.add_argument('--skip-existing', action='store_true',
                       help='Sweeps only: leave checkpoints whose output JSON '
                            'already exists, so a sweep can be re-run as '
                            'training produces more checkpoints')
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

    # Resolve the checkpoint path to a list of checkpoints to generate from.
    checkpoint_path = Path(args.checkpoint_path)
    output_target = Path(args.output)

    if not checkpoint_path.exists():
        print(f"Error: Checkpoint not found at {checkpoint_path}")
        return

    sweeping = checkpoint_path.is_dir()
    if sweeping:
        checkpoints = find_checkpoints(checkpoint_path, args.stride)
        if not checkpoints:
            print(f"Error: no checkpoint_*.pkl files in {checkpoint_path}")
            return
        print(f"\nSweeping {len(checkpoints)} checkpoints from {checkpoint_path}")
        if args.stride > 1:
            print(f"  (--stride {args.stride}; the final checkpoint is kept "
                  f"whatever the stride lands on)")
        output_target.mkdir(parents=True, exist_ok=True)
    else:
        checkpoints = [checkpoint_path]
        output_target.parent.mkdir(parents=True, exist_ok=True)

    # Everything below is checkpoint-independent, so it is built once and
    # reused across the sweep: the model, the mask buffers and -- most
    # importantly -- the compiled generator, which dominates the cost.
    model_config = model_configs.get_config(args.model_name)
    print(f"Initializing {args.model_name}...")
    gpt_model = model.GPTModel(model_config)

    print("Regenerating attention mask buffers...")
    buffers = model.create_model_params(
        jax.random.PRNGKey(0), gpt_model, model_config)['buffers']

    gpt_tokenizer = tokenizer.get_tokenizer()

    print(f"JAX backend: {jax.default_backend()}")
    print(f"Devices: {jax.devices()}")

    print("Compiling generator...")
    generator = tokenizer.build_generator(
        gpt_model,
        max_new_tokens=args.max_tokens,
        context_length=model_config['context_length'],
        temperature=args.temperature
    )

    written = []
    skipped = 0
    for n, path in enumerate(checkpoints, 1):
        checkpoint, params = load_checkpoint(path)
        step = checkpoint.get('step', 'unknown')

        # Label and output path. In a sweep the label has to carry the step,
        # or every checkpoint's JSON would claim to be the same model in
        # compare.py's output.
        if sweeping:
            prefix = args.model_label or 'checkpoint'
            model_label = f"{prefix}_step_{step}"
            output_path = output_target / f"{model_label}.json"
        else:
            model_label = args.model_label or path.stem
            output_path = output_target

        if sweeping and args.skip_existing and output_path.exists():
            print(f"[{n}/{len(checkpoints)}] step {step}: exists, skipping")
            skipped += 1
            continue

        # Buffers are the causal mask, identical for every checkpoint, and
        # are not saved in the checkpoint anyway.
        params = {'params': params['params'], 'buffers': buffers}

        num_params, size_mb = gpt_model.count_trainable_parameters(params)
        if not written:
            print(f"Model parameters: {num_params:,} ({size_mb:.2f} MB)")

        # Reset the key per checkpoint so every checkpoint answers the same
        # prompts with the same sampling draws. Without this a sweep would
        # confound model progress with a drifting random stream.
        rng = jax.random.PRNGKey(args.seed)

        print(f"[{n}/{len(checkpoints)}] step {step}: generating "
              f"{len(prompts)} sequences...")
        results = []
        for prompt in prompts:
            generated_text, rng = generate_text(
                generator, params, gpt_tokenizer, prompt, rng)
            results.append({
                "prompt": prompt,
                "generated_text": generated_text
            })

        output_data = {
            "metadata": {
                "checkpoint_path": str(path),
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

        with open(output_path, 'w') as f:
            json.dump(output_data, f, indent=2)
        written.append(output_path)

    print()
    if sweeping:
        print(f"Wrote {len(written)} files to {output_target}"
              + (f", skipped {skipped} that already existed" if skipped else ""))
        if written:
            # Earliest by step, not written[0] -- --skip-existing may have
            # skipped the early checkpoints on a re-run.
            earliest = min(output_target.glob('*.json'), key=checkpoint_sort_key)
            print("\nCompare the trajectory with:")
            print(f"  python generation_evaluation/compare.py \\\n"
                  f"    --reference {earliest} \\\n"
                  f"    {output_target}/*.json --llm-eval --api anthropic")
    elif written:
        print(f"Results saved to {written[0]}")
        print(f"Generated {len(prompts)} sequences")


if __name__ == "__main__":
    main()
