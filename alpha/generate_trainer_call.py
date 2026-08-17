#!/usr/bin/env python3
"""
Generate a trainer call with the right parameters based on total_tokens.

Usage:
  python generate_trainer_call.py 1000000000
  python generate_trainer_call.py 1_000_000_000
  python generate_trainer_call.py 1b
  python generate_trainer_call.py 2.5b --config-name large
  python generate_trainer_call.py 100m
  python generate_trainer_call.py 1m --config-name instructions \\
      --load-from ./checkpoints_large
"""
import argparse
from pathlib import Path


# Default training configuration
# Modify these parameters as needed for your training runs
# Number of checkpoints to create during training
NUM_CHECKPOINTS = 20

# Number of evaluation/stats points during training
NUM_EVAL_STATS_POINTS = 100

TRAINING_CONFIGS = {
    'large': {
        'batch_size': 10,
        'max_length': 512,
        'learning_rate': 5e-4,
        'weight_decay': 0.03,
        'warmup_steps': 4000,
        'gradient_accumulation_steps': 4,
        'checkpoint_dir': './checkpoints_large',
        'model_name': 'gpt-124m-short-context',
        'mixture-config': 'mixture_config_large.json',
        'logdir': './checkpoints_large/',
    },
    'instructions': {
        'batch_size': 10,
        'max_length': 512,
        'learning_rate': 5e-4,
        'weight_decay': 0.03,
        'warmup_steps': 40,
        'gradient_accumulation_steps': 4,
        'checkpoint_dir': './checkpoints_large_instructions',
        'model_name': 'gpt-124m-short-context',
        'task_name': 'instruction_tuning',
        'mixture-config': 'mixture_config_instructions.json',
        'logdir': './checkpoints_large_instructions/',
    },
}


def checkpoint_step(path):
    """Extract the step number from a checkpoint filename.

    Args:
        path: Path to a checkpoint file

    Returns:
        The step number, or -1 for 'checkpoint_final.pkl' and anything else
        that does not end in digits
    """
    tail = path.stem.rsplit('_', 1)[-1]
    return int(tail) if tail.isdigit() else -1


def resolve_checkpoint(path):
    """Resolve a checkpoint directory or file to the file trainer.py loads.

    Accepts a directory because that is how a run is named everywhere else
    here -- ./checkpoints_large is the run, checkpoint_final.pkl is an
    implementation detail of it. Passing the file directly still works.

    Args:
        path: A checkpoint file, or a directory containing checkpoints

    Returns:
        Path to the checkpoint file to load

    Raises:
        SystemExit: If the path does not exist or holds no checkpoints. This
            fails here rather than emitting a command that dies minutes into a
            training run.
    """
    target = Path(path)

    if target.is_file():
        return target

    if not target.is_dir():
        raise SystemExit(
            f"--load-from: '{target}' is neither a checkpoint file nor a "
            f"directory containing one.")

    final = target / 'checkpoint_final.pkl'
    if final.is_file():
        return final

    # No final checkpoint means the run was interrupted; take the furthest it
    # got. Sorting is numeric because the names are not zero-padded to a fixed
    # width -- lexicographically 'checkpoint_100000' sorts before
    # 'checkpoint_7812'.
    numbered = sorted((p for p in target.glob('checkpoint_*.pkl')
                       if checkpoint_step(p) >= 0), key=checkpoint_step)
    if not numbered:
        raise SystemExit(
            f"--load-from: '{target}' contains no checkpoint_*.pkl files. "
            f"Instruction tuning has to start from a pretrained checkpoint; "
            f"point this at the directory of a finished pretraining run.")

    latest = numbered[-1]
    print(f"NOTE: no checkpoint_final.pkl in {target}, using the furthest "
          f"checkpoint it reached: {latest.name}")
    return latest


def calculate_steps(total_tokens, batch_size, max_length):
    """Calculate training steps from total tokens."""
    return total_tokens // (batch_size * max_length)


def calculate_training_frequencies(steps):
    """
    Calculate eval_every, checkpoint_every, and stats_every based on total steps.

    Args:
        steps: Total number of training steps

    Returns:
        Tuple of (eval_every, checkpoint_every, stats_every)
    """
    # Eval and stats evenly distributed across training (minimum 1)
    eval_stats_every = max(1, steps // NUM_EVAL_STATS_POINTS)

    # Checkpoint evenly distributed across training (minimum 1)
    checkpoint_every = max(1, steps // NUM_CHECKPOINTS)

    return eval_stats_every, checkpoint_every, eval_stats_every


def generate_trainer_call(steps, config):
    """
    Generate a trainer command with the given steps.

    Args:
        steps: Number of training steps
        config: Dictionary of training parameters

    Returns:
        String containing the complete trainer command
    """
    batch_size = config['batch_size']
    max_length = config['max_length']

    # Calculate dynamic frequencies
    eval_every, checkpoint_every, stats_every = calculate_training_frequencies(steps)

    # Build the command
    cmd_parts = ["python trainer.py"]
    cmd_parts.append(f"--train-steps {steps}")
    cmd_parts.append(f"--batch-size {batch_size}")
    cmd_parts.append(f"--max-length {max_length}")

    # Add all other parameters from config
    for key, value in config.items():
        if key not in ['batch_size', 'max_length'] and value is not None:
            # Convert underscores to hyphens for CLI arguments
            arg_name = key.replace('_', '-')
            cmd_parts.append(f"--{arg_name} {value}")

    # Add dynamically calculated frequencies
    cmd_parts.append(f"--eval-every {eval_every}")
    cmd_parts.append(f"--checkpoint-every {checkpoint_every}")
    cmd_parts.append(f"--stats-every {stats_every}")

    return " \\\n  ".join(cmd_parts)


def parse_number(s):
    """Parse number with optional suffix (k, m, b) or underscores.

    Examples:
        1000000 -> 1000000
        1_000_000 -> 1000000
        1m -> 1000000
        2.5b -> 2500000000
    """
    s = str(s).lower().strip()

    # Handle suffixes
    multipliers = {'k': 1_000, 'm': 1_000_000, 'b': 1_000_000_000}

    for suffix, multiplier in multipliers.items():
        if s.endswith(suffix):
            number = float(s[:-1])
            return int(number * multiplier)

    # Handle underscores or plain numbers
    return int(s.replace('_', ''))


def main():
    parser = argparse.ArgumentParser(
        description='Generate a trainer call with the right parameters based on total_tokens',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
Available configs: {', '.join(TRAINING_CONFIGS.keys())}

Examples:
  python generate_trainer_call.py 1000000000
  python generate_trainer_call.py 1_000_000_000
  python generate_trainer_call.py 1b
  python generate_trainer_call.py 2.5b --config-name large
  python generate_trainer_call.py 100m
"""
    )

    # Required positional argument
    parser.add_argument('total_tokens', type=parse_number,
                        help='Total number of tokens to train on (supports k/m/b suffixes and underscores)')

    # Optional config selection
    parser.add_argument('--config-name', type=str, default='default',
                        choices=list(TRAINING_CONFIGS.keys()),
                        help='Configuration preset to use (default: default)')

    parser.add_argument('--load-from', type=str, default=None,
                        help='Directory of the pretraining run to start from '
                             '(or a checkpoint_*.pkl directly). Required for '
                             '--config-name instructions: fine-tuning a '
                             'randomly initialized model is not fine-tuning. '
                             'Emitted as trainer.py --load-from, which takes '
                             'the parameters only and leaves the step '
                             'counter, optimizer and metrics fresh.')

    args = parser.parse_args()

    # Get the configuration
    config = TRAINING_CONFIGS[args.config_name].copy()

    # A fine-tuning preset without a starting checkpoint would silently emit a
    # command that pretrains for 250 steps on instruction data and produces
    # nothing usable, so refuse to write it.
    if config.get('task_name') == 'instruction_tuning' and not args.load_from:
        raise SystemExit(
            f"--config-name {args.config_name} fine-tunes an existing model, "
            f"so it needs --load-from pointing at the pretraining run to "
            f"start from, e.g. --load-from ./checkpoints_large")

    if args.load_from:
        config['load_from'] = str(resolve_checkpoint(args.load_from))

    # Calculate steps
    batch_size = config['batch_size']
    max_length = config['max_length']
    grad_accum = config.get('gradient_accumulation_steps', 1)

    steps = calculate_steps(args.total_tokens, batch_size, max_length)
    if steps < 1:
        raise SystemExit(
            f"{args.total_tokens:,} tokens is less than one step of "
            f"{batch_size * max_length:,} "
            f"(batch-size {batch_size} x max-length {max_length}).")

    # A preset's warmup is sized for its usual run length, so a short budget
    # can ask for more warmup than the run has steps -- which the trainer
    # rejects, because the cosine decay would have nothing left to decay over.
    # Capping at a quarter of the run leaves the documented budgets untouched
    # (large: 4,000 of 390,625; instructions: 40 of 250) and only fires where
    # the preset genuinely does not fit.
    preset_warmup = config.get('warmup_steps')
    if preset_warmup is not None:
        warmup_steps = min(preset_warmup, max(1, steps // 4))
        if warmup_steps != preset_warmup:
            print(f"NOTE: {steps} steps is too short for the preset's "
                  f"{preset_warmup} warmup steps; using {warmup_steps}.")
        config['warmup_steps'] = warmup_steps

    tokens_per_step = batch_size * max_length
    effective_batch = batch_size * grad_accum
    effective_tokens_per_step = effective_batch * max_length

    # Calculate dynamic frequencies
    eval_every, checkpoint_every, stats_every = calculate_training_frequencies(steps)

    # Generate the command
    command = generate_trainer_call(steps, config)

    # Print summary
    print("=" * 70)
    print("TRAINING CONFIGURATION")
    print("=" * 70)
    print(f"Config name:              {args.config_name}")
    print(f"Requested tokens:         {args.total_tokens:,}")
    print(f"Batch size:               {batch_size}")
    print(f"Max length:               {max_length}")
    print(f"Gradient accumulation:    {grad_accum}")
    print(f"Effective batch size:     {effective_batch}")
    print(f"Tokens per step:          {tokens_per_step:,}")
    print(f"Effective tokens/step:    {effective_tokens_per_step:,}")
    print(f"Training steps:           {steps:,}")
    print(f"Eval/stats every:         {eval_every:,} steps (~{NUM_EVAL_STATS_POINTS} total)")
    print(f"Checkpoint every:         {checkpoint_every:,} steps (~{NUM_CHECKPOINTS} total)")
    print(f"Model:                    {config['model_name']}")
    if 'load_from' in config:
        print(f"Starting from:            {config['load_from']}")
    print(f"Writing to:               {config['checkpoint_dir']}")

    # The budget buys optimizer steps, but each step consumes grad_accum
    # micro-batches, so the run streams grad_accum times what was asked for.
    # Reported rather than corrected: changing the formula would silently
    # redefine every budget already recorded against a released checkpoint.
    streamed = steps * effective_tokens_per_step
    print("-" * 70)
    print(f"Tokens actually streamed: {streamed:,}", end="")
    if grad_accum > 1:
        print(f"  ({grad_accum}x requested -- gradient accumulation)")
    else:
        print()

    if config.get('task_name') == 'instruction_tuning':
        # For SFT the token figure counts padded positions, and one example
        # fills one whole sequence however short it is. Examples drawn is the
        # number that says how many times the corpus is passed over, which is
        # what over-fitting depends on.
        print(f"Examples drawn:           {steps * effective_batch:,} "
              f"(one per sequence; the token counts above are padded "
              f"positions, not example content)")
    print("=" * 70)
    print("\nGENERATED COMMAND:")
    print("=" * 70)
    print(command)
    print("=" * 70)


if __name__ == "__main__":
    main()
