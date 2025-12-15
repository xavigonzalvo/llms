#!/usr/bin/env python3
"""
Generate a trainer call with the right parameters based on total_tokens.

Usage:
  python generate_trainer_call.py 1000000000
  python generate_trainer_call.py 1_000_000_000
  python generate_trainer_call.py 1b
  python generate_trainer_call.py 2.5b --config-name large
  python generate_trainer_call.py 100m
"""
import argparse


# Default training configuration
# Modify these parameters as needed for your training runs
# Number of checkpoints to create during training
NUM_CHECKPOINTS = 50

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
        'logdir': './checkpoints_large_instructions/',
    },
}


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

    args = parser.parse_args()

    # Get the configuration
    config = TRAINING_CONFIGS[args.config_name].copy()

    # Calculate steps
    batch_size = config['batch_size']
    max_length = config['max_length']
    grad_accum = config.get('gradient_accumulation_steps', 1)

    # For instructions config, fix steps to 250
    if args.config_name == 'instructions':
        steps = 250
    else:
        steps = calculate_steps(args.total_tokens, batch_size, max_length)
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
    print(f"Total tokens:             {args.total_tokens:,}")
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
    print("=" * 70)
    print("\nGENERATED COMMAND:")
    print("=" * 70)
    print(command)
    print("=" * 70)


if __name__ == "__main__":
    main()
