#!/usr/bin/env python3
"""
Generate a trainer call with the right parameters based on total_tokens.

total_tokens is the number of tokens the run streams in total. Gradient
accumulation is inside that figure, so it is the number to compare against a
token budget directly -- see calculate_steps for what changed on 2026-08-17.

Usage:
  python generate_trainer_call.py 10b
  python generate_trainer_call.py 10_000_000_000
  python generate_trainer_call.py 1b
  python generate_trainer_call.py 8b --config-name large
  python generate_trainer_call.py 100m
  python generate_trainer_call.py 5m --config-name instructions \\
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
    # The original pretraining preset, kept as-is so past runs stay
    # reproducible. dtype is pinned to float32 explicitly: trainer.py now
    # defaults to bfloat16, which would otherwise silently change this
    # preset's numerics. For new pretraining runs use 'large_bf16'.
    'large': {
        'batch_size': 10,
        'max_length': 512,
        'learning_rate': 5e-4,
        'weight_decay': 0.03,
        'warmup_steps': 4000,
        'gradient_accumulation_steps': 4,
        'dtype': 'float32',
        'checkpoint_dir': './checkpoints_large',
        'model_name': 'gpt-124m-short-context',
        'mixture-config': 'mixture_config_large.json',
        'logdir': './checkpoints/checkpoints_large/',
    },
    # Pretraining retuned for bfloat16 compute, 2026-08-17.
    #
    # batch_size 16 is the measured throughput optimum on the 4090 (100,061
    # tok/s; 12 gives 96,003 and 32 gives 96,829 -- it plateaus at 16 and falls
    # off past 24, well before the OOM ceiling at 48). 16 x 64 = 1024 sequences
    # = 524,288 tokens per optimizer step, which is what GPT-3 125M and nanoGPT
    # use; 'large' above is 25x below that at 20,480.
    #
    # Learning rate, warmup and weight decay have to move with the batch: 5e-4
    # at a 20k-token batch is *more* aggressive than 6e-4 at 500k, and 4000
    # warmup steps at this batch would warm up over 2.1B tokens against
    # GPT-3's 375M. See plans/trainer_speed_optimizations.md.
    'large_bf16': {
        'batch_size': 16,
        'max_length': 512,
        'learning_rate': 6e-4,
        'weight_decay': 0.1,
        'warmup_steps': 200,
        'gradient_accumulation_steps': 32,
        'dtype': 'bfloat16',
        'checkpoint_dir': './checkpoints_large_bf16',
        'model_name': 'gpt-124m-short-context',
        'mixture-config': 'mixture_config_large.json',
        'logdir': './checkpoints/checkpoints_large_bf16/',
    },
    # Fine-tuning keeps the smaller batch: an effective 40 sequences is a
    # normal SFT batch, and batch 10 measures within noise of 16 anyway
    # (100,270 vs 100,061 tok/s), so there is nothing to win by changing it.
    # It does move to bfloat16, which is a pure speed change.
    'instructions': {
        'batch_size': 10,
        'max_length': 512,
        'learning_rate': 5e-4,
        'weight_decay': 0.03,
        'warmup_steps': 40,
        'gradient_accumulation_steps': 4,
        'dtype': 'bfloat16',
        'checkpoint_dir': './checkpoints_large_instructions',
        'model_name': 'gpt-124m-short-context',
        'task_name': 'instruction_tuning',
        'mixture-config': 'mixture_config_instructions.json',
        'logdir': './checkpoints/checkpoints_large_instructions/',
    },
}

# Preset used when --config-name is omitted.
DEFAULT_CONFIG = 'large_bf16'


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


def calculate_steps(total_tokens, batch_size, max_length, grad_accum=1):
    """Calculate training steps from the number of tokens to train on.

    total_tokens is the number of tokens the run actually streams, so an
    optimizer step consumes all grad_accum micro-batches of it.

    Changed 2026-08-17. This used to divide by batch_size * max_length only,
    treating a budget as micro-batches and reporting the grad_accum multiple
    afterwards as "Nx requested". That was survivable at grad_accum 4 but not
    at the 64 the bfloat16 preset needs, where asking for 10b would have
    emitted a run streaming 640B tokens. Budgets recorded before this date are
    grad_accum times smaller than the number that reproduces them: the
    documented 390,625-step 'large' run was recorded as 2b and is now 8b.

    Args:
        total_tokens: Tokens to stream over the whole run
        batch_size: Sequences per micro-batch
        max_length: Tokens per sequence
        grad_accum: Micro-batches per optimizer step

    Returns:
        Number of optimizer steps
    """
    return total_tokens // (batch_size * grad_accum * max_length)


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
  python generate_trainer_call.py 10b
  python generate_trainer_call.py 10_000_000_000
  python generate_trainer_call.py 1b
  python generate_trainer_call.py 8b --config-name large
  python generate_trainer_call.py 100m
"""
    )

    # Required positional argument
    parser.add_argument('total_tokens', type=parse_number,
                        help='Tokens the run should stream in total, counting '
                             'every micro-batch of an accumulated step '
                             '(supports k/m/b suffixes and underscores)')

    # Optional config selection. The default used to be 'default', which is
    # not a preset -- omitting --config-name raised KeyError.
    parser.add_argument('--config-name', type=str, default=DEFAULT_CONFIG,
                        choices=list(TRAINING_CONFIGS.keys()),
                        help=f'Configuration preset to use '
                             f'(default: {DEFAULT_CONFIG})')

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

    steps = calculate_steps(args.total_tokens, batch_size, max_length,
                            grad_accum)
    if steps < 1:
        raise SystemExit(
            f"{args.total_tokens:,} tokens is less than one step of "
            f"{batch_size * grad_accum * max_length:,} "
            f"(batch-size {batch_size} x gradient-accumulation-steps "
            f"{grad_accum} x max-length {max_length}).")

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

    # Gradient accumulation is now inside the steps formula, so this should
    # land on the requested budget short only of the remainder from the
    # floor division. Printed anyway: it is the number that matters, and a
    # large shortfall means the budget does not divide evenly into steps.
    streamed = steps * effective_tokens_per_step
    print("-" * 70)
    print(f"Tokens actually streamed: {streamed:,}", end="")
    shortfall = args.total_tokens - streamed
    if shortfall:
        print(f"  ({shortfall:,} short of the {args.total_tokens:,} requested "
              f"-- a partial step is not run)")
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
