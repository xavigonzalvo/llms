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
  python generate_trainer_call.py 8b --config-name gpt124m_ctx512_fp32
  python generate_trainer_call.py 100m
  python generate_trainer_call.py 5m \\
      --config-name gpt124m_ctx512_instructions_bf16 \\
      --load-from ./checkpoints/checkpoints_gpt124m_ctx512_bf16
"""
import argparse
from pathlib import Path


# Default training configuration
# Modify these parameters as needed for your training runs
# Number of checkpoints to create during training
NUM_CHECKPOINTS = 40

# Number of evaluation/stats points during training
NUM_EVAL_STATS_POINTS = 100

# Floor under a warmup_frac warmup. Warming up over one or two steps is a step
# change in learning rate wearing the name of a ramp, so a run too short to
# clear this floor is better off warming up for a disproportionate share of
# itself.
MIN_WARMUP_STEPS = 20

# Presets are named <params>_ctx<context>[_task]_<dtype>. Everything that
# changes the numerics is on the label rather than inferred:
#
# - <params>_ctx<context> identifies the architecture. Parameter count alone
#   does not: model_configs registers two 124M models, 'gpt-124m-short-context'
#   at 512 and 'gpt-124m' at 1024. The context here tracks model_name's
#   context_length, not this preset's max_length -- they are equal in every
#   preset below, but nothing ties them, and it is the architecture the name is
#   identifying.
# - <dtype> is spelled out on every preset, not just the odd one out. Marking
#   only float32 would leave bfloat16 reading as an unmarked default.
#
# Two things are uniform across every preset, and tests pin both so they cannot
# drift apart again:
#
# - Warmup is always a 'warmup_frac', never a literal step count. See
#   resolve_warmup_steps: a count means one preset name denotes a different
#   schedule at every token budget, which is how the 124M bf16 preset ended up
#   carrying 200 steps while the README documented 715 for the same run.
# - Output goes to ./checkpoints/checkpoints_<preset name>, with logdir the
#   same directory. Nothing has to be remembered or looked up to know where a
#   run landed, and two presets can never share a directory -- which would
#   interleave their checkpoints and leave resolve_checkpoint picking across
#   both.
#
# They were called 'large'/'large_bf16'/'instructions' until 2026-08-17;
# 'large' dated from a time when the only other preset was the same model at a
# 256-token context, and never meant model size -- at 124M this is GPT-2
# *small*. The directories kept the old names until 2026-11-22, when they
# moved onto the convention above; runs made before then are still on disk
# under their old paths, which the README's results table lists. The mixture
# config was renamed with the presets, since a corpus belongs to a training
# stage rather than to a model size and the same file feeds every pretraining
# run.
TRAINING_CONFIGS = {
    # The original pretraining preset, kept so past runs stay reproducible in
    # shape. dtype is pinned to float32 explicitly: trainer.py now defaults to
    # bfloat16, which would otherwise silently change this preset's numerics.
    # For new pretraining runs use 'gpt124m_ctx512_bf16'.
    #
    # Warmup is no longer the literal 4000 steps the recorded run used; like
    # every preset it is now warmup_frac 0.03, which at that run's 390,625
    # steps resolves to 11,719. That is a deliberate change rather than drift:
    # 4000 steps at this preset's 20,480-token batch is 82M warmup tokens
    # against GPT-3's 375M, so the fraction is closer to the convention the
    # rest of the table follows. Pass --warmup-steps by hand to reproduce the
    # old schedule exactly.
    'gpt124m_ctx512_fp32': {
        'batch_size': 10,
        'max_length': 512,
        'learning_rate': 5e-4,
        'weight_decay': 0.03,
        'warmup_frac': 0.03,
        'gradient_accumulation_steps': 4,
        'dtype': 'float32',
        'checkpoint_dir': './checkpoints/checkpoints_gpt124m_ctx512_fp32',
        'model_name': 'gpt-124m-short-context',
        'mixture-config': 'mixture_config_pretrain_v1.json',
        'logdir': './checkpoints/checkpoints_gpt124m_ctx512_fp32/',
    },
    # Pretraining retuned for bfloat16 compute, 2026-08-17.
    #
    # batch_size 16 is the measured throughput optimum on the 4090 (100,061
    # tok/s; 12 gives 96,003 and 32 gives 96,829 -- it plateaus at 16 and falls
    # off past 24, well before the OOM ceiling at 48). 16 x 64 = 1024 sequences
    # = 524,288 tokens per optimizer step, which is what GPT-3 125M and nanoGPT
    # use; 'gpt124m_ctx512_fp32' above is 25x below that at 20,480.
    #
    # Learning rate, warmup and weight decay have to move with the batch: 5e-4
    # at a 20k-token batch is *more* aggressive than 6e-4 at 500k, and 4000
    # warmup steps at this batch would warm up over 2.1B tokens against
    # GPT-3's 375M. See plans/trainer_speed_optimizations.md.
    #
    # warmup_frac 0.03 replaces the literal 200 steps this preset carried until
    # 2026-11-22. A literal count holds the warmup constant in tokens -- 200
    # steps at this batch is 105M at every budget -- and lets its share of the
    # run float: 200 is 1.0% of a 10b run and 4.2% of a 2.5b one, under one
    # preset name. The fraction holds the share instead, which is what the
    # schedule's shape depends on. At 10b it resolves to 572 steps, or 300M
    # tokens against GPT-3's 375M.
    'gpt124m_ctx512_bf16': {
        'batch_size': 16,
        'max_length': 512,
        'learning_rate': 6e-4,
        'weight_decay': 0.1,
        'warmup_frac': 0.03,
        'gradient_accumulation_steps': 64,
        'dtype': 'bfloat16',
        'checkpoint_dir': './checkpoints/checkpoints_gpt124m_ctx512_bf16',
        'model_name': 'gpt-124m-short-context',
        'mixture-config': 'mixture_config_pretrain_v1.json',
        'logdir': './checkpoints/checkpoints_gpt124m_ctx512_bf16/',
    },
    # Fine-tuning, retuned 2026-08-17. Until then this preset was field-for-
    # field 'gpt124m_ctx512_fp32' with a shorter warmup and a different dtype:
    # its batch, learning rate and weight decay were pretraining values that
    # had never been chosen for fine-tuning at all.
    #
    # batch_size 16 is the measured throughput optimum on the 4090, and
    # 16 x 4 = 64 examples per optimizer step is a normal SFT batch. Examples
    # are the unit that matters here, not tokens: mask_prompt puts one example
    # in one padded 512-token sequence and supervises only its response, so a
    # step's 32,768 positions carry a few thousand supervised tokens.
    #
    # learning_rate 3e-5 replaces 5e-4. --load-from restores parameters only,
    # leaving the schedule fresh, so fine-tuning ran a full warmup + cosine
    # curve peaking at 83% of the pretraining peak (6e-4) over weights that had
    # just decayed to near zero -- a second pretraining run rather than a
    # fine-tune. 1e-5..5e-5 is the usual range for a full fine-tune at this
    # size. weight_decay 0.0 replaces 0.03 for the same reason: 0.03 was
    # 'gpt124m_ctx512_fp32's value, and pretraining itself has since moved to
    # 0.1, so it now matches nothing.
    #
    # Warmup is a fraction rather than a count -- see resolve_warmup_steps.
    'gpt124m_ctx512_instructions_bf16': {
        'batch_size': 16,
        'max_length': 512,
        'learning_rate': 3e-5,
        'weight_decay': 0.0,
        'warmup_frac': 0.03,
        'gradient_accumulation_steps': 4,
        'dtype': 'bfloat16',
        'checkpoint_dir': './checkpoints/checkpoints_gpt124m_ctx512_instructions_bf16',
        'model_name': 'gpt-124m-short-context',
        'task_name': 'instruction_tuning',
        'mixture-config': 'mixture_config_instructions_v1.json',
        'logdir': './checkpoints/checkpoints_gpt124m_ctx512_instructions_bf16/',
    },
    # GPT-2 medium's shape at a 512 context, 354M trainable parameters.
    #
    # batch_size 8 is measured, via bench_dtype.py on the 4090 in bfloat16:
    #
    #     micro-batch   peak      tok/s   TFLOPS
    #        8         16.4 GB    37.4k    91.0
    #       12         21.0 GB    39.2k    95.5
    #       16         23.7 GB    38.6k    93.9
    #
    # 8 is not the ceiling -- 12 and 16 do fit, but only with
    # XLA_PYTHON_CLIENT_MEM_FRACTION raised from its 0.75 default, and they buy
    # nothing. Throughput is flat at 91-95 TFLOPS across the range because the
    # step is already compute-bound at 8, so 16 x 64 would run ~13.6 s/step
    # against the 13.44 s measured at 8 x 128 -- marginally worse, with ~0.7
    # GiB of headroom left for eval and checkpointing over a 35-hour run.
    # Mixed precision here is compute-only (see model_configs.compute_dtype),
    # so params, gradients and AdamW moments stay float32 at ~6.1 GiB whatever
    # the dtype; gradient checkpointing is unused and is the lever that would
    # actually move this, at ~30% compute.
    #
    # Accumulation depth does not affect peak memory: the lax.scan in
    # trainer.create_train_step keeps activations per micro-batch, and 8 x 128
    # measured 4 MB above 8 x 4 -- exactly the larger stacked input buffers.
    #
    # If the optimum ever moves, hold batch_size x gradient_accumulation_steps
    # at 1024 so the tokens-per-step figure below does not move with it.
    #
    # The rest follows GPT-3 350M, whose shape this is (24 layers, d_model
    # 1024, 16 heads) and which is the same source the 124M preset takes its
    # 6e-4 and 0.5M-token batch from:
    #   - 8 x 128 x 512 = 524,288 tokens per optimizer step, GPT-3's 0.5M.
    #   - learning_rate 3e-4, half the 125M's 6e-4, as in the paper's table.
    #   - warmup, which GPT-3 sizes at 375M tokens = 715 steps at this batch.
    #     Declared as warmup_frac 0.03 rather than that count, like every
    #     preset here, which trades hitting 375M at one budget for a schedule
    #     shape that holds at all of them: 3% is 715 steps only near 12.5b, and
    #     the 28b run on disk warmed up over 1,602 steps / 840M tokens. See
    #     resolve_warmup_steps.
    'gpt354m_ctx512_bf16': {
        'batch_size': 8,
        'max_length': 512,
        'learning_rate': 3e-4,
        'weight_decay': 0.1,
        'warmup_frac': 0.03,
        'gradient_accumulation_steps': 128,
        'dtype': 'bfloat16',
        'checkpoint_dir': './checkpoints/checkpoints_gpt354m_ctx512_bf16',
        'model_name': 'gpt-354m-short-context',
        'mixture-config': 'mixture_config_pretrain_v2.json',
        'logdir': './checkpoints/checkpoints_gpt354m_ctx512_bf16/',
    },
    # Fine-tuning the above. The micro-batch drops to 4 and accumulation rises
    # to 10 for the same memory reason as the pretraining preset.
    #
    # STALE, and knowingly so: effective batch 40, learning_rate 2.5e-4 and
    # weight_decay 0.03 were all derived from the 124M SFT preset as it stood
    # before 2026-08-17, and that preset has since been retuned -- 2.5e-4 was
    # "half the 124M's 5e-4", which is now 3e-5. Only the warmup was carried
    # across. Retune against the 124M preset above (effective batch 64,
    # learning_rate ~1.5e-5 if the halving rule still holds) before running
    # this again.
    #
    # It HAS been run since: checkpoints/checkpoints_gpt354m_ctx512_instructions
    # holds a completed 100m fine-tune from 2026-08-21 (4,882 steps, warmup
    # 146, from checkpoint_9630 of the 354M pretraining run) made field-for-
    # field with the values below. So that checkpoint carries a learning rate
    # ~8x the 124M preset's and a weight decay the pretraining stage has since
    # moved off; judge its outputs with that in mind rather than as a tuned
    # baseline.
    #
    # The mixture is instructions_v2, not v1: this is the fine-tune of a base
    # model pretrained on mixture_config_pretrain_v2.json, which carries Python
    # at 0.15, and v1 has no coding source at all to reach it through.
    'gpt354m_ctx512_instructions_bf16': {
        'batch_size': 4,
        'max_length': 512,
        'learning_rate': 2.5e-4,
        'weight_decay': 0.03,
        'warmup_frac': 0.03,
        'gradient_accumulation_steps': 10,
        'dtype': 'bfloat16',
        'checkpoint_dir': './checkpoints/checkpoints_gpt354m_ctx512_instructions_bf16',
        'model_name': 'gpt-354m-short-context',
        'task_name': 'instruction_tuning',
        'mixture-config': 'mixture_config_instructions_v2.json',
        'logdir': './checkpoints/checkpoints_gpt354m_ctx512_instructions_bf16/',
    },
}

# Preset used when --config-name is omitted.
DEFAULT_CONFIG = 'gpt124m_ctx512_bf16'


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
    here -- ./checkpoints/checkpoints_gpt124m_ctx512_bf16 is the run,
    checkpoint_final.pkl is an implementation detail of it. Passing the file
    directly still works.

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
    documented 390,625-step 'gpt124m_ctx512_fp32' run was recorded as 2b and
    is now 8b.

    Args:
        total_tokens: Tokens to stream over the whole run
        batch_size: Sequences per micro-batch
        max_length: Tokens per sequence
        grad_accum: Micro-batches per optimizer step

    Returns:
        Number of optimizer steps
    """
    return total_tokens // (batch_size * grad_accum * max_length)


def resolve_warmup_steps(steps, config):
    """Resolve a preset's warmup fraction into a step count for this run.

    Every preset declares its warmup as 'warmup_frac', a share of the run, and
    a preset declaring a literal 'warmup_steps' is refused.

    The two forms fix different quantities and neither fixes both. A literal
    count holds the warmup constant in tokens and lets its share of the run
    float; a fraction holds the share and lets the token count follow the
    budget. The share is what the schedule's shape depends on, and it is the
    one that drifts unnoticed: 40 steps is 16% of a 5m run and 0.8% of a 100m
    one, and 200 steps is 1.0% of a 10b run against 4.2% of a 2.5b one, all
    under one preset name.

    So 0.03 is a schedule choice, not a way of hitting GPT-3's 375M warmup
    *tokens*: 3% comes to that figure only near a 12.5b budget, where it is the
    715 steps GPT-3's table implies at a 0.5M-token batch. At 10b it is 572
    steps / 300M tokens, and the 28b run already on disk warmed up over 1,602
    steps / 840M.

    The answer is floored at MIN_WARMUP_STEPS and capped at a quarter of the
    run: trainer.py rejects warmup >= train_steps outright, since the cosine
    decay would have nothing left to decay over, and anything approaching that
    is a warmup-only run.

    Args:
        steps: Optimizer steps the run will take
        config: Preset, which must set warmup_frac and not warmup_steps

    Returns:
        Tuple of (warmup steps, note to print about a cap, or None)
    """
    frac = config.get('warmup_frac')
    if frac is None or 'warmup_steps' in config:
        raise SystemExit(
            "A preset declares its warmup as 'warmup_frac', a share of the "
            "run; this one sets "
            f"{'warmup_steps' if frac is None else 'both'}.")

    wanted = max(MIN_WARMUP_STEPS, round(frac * steps))
    capped = min(wanted, steps // 4)
    if capped == wanted:
        return wanted, None
    return capped, (f"NOTE: {steps} steps is too short to warm up over the "
                    f"{MIN_WARMUP_STEPS}-step minimum; using {capped}.")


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
  python generate_trainer_call.py 8b --config-name gpt124m_ctx512_fp32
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
                             'the *_instructions presets: fine-tuning a '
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
            f"start from, e.g. --load-from "
            f"./checkpoints/checkpoints_gpt124m_ctx512_bf16")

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

    # Warmup is resolved against the run length rather than copied through, so
    # a fine-tuning preset warms up over the same share of every budget. The
    # declaration is replaced by the resolved count: warmup_frac is a preset
    # field, not a trainer.py flag, and must not reach the command line.
    warmup_steps, warmup_note = resolve_warmup_steps(steps, config)
    if warmup_note:
        print(warmup_note)
    config.pop('warmup_frac', None)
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
    print(f"Warmup steps:             {warmup_steps:,} "
          f"({100 * warmup_steps / steps:.1f}% of the run)")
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
