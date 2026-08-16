"""
Train LLM on small dataset using JAX.
"""
import time
import pickle
import argparse
from pathlib import Path
import jax
import jax.numpy as jnp
import optax
from flax.training import train_state
from tensorboardX import SummaryWriter

from lib import data_utils
from lib import data_utils_mixture
from lib import tokenizer
from lib import model
from lib import model_configs
from lib import mask_utils
from lib import stats_logger


def load_data(config, gpt_tokenizer) -> tuple:
  task_name = config['task_name']

  if task_name == 'train':
    assert config['mixture_config'] is not None
    # Mixture mode: train on multiple datasets, validate on a slice of the
    # same mixture. The two calls share the config, fraction and seed, which
    # is what makes them disjoint -- see data_utils_mixture.holdout_bucket.
    print(f"Using mixture mode with config: {config['mixture_config']}")
    train_iter = data_utils_mixture.get_mixture_dataset(
      config_path=config['mixture_config'],
      tokenizer=gpt_tokenizer,
      max_length=config['max_length'],
      batch_size=config['batch_size'],
      stride=config['stride'],
      seed=config['mixture_seed'],
      holdout=data_utils_mixture.HOLDOUT_EXCLUDE,
      holdout_fraction=config['holdout_fraction'],
      holdout_seed=config['holdout_seed']
    )
    print("Loading validation data held out from the training mixture...")
    val_batches = data_utils_mixture.get_holdout_batches(
      config_path=config['mixture_config'],
      tokenizer=gpt_tokenizer,
      max_length=config['max_length'],
      batch_size=config['batch_size'],
      stride=config['stride'],
      num_batches=config['val_batches'],
      holdout_fraction=config['holdout_fraction'],
      holdout_seed=config['holdout_seed'],
      seed=config['mixture_seed']
    )
    return train_iter, val_batches
  elif task_name == 'train_test':
    print("Loading training data from local file...")
    train_data = data_utils.get_data(source='the-verdict')
    train_iter = data_utils.get_dataset(
      train_data, gpt_tokenizer, config['max_length'],
      config['batch_size'], config['stride'],
      train_ratio=config['train_ratio'], repeat=True)
    train_iter = data_utils.ds_as_jax(train_iter)
  elif task_name == 'instruction_tuning':
    print("Loading instruction tuning data from local file...")
    data = data_utils.get_data(source='instructions')
    data['type'] = 'train_instructions'  # Use training split for val
    train_iter = data_utils.get_dataset(
      data, gpt_tokenizer, config['max_length'],
      config['batch_size'], config['stride'],
      train_ratio=config['train_ratio'], repeat=True)
    train_iter = data_utils.ds_as_jax(train_iter)
    # Validation data.
    data['type'] = 'val_instructions'  # Use training split for val
    val_iter = data_utils.get_dataset(
      data, gpt_tokenizer, config['max_length'],
      config['batch_size'], config['stride'],
      train_ratio=config['train_ratio'], repeat=True)
    val_iter = data_utils.ds_as_jax(val_iter)

  if task_name == 'train_test':
    # The smoke-test task trains and validates on the same tiny local file.
    print("Loading validation data from the-verdict.txt...")
    val_data = data_utils.get_data(source='the-verdict')
    val_iter = data_utils.get_dataset(
      val_data, gpt_tokenizer, config['max_length'],
      config['batch_size'], config['stride'], repeat=False)
    return train_iter, data_utils.ds_as_jax(val_iter)
  elif task_name == 'instruction_tuning':
    return train_iter, val_iter


def save_checkpoint(checkpoint_dir, step, state, metrics):
  """Save training checkpoint"""
  checkpoint_dir = Path(checkpoint_dir)
  checkpoint_dir.mkdir(exist_ok=True)

  checkpoint = {
    'step': state.step,
    'params': state.params,
    'metrics': metrics
  }

  if isinstance(step, int):
    checkpoint_path = checkpoint_dir / f'checkpoint_{step:04d}.pkl'
  else:
    checkpoint_path = checkpoint_dir / f'checkpoint_{step}.pkl'
  with open(checkpoint_path, 'wb') as f:
    pickle.dump(checkpoint, f)

  print(f"  Saved checkpoint to {checkpoint_path}")


def load_checkpoint(checkpoint_path):
  """Load training checkpoint from file.

  Args:
    checkpoint_path: Path to the checkpoint file

  Returns:
    Tuple of (step, params, metrics) from the checkpoint
  """
  checkpoint_path = Path(checkpoint_path)
  if not checkpoint_path.exists():
    raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

  print(f"Loading checkpoint from {checkpoint_path}...")
  with open(checkpoint_path, 'rb') as f:
    checkpoint = pickle.load(f)

  print(f"  Loaded checkpoint from step {checkpoint['step']}")
  return checkpoint['step'], checkpoint['params'], checkpoint['metrics']


def create_train_state(rng, gpt_model, model_config, optimizer):
  """Create initial training state with parameters and optimizer."""
  params = model.create_model_params(rng, gpt_model, model_config)

  # TrainState expects only trainable params, we'll handle buffers separately
  trainable_params = params['params']

  return train_state.TrainState.create(
    apply_fn=gpt_model.apply,
    params=trainable_params,
    tx=optimizer
  ), params['buffers']


def create_train_step(gpt_model):
  """Create JIT-compiled training step that computes loss and gradients."""
  @jax.jit
  def train_step(state, buffers, inputs, targets, rng):
    def loss_fn(trainable_params):
      params_with_buffers = {'params': trainable_params, 'buffers': buffers}
      return gpt_model.compute_loss(params_with_buffers, inputs, targets, rng, train=True)

    loss, grads = jax.value_and_grad(loss_fn)(state.params)
    return loss, grads
  return train_step


def create_accumulate_gradients_fn():
  """Create function to accumulate gradients across multiple batches."""
  @jax.jit
  def accumulate_gradients(accumulated_grads, new_grads):
    """Add new gradients to accumulated gradients."""
    return jax.tree.map(lambda a, n: a + n, accumulated_grads, new_grads)
  return accumulate_gradients


def create_apply_gradients_fn():
  """Create function to scale and apply accumulated gradients."""
  @jax.jit
  def apply_gradients(state, accumulated_grads, num_accumulation_steps):
    """Scale accumulated gradients and update model parameters."""
    # Average the accumulated gradients
    scaled_grads = jax.tree.map(lambda g: g / num_accumulation_steps, accumulated_grads)
    # Apply the averaged gradients
    state = state.apply_gradients(grads=scaled_grads)
    return state
  return apply_gradients


def stats_file_path(args):
  """Resolve where the JSONL stats log should go, or None if disabled.

  Defaults next to the TensorBoard logs so that `stats_viewer.py` and
  `tensorboard` can be pointed at the same directory.
  """
  if args.no_stats_file:
    return None
  if args.stats_file is not None:
    return args.stats_file
  base = args.logdir if args.logdir is not None else args.checkpoint_dir
  return str(Path(base) / stats_logger.STATS_FILENAME)


def create_eval_step(gpt_model):
  """Create non-JIT evaluation step to handle variable batch sizes."""
  def eval_step(trainable_params, buffers, inputs, targets):
    full_params = {'params': trainable_params, 'buffers': buffers}
    loss = gpt_model.compute_loss(full_params, inputs, targets, train=False)
    return loss
  return eval_step


def main():
  # Parse command line arguments
  parser = argparse.ArgumentParser(description='Train LLM with JAX')
  parser.add_argument('--train-steps', type=int, default=8000,
                      help='Number of training steps (default: 8000)')
  parser.add_argument('--batch-size', type=int, default=2,
                      help='Batch size (default: 2)')
  parser.add_argument('--learning-rate', type=float, default=5e-4,
                      help='Initial learning rate (default: 0.0005)')
  parser.add_argument('--weight-decay', type=float, default=0.1,
                      help='Weight decay for AdamW optimizer (default: 0.1)')
  parser.add_argument('--eval-every', type=int, default=200,
                      help='Evaluate every N steps (default: 200)')
  parser.add_argument('--checkpoint-every', type=int, default=1000,
                      help='Save checkpoint every N steps (default: 1000)')
  parser.add_argument('--checkpoint-dir', type=str, default='./checkpoints',
                      help='Directory to save checkpoints (default: ./checkpoints)')
  parser.add_argument('--warmup-steps', type=int, default=800,
                      help='Number of warmup steps for learning rate schedule (default: 800)')
  parser.add_argument('--train-ratio', type=float, default=0.9,
                      help='Train/val split ratio for local files only (default: 0.9)')
  parser.add_argument('--max-length', type=int, default=32,
                      help='Maximum sequence length (default: 32)')
  parser.add_argument('--model-name', type=str, default='gpt-124m-short-context',
                      help='Model name/config to use (default: gpt-124m-short-context)')
  parser.add_argument('--task-name', type=str, default='train',
                      help='Task name (train, instruction_tuning) for data loading (default: train)')
  parser.add_argument('--train-split', type=str, default='train',
                      help='Training dataset split (default: train)')
  parser.add_argument('--text-field', type=str, default='text',
                      help='Name of text field in HuggingFace dataset (default: text)')
  parser.add_argument('--resume-from', type=str, default=None,
                      help='Path to checkpoint file to resume training from (default: None)')
  parser.add_argument('--load-from', type=str, default=None,
                      help='Path to checkpoint file to load model parameters from (does not resume training state) (default: None)')
  parser.add_argument('--mixture-config', type=str, default=None,
                      help='Path to mixture config JSON file. If provided, trains on mixture of datasets (default: None)')
  parser.add_argument('--mixture-seed', type=int, default=42,
                      help='Random seed for mixture sampling (default: 42)')
  parser.add_argument('--val-batches', type=int, default=20,
                      help='Batches in the held-out validation set for --task-name train (default: 20)')
  parser.add_argument('--holdout-fraction', type=float,
                      default=data_utils_mixture.DEFAULT_HOLDOUT_FRACTION,
                      help='Fraction of mixture documents held out of training for validation (default: %(default)s)')
  parser.add_argument('--holdout-seed', type=int,
                      default=data_utils_mixture.DEFAULT_HOLDOUT_SEED,
                      help='Seed selecting which documents are held out; changing it changes the validation set (default: %(default)s)')
  parser.add_argument('--stats-every', type=int, default=2000,
                      help='Print mixture statistics every N steps (default: 2000)')
  parser.add_argument('--gradient-accumulation-steps', type=int, default=1,
                      help='Number of steps to accumulate gradients before updating (default: 1, no accumulation)')
  parser.add_argument('--logdir', type=str, default=None,
                      help='TensorBoard log directory (default: None, no TensorBoard logging)')
  parser.add_argument('--stats-file', type=str, default=None,
                      help='JSONL file for the stats viewer (default: stats.jsonl inside --logdir, '
                           'or inside --checkpoint-dir when no logdir is set)')
  parser.add_argument('--no-stats-file', action='store_true',
                      help='Disable JSONL stats logging entirely')
  args = parser.parse_args()

  # Check devices
  devices = jax.devices()
  print(f"\nDevices: {devices}")
  print(f"Backend: {jax.default_backend()}")

  model_config = model_configs.get_config(args.model_name)

  # Training configuration
  config = {
    'batch_size': args.batch_size,
    'train_steps': args.train_steps,
    'eval_every': args.eval_every,
    'checkpoint_every': args.checkpoint_every,
    'learning_rate': args.learning_rate,
    'weight_decay': args.weight_decay,
    'warmup_steps': args.warmup_steps,
    'train_ratio': args.train_ratio,
    'max_length': args.max_length,
    'model_name': args.model_name,
    'checkpoint_dir': args.checkpoint_dir,
    'stride': model_config['context_length'],
    'task_name': args.task_name,
    'train_split': args.train_split,
    'text_field': args.text_field,
    'resume_from': args.resume_from,
    'load_from': args.load_from,
    'mixture_config': args.mixture_config,
    'mixture_seed': args.mixture_seed,
    'val_batches': args.val_batches,
    'holdout_fraction': args.holdout_fraction,
    'holdout_seed': args.holdout_seed,
    'stats_every': args.stats_every,
    'gradient_accumulation_steps': args.gradient_accumulation_steps,
    'logdir': args.logdir,
    'stats_file': stats_file_path(args),
  }

  print("\nConfiguration:")
  for key, value in config.items():
    print(f"  {key}: {value}")

  gpt_tokenizer = tokenizer.get_tokenizer()

  # Load dataset
  print("\nLoading dataset...")
  train_iter, val_iter = load_data(config, gpt_tokenizer)

  # Cache validation batches for efficient evaluation
  print("Caching validation batches...")
  val_batches = []
  for val_inputs, val_targets in val_iter:
    val_batches.append((val_inputs, val_targets))
  print(f"Cached {len(val_batches)} validation batches")

  # Initialize model
  rng = jax.random.PRNGKey(42)
  rng, init_rng = jax.random.split(rng)

  print("\nInitializing model...")
  gpt_model = model.GPTModel(model_config)

  # Check for mutually exclusive checkpoint loading options
  if config['resume_from'] is not None and config['load_from'] is not None:
    raise ValueError("Cannot specify both --resume-from and --load-from. Use --resume-from to resume training or --load-from to only load model parameters.")

  # Load checkpoint if resuming
  checkpoint_data = None
  load_params_only = None
  start_step = 0
  if config['resume_from'] is not None:
    checkpoint_step, checkpoint_params, checkpoint_metrics = load_checkpoint(config['resume_from'])
    checkpoint_data = (checkpoint_step, checkpoint_params, checkpoint_metrics)
    start_step = checkpoint_step
    print(f"Resuming from step {start_step}")
    print(f"Adjusting learning rate schedule for remaining {config['train_steps'] - start_step} steps")
  elif config['load_from'] is not None:
    _, checkpoint_params, _ = load_checkpoint(config['load_from'])
    load_params_only = checkpoint_params
    print(f"Loaded model parameters from checkpoint (training starts from step 0)")

  # Create learning rate schedule: warmup + cosine decay
  # Adjust schedule based on starting step
  if start_step < config['warmup_steps']:
    # Still in warmup phase
    warmup_schedule = optax.linear_schedule(
      init_value=0.0,
      end_value=config['learning_rate'],
      transition_steps=config['warmup_steps'] - start_step
    )

    cosine_schedule = optax.cosine_decay_schedule(
      init_value=config['learning_rate'],
      decay_steps=config['train_steps'] - config['warmup_steps'],
      alpha=0.1  # Decay to 10% of peak LR
    )

    lr_schedule = optax.join_schedules(
      schedules=[warmup_schedule, cosine_schedule],
      boundaries=[config['warmup_steps'] - start_step]
    )
  else:
    # Past warmup, only cosine decay
    # Calculate what the LR should be at the resume point
    steps_into_decay = start_step - config['warmup_steps']
    total_decay_steps = config['train_steps'] - config['warmup_steps']
    remaining_decay_steps = config['train_steps'] - start_step

    # Safety check
    if remaining_decay_steps <= 0:
      raise ValueError(f"Invalid configuration: train_steps ({config['train_steps']}) must be greater than start_step ({start_step})")
    if total_decay_steps <= 0:
      raise ValueError(f"Invalid configuration: train_steps ({config['train_steps']}) must be greater than warmup_steps ({config['warmup_steps']})")

    # Calculate current LR using cosine formula
    alpha = 0.1
    progress = steps_into_decay / total_decay_steps
    current_lr = config['learning_rate'] * (alpha + (1 - alpha) * 0.5 * (1 + jnp.cos(jnp.pi * progress)))

    # Create schedule from current LR to minimum LR over remaining steps
    lr_schedule = optax.cosine_decay_schedule(
      init_value=float(current_lr),
      decay_steps=remaining_decay_steps,
      alpha=0.1
    )
    print(f"Continuing cosine decay from LR {current_lr:.6f} over {remaining_decay_steps} remaining steps")

  # Create optimizer with weight decay mask and learning rate schedule
  optimizer = optax.adamw(
    learning_rate=lr_schedule,
    weight_decay=config['weight_decay'],
    b2=0.95,  # GPT-2 recommended beta_2
    eps=1e-8,
    mask=mask_utils.decay_mask)

  # Create training state (or load from checkpoint)
  if checkpoint_data is not None:
    # Unpack checkpoint data
    checkpoint_step, checkpoint_params, checkpoint_metrics = checkpoint_data

    # Create state from checkpoint
    # Note: optimizer state will be reset (momentum, etc.) but params are restored
    state, buffers = create_train_state(init_rng, gpt_model, model_config, optimizer)
    state = state.replace(params=checkpoint_params)

    # Restore metrics
    metrics = checkpoint_metrics

    print(f"Loaded checkpoint from step {checkpoint_step}")
    print(f"Optimizer state reset (momentum cleared)")
  elif load_params_only is not None:
    # Create fresh training state
    state, buffers = create_train_state(init_rng, gpt_model, model_config, optimizer)

    # Load only the parameters
    state = state.replace(params=load_params_only)

    # Initialize metrics storage
    metrics = {
      'steps': [],
      'train_loss': [],
      'val_loss': [],
      'learning_rate': []
    }

    print(f"Loaded model parameters only (fresh optimizer and metrics)")
  else:
    # Create fresh training state
    state, buffers = create_train_state(init_rng, gpt_model, model_config, optimizer)

    # Initialize metrics storage
    metrics = {
      'steps': [],
      'train_loss': [],
      'val_loss': [],
      'learning_rate': []
    }

  # Count parameters
  full_params = {'params': state.params, 'buffers': buffers}
  num_params, _ = gpt_model.count_trainable_parameters(full_params)
  print(f"Model parameters: {num_params:,}")

  # Initialize TensorBoard writer
  writer = None
  if config['logdir'] is not None:
    logdir = Path(config['logdir'])
    logdir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(str(logdir))
    print(f"TensorBoard logging to: {logdir}")

  # Initialize JSONL stats log (read by stats_viewer.py)
  stats_log = None
  if config['stats_file'] is not None:
    stats_log = stats_logger.StatsLogger(
      config['stats_file'],
      total_steps=config['train_steps'],
      start_step=start_step,
      config={**config, 'num_params': int(num_params)})
    print(f"Stats logging to: {stats_log.path}")

  # Create training and evaluation step functions.
  train_step = create_train_step(gpt_model)
  eval_step = create_eval_step(gpt_model)
  accumulate_grads_fn = create_accumulate_gradients_fn()
  apply_grads_fn = create_apply_gradients_fn()

  # Create JIT-compiled generator for text generation
  generate_fn = tokenizer.build_generator(
    gpt_model,
    max_new_tokens=15,
    context_length=model_config['context_length'],
    temperature=1.0
  )

  # Training loop
  print("\n" + "-"*60)
  print("Starting training...")
  print("-"*60)

  start_time = time.time()
  best_loss = float('inf') if not metrics['val_loss'] else min(metrics['val_loss'])

  # Track tokens processed
  tokens_processed = 0

  # Initialize gradient accumulation
  accumulated_grads = None
  accumulated_loss = 0.0
  micro_step = 0

  # Track actual training step (for logging/checkpoints)
  actual_step = start_step
  # Last step whose mixture statistics were written, so the final flush below
  # does not duplicate a record already logged on a --stats-every boundary.
  last_sources_step = None
  for inputs, targets in train_iter:
    # Count tokens in this batch
    tokens_processed += inputs.size

    # Generate dropout key
    rng, dropout_rng = jax.random.split(rng)

    # Compute gradients for this micro-batch
    loss, grads = train_step(state, buffers, inputs, targets, dropout_rng)
    accumulated_loss += loss

    # Accumulate gradients
    if accumulated_grads is None:
      accumulated_grads = grads
    else:
      accumulated_grads = accumulate_grads_fn(accumulated_grads, grads)

    micro_step += 1

    # Apply gradients after accumulating enough micro-batches
    if micro_step >= config['gradient_accumulation_steps']:
      actual_step += 1
      if actual_step > config['train_steps']:
        break

      # Apply accumulated gradients
      state = apply_grads_fn(state, accumulated_grads, config['gradient_accumulation_steps'])

      # Average the loss over micro-batches
      train_loss = accumulated_loss / config['gradient_accumulation_steps']

      # Reset accumulation
      accumulated_grads = None
      accumulated_loss = 0.0
      micro_step = 0

      # Evaluation
      if actual_step % config['eval_every'] == 0 or actual_step == start_step + 1:
        # Evaluate on full validation set (no dropout)
        val_losses = []
        for val_inputs, val_targets in val_batches:
          val_loss = eval_step(state.params, buffers, val_inputs, val_targets)
          val_losses.append(float(val_loss))

        val_loss = jnp.mean(jnp.array(val_losses))

        # Track best loss
        if val_loss < best_loss:
          best_loss = val_loss

        # Get current learning rate by passing steps since resume to adjusted schedule
        schedule_step = actual_step - start_step
        current_lr = lr_schedule(schedule_step)

        # Store metrics
        metrics['steps'].append(actual_step)
        metrics['train_loss'].append(float(train_loss))
        metrics['val_loss'].append(float(val_loss))
        metrics['learning_rate'].append(float(current_lr))

        elapsed = time.time() - start_time

        # Log to TensorBoard
        if writer is not None:
          writer.add_scalar('loss/train', float(train_loss), actual_step)
          writer.add_scalar('loss/val', float(val_loss), actual_step)
          writer.add_scalar('loss/best', best_loss, actual_step)
          writer.add_scalar('learning_rate', float(current_lr), actual_step)
          writer.add_scalar('throughput/tokens_per_sec', tokens_processed / elapsed, actual_step)
          writer.add_scalar('throughput/tokens_total', tokens_processed, actual_step)

        # Log to the JSONL stats file
        if stats_log is not None:
          stats_log.log_scalars(actual_step, {
            'loss/train': float(train_loss),
            'loss/val': float(val_loss),
            'loss/best': float(best_loss),
            'perplexity/train': float(jnp.exp(train_loss)),
            'perplexity/val': float(jnp.exp(val_loss)),
            'learning_rate': float(current_lr),
            'throughput/tokens_per_sec': tokens_processed / elapsed,
            'throughput/tokens_total': tokens_processed,
          })

        effective_batch_size = config['batch_size'] * config['gradient_accumulation_steps']
        samples_per_sec = (actual_step - start_step) * effective_batch_size / elapsed
        tokens_per_sec = tokens_processed / elapsed

        print(f"Step {actual_step:5d} | "
           f"Train Loss: {train_loss:.4f} | "
           f"Val Loss: {val_loss:.4f} | "
           f"Best Loss: {best_loss:.4f} | "
           f"Tokens: {tokens_processed:,} | "
           f"{tokens_per_sec:.0f} tok/s")

        # Save checkpoint
        if actual_step % config['checkpoint_every'] == 0:
          rng, gen_rng = jax.random.split(rng)
          # Generate sample text
          token_ids = tokenizer.text_to_token_ids(gpt_tokenizer, "Every effort moves you")
          predicted_token_ids = generate_fn(state.params, buffers, token_ids, gen_rng)
          generated_text = tokenizer.token_ids_to_text(gpt_tokenizer, predicted_token_ids)
          print("\n--- Sample Generated Text ---")
          print(generated_text)
          print("-----------------------------\n")

          print("Saving checkpoint...")
          # Save checkpoint with actual_step for proper resuming
          checkpoint_state = state.replace(step=actual_step)
          save_checkpoint(config['checkpoint_dir'], actual_step, checkpoint_state, metrics)

      # Print mixture statistics periodically
      if config['mixture_config'] is not None and actual_step % config['stats_every'] == 0:
        train_iter.print_stats()
        if stats_log is not None:
          stats_log.log_sources(actual_step, train_iter.get_stats(),
                                batches=train_iter.batches_generated)
          last_sources_step = actual_step

  total_time = time.time() - start_time

  print("\n" + "-"*60)
  print("Training completed!")
  print("-"*60)
  print(f"Total time: {total_time:.2f} seconds")
  effective_batch_size = config['batch_size'] * config['gradient_accumulation_steps']
  steps_trained = actual_step - start_step
  print(f"Average throughput: {steps_trained * effective_batch_size / total_time:.0f} samples/s")
  print(f"Final train loss: {metrics['train_loss'][-1]:.4f}")
  print(f"Final val loss: {metrics['val_loss'][-1]:.4f}")

  # Save final checkpoint
  print("\nSaving final checkpoint...")
  final_state = state.replace(step=actual_step)
  save_checkpoint(config['checkpoint_dir'], 'final', final_state, metrics)

  # Close TensorBoard writer
  if writer is not None:
    writer.close()
    print("TensorBoard logs saved")

  # Record the final mixture state, then close the stats log
  if stats_log is not None:
    if config['mixture_config'] is not None and last_sources_step != actual_step:
      stats_log.log_sources(actual_step, train_iter.get_stats(),
                            batches=train_iter.batches_generated)
    stats_log.close()
    print(f"Stats log saved to {stats_log.path}")

  print("\n" + "="*60)
  print("All done! ✓")
  print("="*60 + "\n")


if __name__ == "__main__":
  main()
