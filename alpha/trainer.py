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

from lib import data_utils
from lib import tokenizer
from lib import model
from lib import model_configs


def load_validation_data(config):
    """Load validation data with fallback to train split if validation doesn't exist.
    
    Args:
        config: Configuration dict with dataset settings
        
    Returns:
        Validation data dict suitable for get_dataset()
    """
    try:
        return data_utils.get_data(
            source='huggingface',
            dataset_name=config['dataset_name'],
            split=config['val_split'],
            text_field=config['text_field']
        )
    except Exception:
        print(f"  Validation split '{config['val_split']}' not found, using subset of train split instead")
        # Fallback: use train split with take() to get a small validation set
        from datasets import load_dataset
        
        if config['dataset_name'] == "wikipedia":
            val_ds = load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True)
        elif config['dataset_name'] == "fineweb":
            val_ds = load_dataset("HuggingFaceFW/fineweb", name="CC-MAIN-2024-10", split="train", streaming=True)
        else:
            val_ds = load_dataset(config['dataset_name'], split="train", streaming=True)
        
        # Take small subset for validation (e.g., first 1000 documents)
        val_ds = val_ds.take(1000)
        return {"type": "streaming", "dataset": val_ds, "text_field": config['text_field']}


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
    """Create JIT-compiled training step with static arguments."""
    @jax.jit
    def train_step(state, buffers, inputs, targets, rng):
        def loss_fn(trainable_params):
            params_with_buffers = {'params': trainable_params, 'buffers': buffers}
            return gpt_model.compute_loss(params_with_buffers, inputs, targets, rng, train=True)
        
        loss, grads = jax.value_and_grad(loss_fn)(state.params)
        state = state.apply_gradients(grads=grads)
        return state, loss
    return train_step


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
    parser.add_argument('--data-source', type=str, default='local',
                        choices=['local', 'huggingface'],
                        help='Data source: local file or huggingface dataset (default: local)')
    parser.add_argument('--dataset-name', type=str, default=None,
                        help='HuggingFace dataset name (e.g., wikipedia, wikitext, openwebtext)')
    parser.add_argument('--train-split', type=str, default='train',
                        help='Training dataset split (default: train)')
    parser.add_argument('--val-split', type=str, default='validation',
                        help='Validation dataset split (default: validation)')
    parser.add_argument('--text-field', type=str, default='text',
                        help='Name of text field in HuggingFace dataset (default: text)')
    parser.add_argument('--resume-from', type=str, default=None,
                        help='Path to checkpoint file to resume training from (default: None)')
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
        'data_source': args.data_source,
        'dataset_name': args.dataset_name,
        'train_split': args.train_split,
        'val_split': args.val_split,
        'text_field': args.text_field,
        'resume_from': args.resume_from,
    }

    print("\nConfiguration:")
    for key, value in config.items():
        print(f"  {key}: {value}")

    gpt_tokenizer = tokenizer.get_tokenizer()

    # Load dataset
    print("\nLoading dataset...")
    
    if config['data_source'] == 'local':
        # For local files, load once and use train_ratio for split
        print("Loading training data...")
        train_data = data_utils.get_data(source='local')
        train_iter = data_utils.get_dataset(
            train_data, gpt_tokenizer, config['max_length'], 
            config['batch_size'], config['stride'],
            train_ratio=config['train_ratio'], repeat=True)
        
        print("Loading validation data...")
        val_data = data_utils.get_data(source='local')
        val_iter = data_utils.get_dataset(
            val_data, gpt_tokenizer, config['max_length'],
            config['batch_size'], config['stride'],
            train_ratio=0.1, repeat=False)  # Use last 10% for validation
    else:
        # For HuggingFace, load separate train and validation splits
        print("Loading training data...")
        train_data = data_utils.get_data(
            source='huggingface',
            dataset_name=config['dataset_name'],
            split=config['train_split'],
            text_field=config['text_field']
        )
        train_iter = data_utils.get_dataset(
            train_data, gpt_tokenizer, config['max_length'],
            config['batch_size'], config['stride'], repeat=True)
        
        print("Loading validation data...")
        val_data = load_validation_data(config)
        val_iter = data_utils.get_dataset(
            val_data, gpt_tokenizer, config['max_length'],
            config['batch_size'], config['stride'], repeat=False)
    
    # Wrap iterators to convert to JAX arrays
    train_iter = data_utils.ds_as_jax(train_iter)
    
    # Cache validation batches for efficient evaluation
    print("Caching validation batches...")
    val_batches = []
    for val_inputs, val_targets in data_utils.ds_as_jax(val_iter):
        val_batches.append((val_inputs, val_targets))
    print(f"Cached {len(val_batches)} validation batches")
    
    # Initialize model
    rng = jax.random.PRNGKey(42)
    rng, init_rng = jax.random.split(rng)
    
    print("\nInitializing model...")
    gpt_model = model.GPTModel(model_config)
    
    # Create decay mask function for optimizer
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
    
    # Create optimizer with weight decay mask
    optimizer = optax.adamw(
        learning_rate=config['learning_rate'], 
        weight_decay=config['weight_decay'], 
        eps=1e-8,
        mask=decay_mask)
    
    # Create training state (or load from checkpoint)
    if config['resume_from'] is not None:
        # Load checkpoint
        checkpoint_step, checkpoint_params, checkpoint_metrics = load_checkpoint(config['resume_from'])
        
        # Create state from checkpoint
        state, buffers = create_train_state(init_rng, gpt_model, model_config, optimizer)
        state = state.replace(step=checkpoint_step, params=checkpoint_params)
        
        # Restore metrics
        metrics = checkpoint_metrics
        start_step = checkpoint_step
        
        print(f"Resuming from step {start_step}")
    else:
        # Create fresh training state
        state, buffers = create_train_state(init_rng, gpt_model, model_config, optimizer)
        start_step = 0
        
        # Initialize metrics storage
        metrics = {
            'steps': [],
            'train_loss': [],
            'val_loss': []
        }
    
    # Count parameters
    full_params = {'params': state.params, 'buffers': buffers}
    num_params, _ = gpt_model.count_trainable_parameters(full_params)
    print(f"Model parameters: {num_params:,}")

    # Create training and evaluation step functions.
    train_step = create_train_step(gpt_model)
    eval_step = create_eval_step(gpt_model)
    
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
    
    step = start_step
    for inputs, targets in train_iter:
        step += 1
        if step > config['train_steps']:
            break
        
        # Generate dropout key
        rng, dropout_rng = jax.random.split(rng)
        
        # Training step using TrainState
        state, train_loss = train_step(state, buffers, inputs, targets, dropout_rng)
        
        # Evaluation
        if step % config['eval_every'] == 0 or step == 1:
            # Evaluate on full validation set (no dropout)
            val_losses = []
            for val_inputs, val_targets in val_batches:
                val_loss = eval_step(state.params, buffers, val_inputs, val_targets)
                val_losses.append(float(val_loss))
            
            val_loss = jnp.mean(jnp.array(val_losses))
            
            # Track best loss
            if val_loss < best_loss:
                best_loss = val_loss
            
            # Store metrics
            metrics['steps'].append(step)
            metrics['train_loss'].append(float(train_loss))
            metrics['val_loss'].append(float(val_loss))
            
            elapsed = time.time() - start_time
            samples_per_sec = step * config['batch_size'] / elapsed
            
            print(f"Step {step:5d} | "
                  f"Train Loss: {train_loss:.4f} | "
                  f"Val Loss: {val_loss:.4f} | "
                  f"Best Loss: {best_loss:.4f} | "
                  f"{samples_per_sec:.0f} samples/s")
            
            # Save checkpoint
            if step % config['checkpoint_every'] == 0:
                rng, gen_rng = jax.random.split(rng)
                # Generate sample text
                token_ids = tokenizer.text_to_token_ids(gpt_tokenizer, "Every effort moves you")
                predicted_token_ids = generate_fn(state.params, buffers, token_ids, gen_rng)
                generated_text = tokenizer.token_ids_to_text(gpt_tokenizer, predicted_token_ids)
                print("\n--- Sample Generated Text ---")
                print(generated_text)
                print("-----------------------------\n")
                
                print("Saving checkpoint...")
                save_checkpoint(config['checkpoint_dir'], step, state, metrics)
    
    total_time = time.time() - start_time
    
    print("\n" + "-"*60)
    print("Training completed!")
    print("-"*60)
    print(f"Total time: {total_time:.2f} seconds")
    print(f"Average throughput: {config['train_steps'] * config['batch_size'] / total_time:.0f} samples/s")
    print(f"Final train loss: {metrics['train_loss'][-1]:.4f}")
    print(f"Final val loss: {metrics['val_loss'][-1]:.4f}")

    # Save final checkpoint
    print("\nSaving final checkpoint...")
    save_checkpoint(config['checkpoint_dir'], 'final', state, metrics)
    
    print("\n" + "="*60)
    print("All done! ✓")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
