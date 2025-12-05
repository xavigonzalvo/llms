"""
Compare training losses between PyTorch and JAX implementations.
"""
import pickle
import argparse
from pathlib import Path
import matplotlib.pyplot as plt


def load_jax_metrics(checkpoint_path):
    """Load metrics from JAX checkpoint."""
    with open(checkpoint_path, 'rb') as f:
        checkpoint = pickle.load(f)
    return checkpoint['metrics']


def load_pytorch_metrics(checkpoint_path):
    """Load metrics from PyTorch checkpoint."""
    with open(checkpoint_path, 'rb') as f:
        metrics = pickle.load(f)
    return metrics


def plot_comparison(jax_metrics, torch_metrics, save_path='loss_comparison.pdf'):
    """Plot training and validation losses for both implementations."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Training Loss Comparison - both on same x-axis (steps)
    ax1.plot(jax_metrics['steps'], jax_metrics['train_loss'], 
             'b-', label='JAX', linewidth=2, marker='o', markersize=4)
    ax1.plot(torch_metrics['steps'], torch_metrics['train_loss'], 
             'r--', label='PyTorch', linewidth=2, marker='s', markersize=4)
    ax1.set_xlabel('Training Steps', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Training Loss Comparison', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    
    # Validation Loss Comparison - both on same x-axis (steps)
    ax2.plot(jax_metrics['steps'], jax_metrics['val_loss'], 
             'b-', label='JAX', linewidth=2, marker='o', markersize=4)
    ax2.plot(torch_metrics['steps'], torch_metrics['val_loss'], 
             'r--', label='PyTorch', linewidth=2, marker='s', markersize=4)
    ax2.set_xlabel('Training Steps', fontsize=12)
    ax2.set_ylabel('Loss', fontsize=12)
    ax2.set_title('Validation Loss Comparison', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ Plot saved to {save_path}")
    plt.close()
    
    # Print summary statistics
    print("\n" + "="*60)
    print("Summary Statistics")
    print("="*60)
    print(f"\nJAX:")
    print(f"  Final Train Loss: {jax_metrics['train_loss'][-1]:.4f}")
    print(f"  Final Val Loss:   {jax_metrics['val_loss'][-1]:.4f}")
    print(f"  Min Train Loss:   {min(jax_metrics['train_loss']):.4f}")
    print(f"  Min Val Loss:     {min(jax_metrics['val_loss']):.4f}")
    
    print(f"\nPyTorch:")
    print(f"  Final Train Loss: {torch_metrics['train_loss'][-1]:.4f}")
    print(f"  Final Val Loss:   {torch_metrics['val_loss'][-1]:.4f}")
    print(f"  Min Train Loss:   {min(torch_metrics['train_loss']):.4f}")
    print(f"  Min Val Loss:     {min(torch_metrics['val_loss']):.4f}")
    
    print(f"\nDifference (JAX - PyTorch):")
    print(f"  Final Train Loss: {jax_metrics['train_loss'][-1] - torch_metrics['train_loss'][-1]:.4f}")
    print(f"  Final Val Loss:   {jax_metrics['val_loss'][-1] - torch_metrics['val_loss'][-1]:.4f}")


def main():
    parser = argparse.ArgumentParser(description='Compare PyTorch and JAX training losses')
    parser.add_argument('--jax-checkpoint', type=str, 
                        default='checkpoints/checkpoint_alexnet_final.pkl',
                        help='Path to JAX checkpoint with metrics')
    parser.add_argument('--pytorch-checkpoint', type=str,
                        default='checkpoints/pytorch_metrics.pkl',
                        help='Path to PyTorch metrics checkpoint')
    parser.add_argument('--output', type=str, default='loss_comparison.pdf',
                        help='Output plot filename')
    args = parser.parse_args()
    
    # Load JAX metrics
    print("\n" + "="*60)
    print("Loading JAX Metrics")
    print("="*60)
    jax_checkpoint_path = Path(args.jax_checkpoint)
    if not jax_checkpoint_path.exists():
        print(f"Error: JAX checkpoint not found at {jax_checkpoint_path}")
        print("Please run: python trainer.py")
        return
    
    jax_metrics = load_jax_metrics(jax_checkpoint_path)
    print(f"✓ Loaded JAX metrics from {jax_checkpoint_path}")
    print(f"  Steps: {len(jax_metrics['steps'])}")
    print(f"  Train losses: {len(jax_metrics['train_loss'])}")
    print(f"  Val losses: {len(jax_metrics['val_loss'])}")
    
    # Load PyTorch metrics
    print("\n" + "="*60)
    print("Loading PyTorch Metrics")
    print("="*60)
    pytorch_checkpoint_path = Path(args.pytorch_checkpoint)
    if not pytorch_checkpoint_path.exists():
        print(f"Error: PyTorch checkpoint not found at {pytorch_checkpoint_path}")
        print("Please run: python torch/gpt_train.py")
        return
    
    pytorch_metrics = load_pytorch_metrics(pytorch_checkpoint_path)
    print(f"✓ Loaded PyTorch metrics from {pytorch_checkpoint_path}")
    print(f"  Steps: {len(pytorch_metrics['steps'])}")
    print(f"  Train losses: {len(pytorch_metrics['train_loss'])}")
    print(f"  Val losses: {len(pytorch_metrics['val_loss'])}")
    
    # Plot comparison
    print("\n" + "="*60)
    print("Creating Comparison Plot")
    print("="*60)
    plot_comparison(jax_metrics, pytorch_metrics, args.output)


if __name__ == "__main__":
    main()
