"""
Plot training metrics from saved checkpoints.
"""
import pickle
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def load_checkpoint_metrics(checkpoint_path):
    """Load metrics from a checkpoint file."""
    with open(checkpoint_path, 'rb') as f:
        checkpoint = pickle.load(f)
    return checkpoint.get('metrics', None), checkpoint.get('step', None)


def collect_all_metrics(checkpoint_dir):
    """Collect metrics from all checkpoints in directory."""
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_files = sorted(checkpoint_dir.glob('checkpoint_*.pkl'))
    
    all_steps = []
    all_train_loss = []
    all_val_loss = []
    
    for cp_file in checkpoint_files:
        # Skip final checkpoint as it has same name pattern
        if 'final' in cp_file.name:
            continue
            
        try:
            metrics, step = load_checkpoint_metrics(cp_file)
            if metrics and 'steps' in metrics:
                # Each checkpoint contains cumulative metrics up to that point
                steps = metrics['steps']
                train_loss = metrics['train_loss']
                val_loss = metrics['val_loss']
                
                # Use the checkpoint with most complete data
                if len(steps) > len(all_steps):
                    all_steps = steps
                    all_train_loss = train_loss
                    all_val_loss = val_loss
                    
        except Exception as e:
            print(f"Warning: Could not load {cp_file.name}: {e}")
            continue
    
    return all_steps, all_train_loss, all_val_loss


def plot_training_curves(steps, train_loss, val_loss, save_path=None, show=True):
    """Plot training and validation loss curves."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.plot(steps, train_loss, label='Training Loss', linewidth=2, marker='o', markersize=4)
    ax.plot(steps, val_loss, label='Validation Loss', linewidth=2, marker='s', markersize=4)
    
    ax.set_xlabel('Training Step', fontsize=12)
    ax.set_ylabel('Loss', fontsize=12)
    ax.set_title('Training Progress', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    # Add some statistics
    if len(val_loss) > 0:
        min_val_loss = min(val_loss)
        min_val_step = steps[val_loss.index(min_val_loss)]
        ax.axhline(y=min_val_loss, color='r', linestyle='--', alpha=0.5, linewidth=1)
        ax.text(0.02, 0.98, f'Best Val Loss: {min_val_loss:.4f} @ step {min_val_step}',
                transform=ax.transAxes, fontsize=10, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    if show:
        plt.show()
    
    return fig


def plot_loss_comparison(steps, train_loss, val_loss, save_path=None, show=True):
    """Plot training curves with additional analysis."""
    fig, axes = plt.subplots(2, 1, figsize=(12, 10))
    
    # Main loss curves
    ax1 = axes[0]
    ax1.plot(steps, train_loss, label='Training Loss', linewidth=2, marker='o', markersize=4)
    ax1.plot(steps, val_loss, label='Validation Loss', linewidth=2, marker='s', markersize=4)
    ax1.set_xlabel('Training Step', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    
    # Loss gap (overfitting indicator)
    ax2 = axes[1]
    loss_gap = [v - t for t, v in zip(train_loss, val_loss)]
    ax2.plot(steps, loss_gap, label='Val - Train Loss', linewidth=2, marker='d', 
             markersize=4, color='purple')
    ax2.axhline(y=0, color='black', linestyle='-', alpha=0.3, linewidth=1)
    ax2.set_xlabel('Training Step', fontsize=12)
    ax2.set_ylabel('Loss Difference', fontsize=12)
    ax2.set_title('Generalization Gap (Overfitting Indicator)', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)
    
    # Add annotation
    if len(loss_gap) > 0:
        avg_gap = np.mean(loss_gap)
        final_gap = loss_gap[-1]
        ax2.text(0.02, 0.98, f'Avg Gap: {avg_gap:.4f}\nFinal Gap: {final_gap:.4f}',
                transform=ax2.transAxes, fontsize=10, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Detailed plot saved to {save_path}")
    
    if show:
        plt.show()
    
    return fig


def print_summary(steps, train_loss, val_loss):
    """Print summary statistics."""
    print("\n" + "="*60)
    print("Training Summary")
    print("="*60)
    
    if len(steps) == 0:
        print("No data available")
        return
    
    print(f"Total steps: {steps[-1]}")
    print(f"Number of evaluation points: {len(steps)}")
    
    print(f"\nTraining Loss:")
    print(f"  Initial: {train_loss[0]:.4f}")
    print(f"  Final:   {train_loss[-1]:.4f}")
    print(f"  Best:    {min(train_loss):.4f}")
    print(f"  Change:  {train_loss[-1] - train_loss[0]:.4f}")
    
    print(f"\nValidation Loss:")
    print(f"  Initial: {val_loss[0]:.4f}")
    print(f"  Final:   {val_loss[-1]:.4f}")
    print(f"  Best:    {min(val_loss):.4f} @ step {steps[val_loss.index(min(val_loss))]}")
    print(f"  Change:  {val_loss[-1] - val_loss[0]:.4f}")
    
    # Overfitting analysis
    final_gap = val_loss[-1] - train_loss[-1]
    print(f"\nGeneralization Gap (Val - Train):")
    print(f"  Final: {final_gap:.4f}")
    
    if final_gap > 0.5:
        print("  ⚠️  Large gap - possible overfitting")
    elif final_gap < 0:
        print("  ⚠️  Negative gap - validation easier than training")
    else:
        print("  ✓ Reasonable gap")
    
    print("="*60 + "\n")


def main():
    parser = argparse.ArgumentParser(description='Plot training metrics from checkpoints')
    parser.add_argument('--checkpoint-dir', type=str, default='./checkpoints',
                        help='Directory containing checkpoints (default: ./checkpoints)')
    parser.add_argument('--output', type=str, default=None,
                        help='Output path for plot image (default: display only)')
    parser.add_argument('--detailed', action='store_true',
                        help='Generate detailed analysis plots')
    parser.add_argument('--no-show', action='store_true',
                        help='Do not display plot window (useful with --output)')
    args = parser.parse_args()
    
    print(f"Loading checkpoints from: {args.checkpoint_dir}")
    steps, train_loss, val_loss = collect_all_metrics(args.checkpoint_dir)
    
    if len(steps) == 0:
        print("No metrics found in checkpoints!")
        return
    
    print(f"Found {len(steps)} evaluation points")
    
    # Print summary
    print_summary(steps, train_loss, val_loss)
    
    # Generate plots
    show_plot = not args.no_show
    
    if args.detailed:
        output_path = args.output if args.output else 'training_detailed.png'
        plot_loss_comparison(steps, train_loss, val_loss, 
                           save_path=output_path if args.output or args.no_show else None,
                           show=show_plot)
    else:
        output_path = args.output if args.output else 'training_curves.png'
        plot_training_curves(steps, train_loss, val_loss,
                           save_path=output_path if args.output or args.no_show else None,
                           show=show_plot)


if __name__ == "__main__":
    main()
