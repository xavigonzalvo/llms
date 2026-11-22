"""
Plot training metrics from saved checkpoints.
"""
import os
import sys
import warnings

# Must set these BEFORE importing jax
os.environ['JAX_PLATFORMS'] = 'cpu'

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
  """Load metrics from the last checkpoint which contains all cumulative metrics."""
  checkpoint_dir = Path(checkpoint_dir)

  # Check for final checkpoint first
  final_checkpoint = checkpoint_dir / 'checkpoint_final.pkl'
  if final_checkpoint.exists():
    try:
      metrics, step = load_checkpoint_metrics(final_checkpoint)
      if metrics and 'steps' in metrics:
        print(f"Loaded metrics from {final_checkpoint.name}")
        train_ppl = [np.exp(loss) for loss in metrics['train_loss']]
        val_ppl = [np.exp(loss) for loss in metrics['val_loss']]
        return metrics['steps'], metrics['train_loss'], metrics['val_loss'], train_ppl, val_ppl
    except Exception as e:
      print(f"Warning: Could not load {final_checkpoint.name}: {e}")

  # Find all checkpoint files
  checkpoint_files = list(checkpoint_dir.glob('checkpoint_*.pkl'))

  if not checkpoint_files:
    # ./checkpoints holds one directory per run rather than checkpoints
    # themselves, so pointing here is a near-miss worth naming: without this
    # the caller just gets "0 steps" and no idea why.
    runs = sorted(child.name for child in checkpoint_dir.glob('*')
                  if child.is_dir() and (
                    any(child.glob('checkpoint_*.pkl'))
                    or (child / 'stats.jsonl').exists()))
    if runs:
      print(f"No checkpoints directly in {checkpoint_dir}; it holds "
            f"{len(runs)} run(s). Point --checkpoint-dir at one of:")
      for run in runs:
        print(f"  {checkpoint_dir / run}")
    return [], [], [], [], []

  # Sort by checkpoint number (extract number from checkpoint_XXXX.pkl)
  def get_checkpoint_number(path):
    try:
      # Extract number from checkpoint_XXXX.pkl or checkpoint_final.pkl
      name = path.stem  # Remove .pkl extension
      if name == 'checkpoint_final':
        return float('inf')  # Final should come last
      number_part = name.split('_')[1]
      return int(number_part)
    except (IndexError, ValueError):
      return -1

  checkpoint_files.sort(key=get_checkpoint_number)
  latest_checkpoint = checkpoint_files[-1]

  try:
    metrics, step = load_checkpoint_metrics(latest_checkpoint)
    if metrics and 'steps' in metrics:
      print(f"Loaded metrics from {latest_checkpoint.name}")
      train_ppl = [np.exp(loss) for loss in metrics['train_loss']]
      val_ppl = [np.exp(loss) for loss in metrics['val_loss']]
      return metrics['steps'], metrics['train_loss'], metrics['val_loss'], train_ppl, val_ppl
  except Exception as e:
    print(f"Warning: Could not load {latest_checkpoint.name}: {e}")

  return [], [], [], [], []


def plot_training_curves(steps, train_loss, val_loss, train_ppl, val_ppl, save_path=None, show=True):
  """Plot training and validation loss curves with perplexity."""
  fig, axes = plt.subplots(1, 2, figsize=(16, 6))
  ax = axes[0]

  # Plot raw data with markers (lighter)
  ax.plot(steps, train_loss, label='Training Loss', linewidth=1, marker='o',
          markersize=3, alpha=0.3, color='tab:blue')
  ax.plot(steps, val_loss, label='Validation Loss', linewidth=1, marker='s',
          markersize=3, alpha=0.3, color='tab:orange')

  # Compute and plot smoothed versions
  if len(steps) > 1:
    from scipy.ndimage import gaussian_filter1d
    sigma = max(1, len(steps) // 20)  # Adaptive smoothing based on data length
    train_smooth = gaussian_filter1d(train_loss, sigma=sigma)
    val_smooth = gaussian_filter1d(val_loss, sigma=sigma)

    ax.plot(steps, train_smooth, label='Training Loss (smooth)', linewidth=2.5,
            color='tab:blue')
    ax.plot(steps, val_smooth, label='Validation Loss (smooth)', linewidth=2.5,
            color='tab:orange')

  ax.set_xlabel('Training Step', fontsize=12)
  ax.set_ylabel('Loss', fontsize=12)
  ax.set_title('Loss Curves', fontsize=14, fontweight='bold')
  ax.legend(fontsize=11)
  ax.grid(True, alpha=0.3)

  # Ensure x-axis shows full range
  if len(steps) > 0:
    ax.set_xlim(left=0, right=max(steps) * 1.02)

  # Add some statistics
  if len(val_loss) > 0:
    min_val_loss = min(val_loss)
    min_val_step = steps[val_loss.index(min_val_loss)]
    ax.axhline(y=min_val_loss, color='r', linestyle='--', alpha=0.5, linewidth=1)
    ax.text(0.02, 0.98, f'Best Val Loss: {min_val_loss:.4f} @ step {min_val_step}',
        transform=ax.transAxes, fontsize=10, verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

  # Plot perplexity on second subplot
  ax2 = axes[1]

  # Plot raw data with markers (lighter)
  ax2.plot(steps, train_ppl, label='Training Perplexity', linewidth=1, marker='o',
           markersize=3, alpha=0.3, color='tab:blue')
  ax2.plot(steps, val_ppl, label='Validation Perplexity', linewidth=1, marker='s',
           markersize=3, alpha=0.3, color='tab:orange')

  # Compute and plot smoothed versions
  if len(steps) > 1:
    from scipy.ndimage import gaussian_filter1d
    sigma = max(1, len(steps) // 20)  # Adaptive smoothing based on data length
    train_ppl_smooth = gaussian_filter1d(train_ppl, sigma=sigma)
    val_ppl_smooth = gaussian_filter1d(val_ppl, sigma=sigma)

    ax2.plot(steps, train_ppl_smooth, label='Training Perplexity (smooth)', linewidth=2.5,
             color='tab:blue')
    ax2.plot(steps, val_ppl_smooth, label='Validation Perplexity (smooth)', linewidth=2.5,
             color='tab:orange')

  ax2.set_xlabel('Training Step', fontsize=12)
  ax2.set_ylabel('Perplexity (log scale)', fontsize=12)
  ax2.set_title('Perplexity Curves', fontsize=14, fontweight='bold')
  ax2.set_yscale('log')
  ax2.legend(fontsize=11)
  ax2.grid(True, alpha=0.3, which='both')

  if len(steps) > 0:
    ax2.set_xlim(left=0, right=max(steps) * 1.02)

  # Add perplexity statistics
  if len(val_ppl) > 0:
    min_val_ppl = min(val_ppl)
    min_val_ppl_step = steps[val_ppl.index(min_val_ppl)]
    ax2.axhline(y=min_val_ppl, color='r', linestyle='--', alpha=0.5, linewidth=1)
    ax2.text(0.02, 0.98, f'Best Val Perplexity: {min_val_ppl:.2f} @ step {min_val_ppl_step}',
        transform=ax2.transAxes, fontsize=10, verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

  plt.tight_layout()

  if save_path:
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Plot saved to {save_path}")

  if show:
    plt.show()

  return fig


def plot_loss_comparison(steps, train_loss, val_loss, train_ppl, val_ppl, save_path=None, show=True):
  """Plot training curves with additional analysis."""
  fig, axes = plt.subplots(2, 2, figsize=(16, 10))

  # Main loss curves
  ax1 = axes[0]
  ax1.plot(steps, train_loss, label='Training Loss', linewidth=2, marker='o', markersize=4)
  ax1.plot(steps, val_loss, label='Validation Loss', linewidth=2, marker='s', markersize=4)
  ax1.set_xlabel('Training Step', fontsize=12)
  ax1.set_ylabel('Loss', fontsize=12)
  ax1.set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
  ax1.legend(fontsize=11)
  ax1.grid(True, alpha=0.3)

  # Perplexity curves
  ax2 = axes[0, 1]
  ax2.plot(steps, train_ppl, label='Training Perplexity', linewidth=2, marker='o', markersize=4)
  ax2.plot(steps, val_ppl, label='Validation Perplexity', linewidth=2, marker='s', markersize=4)
  ax2.set_xlabel('Training Step', fontsize=12)
  ax2.set_ylabel('Perplexity (log scale)', fontsize=12)
  ax2.set_title('Training and Validation Perplexity', fontsize=14, fontweight='bold')
  ax2.set_yscale('log')
  ax2.legend(fontsize=11)
  ax2.grid(True, alpha=0.3, which='both')

  # Loss gap (overfitting indicator)
  ax3 = axes[1, 0]
  loss_gap = [v - t for t, v in zip(train_loss, val_loss)]
  ax3.plot(steps, loss_gap, label='Val - Train Loss', linewidth=2, marker='d',
      markersize=4, color='purple')
  ax3.axhline(y=0, color='black', linestyle='-', alpha=0.3, linewidth=1)
  ax3.set_xlabel('Training Step', fontsize=12)
  ax3.set_ylabel('Loss Difference', fontsize=12)
  ax3.set_title('Generalization Gap (Overfitting Indicator)', fontsize=14, fontweight='bold')
  ax3.legend(fontsize=11)
  ax3.grid(True, alpha=0.3)

  # Add annotation
  if len(loss_gap) > 0:
    avg_gap = np.mean(loss_gap)
    final_gap = loss_gap[-1]
    ax3.text(0.02, 0.98, f'Avg Gap: {avg_gap:.4f}\nFinal Gap: {final_gap:.4f}',
        transform=ax3.transAxes, fontsize=10, verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))

  # Perplexity gap
  ax4 = axes[1, 1]
  ppl_gap = [v - t for t, v in zip(train_ppl, val_ppl)]
  ax4.plot(steps, ppl_gap, label='Val - Train Perplexity', linewidth=2, marker='d',
      markersize=4, color='green')
  ax4.axhline(y=0, color='black', linestyle='-', alpha=0.3, linewidth=1)
  ax4.set_xlabel('Training Step', fontsize=12)
  ax4.set_ylabel('Perplexity Difference', fontsize=12)
  ax4.set_title('Perplexity Gap', fontsize=14, fontweight='bold')
  ax4.legend(fontsize=11)
  ax4.grid(True, alpha=0.3)

  # Add annotation
  if len(ppl_gap) > 0:
    avg_ppl_gap = np.mean(ppl_gap)
    final_ppl_gap = ppl_gap[-1]
    ax4.text(0.02, 0.98, f'Avg Gap: {avg_ppl_gap:.2f}\nFinal Gap: {final_ppl_gap:.2f}',
        transform=ax4.transAxes, fontsize=10, verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))

  plt.tight_layout()

  if save_path:
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Detailed plot saved to {save_path}")

  if show:
    plt.show()

  return fig


def print_summary(steps, train_loss, val_loss, train_ppl, val_ppl):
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

  print(f"\nTraining Perplexity:")
  print(f"  Initial: {train_ppl[0]:.2f}")
  print(f"  Final:   {train_ppl[-1]:.2f}")
  print(f"  Best:    {min(train_ppl):.2f}")

  print(f"\nValidation Perplexity:")
  print(f"  Initial: {val_ppl[0]:.2f}")
  print(f"  Final:   {val_ppl[-1]:.2f}")
  print(f"  Best:    {min(val_ppl):.2f} @ step {steps[val_ppl.index(min(val_ppl))]}")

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
  steps, train_loss, val_loss, train_ppl, val_ppl = collect_all_metrics(args.checkpoint_dir)

  if len(steps) == 0:
    print("No metrics found in checkpoints!")
    return

  print(f"Found {len(steps)} evaluation points")

  # Print summary
  print_summary(steps, train_loss, val_loss, train_ppl, val_ppl)

  # Generate plots
  show_plot = not args.no_show

  if args.detailed:
    output_path = args.output if args.output else 'training_detailed.png'
    plot_loss_comparison(steps, train_loss, val_loss, train_ppl, val_ppl,
             save_path=output_path if args.output or args.no_show else None,
             show=show_plot)
  else:
    output_path = args.output if args.output else 'training_curves.png'
    plot_training_curves(steps, train_loss, val_loss, train_ppl, val_ppl,
             save_path=output_path if args.output or args.no_show else None,
             show=show_plot)


if __name__ == "__main__":
  main()
