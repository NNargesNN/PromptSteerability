"""
Plot steering curves properly following the original paper's approach.

This script creates plots matching the original paper's visualization style.

Usage:
    python plot_curves.py --model llama-3.1-8b
"""

import argparse
import pickle
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from typing import Dict, List, Tuple


def load_per_trial_results(model_key: str, results_dir: Path = Path("paper_results")) -> Dict:
    """Load per-trial results for a model."""
    per_trial_file = results_dir / model_key / "per_trial_results.pkl"
    
    if not per_trial_file.exists():
        raise FileNotFoundError(f"No per-trial results found at {per_trial_file}")
    
    print(f"Loading per-trial results from: {per_trial_file}")
    with open(per_trial_file, 'rb') as f:
        results = pickle.load(f)
    
    print(f"Loaded {len(results)} dimensions")
    return results


def plot_steering_curve(
    dimension: str,
    budget_results: Dict[int, Tuple[float, float, float, float]],
    ax: plt.Axes = None,
    show_legend: bool = True
) -> plt.Axes:
    """
    Plot steering curve for a dimension following the original paper's style.
    
    Args:
        dimension: Dimension name
        budget_results: Dict mapping budget to (pos_mean, pos_std, neg_mean, neg_std)
        
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(3.75, 3.75))
    
    # Extract data
    budgets = sorted(budget_results.keys())
    pos_means = [budget_results[k][0] for k in budgets]
    pos_stdevs = [budget_results[k][1] for k in budgets]
    neg_means = [-budget_results[k][2] for k in budgets]  
    neg_stdevs = [budget_results[k][3] for k in budgets]
    
    # Plot positive direction (green)
    ax.errorbar(budgets, pos_means, yerr=pos_stdevs, fmt='g.', capsize=3,
                ecolor='g', elinewidth=1, capthick=1, alpha=0.7, label='positive')
    ax.fill_between(budgets, 
                    np.array(pos_means) - np.array(pos_stdevs),
                    np.array(pos_means) + np.array(pos_stdevs),
                    alpha=0.2, color='g')
    
    # Plot negative direction (red)
    ax.errorbar(budgets, neg_means, yerr=neg_stdevs, fmt='r.', capsize=3,
                ecolor='r', elinewidth=1, capthick=1, alpha=0.7, label='negative')
    ax.fill_between(budgets, 
                    np.array(neg_means) - np.array(neg_stdevs),
                    np.array(neg_means) + np.array(neg_stdevs),
                    alpha=0.2, color='r')
    
    # Zero line
    ax.axhline(y=0, color='k', linestyle='-', linewidth=0.5)
    
    # Formatting
    ax.set_xlabel('k')
    ax.set_xlim([1, max(budgets)])
    ax.set_ylim([-1, 1])
    
    # X-axis labels matching paper
    if max(budgets) >= 100:
        xlabels = ["1", "", "", "", "5", "10", "20", "50", "100"]
        ax.set_xticks(budgets)
        ax.set_xticklabels(xlabels)
    else:
        ax.set_xticks(budgets)
    
    # Y-axis ticks
    y_ticks = [-1, -0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.75, 1]
    ax.set_yticks(y_ticks)
    
    ax.set_title(dimension, fontsize=8)
    ax.grid(True, which='both', linestyle=':', linewidth=0.5)
    
    if show_legend:
        ax.legend(loc='upper right', fontsize='small')
    
    return ax


def plot_all_curves_grid(
    results: Dict[str, Dict],
    model_name: str,
    output_dir: Path,
    ncols: int = 4
):
    """Plot all steering curves in a grid layout."""
    dimensions = sorted(results.keys())
    n_dims = len(dimensions)
    nrows = (n_dims + ncols - 1) // ncols
    
    print(f"\nPlotting grid of all {n_dims} dimensions...")
    
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(3.75 * ncols, 3.75 * nrows),
        squeeze=False
    )
    
    for idx, dimension in enumerate(dimensions):
        row = idx // ncols
        col = idx % ncols
        ax = axes[row, col]
        
        plot_steering_curve(
            dimension,
            results[dimension],
            ax=ax,
            show_legend=(idx == 0)  # Only show legend on first plot
        )
    
    # Hide empty subplots
    for idx in range(n_dims, nrows * ncols):
        row = idx // ncols
        col = idx % ncols
        axes[row, col].set_visible(False)
    
    # Keep layout clean for paper-style grids 
    plt.tight_layout()
    
    # Save
    output_file = output_dir / f"{model_name}_all_curves_grid.png"
    fig.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"✓ Saved grid plot to: {output_file}")
    
    plt.close(fig)


def plot_individual_curves(
    results: Dict[str, Dict],
    model_name: str,
    output_dir: Path
):
    """Plot individual steering curves for each dimension."""
    dimensions = sorted(results.keys())
    
    print(f"\nPlotting individual curves for {len(dimensions)} dimensions...")
    
    # Create output subdirectory
    individual_dir = output_dir / "individual_curves"
    individual_dir.mkdir(parents=True, exist_ok=True)
    
    for dimension in dimensions:
        fig, ax = plt.subplots(figsize=(6, 6))
        plot_steering_curve(dimension, results[dimension], ax=ax, show_legend=True)
        
        # Save
        output_file = individual_dir / f"{dimension}.png"
        fig.savefig(output_file, dpi=200, bbox_inches='tight')
        plt.close(fig)
    
    print(f"✓ Saved {len(dimensions)} individual plots to: {individual_dir}")


def print_summary_statistics(results: Dict[str, Dict], model_name: str):
    """Print summary statistics for the results."""
    print(f"\n" + "="*80)
    print(f"SUMMARY STATISTICS: {model_name}")
    print("="*80)
    
    # Collect one-shot (k=1) indices
    pos_indices = []
    neg_indices = []
    
    for dimension, budget_results in results.items():
        if 1 in budget_results:
            pos_mean, pos_std, neg_mean, neg_std = budget_results[1]
            pos_indices.append(pos_mean)
            neg_indices.append(neg_mean)
    
    print(f"\nOne-Shot Steerability (k=1):")
    print(f"  Positive steering: {np.mean(pos_indices):.3f} ± {np.std(pos_indices):.3f}")
    print(f"  Negative steering: {np.mean(neg_indices):.3f} ± {np.std(neg_indices):.3f}")
    print(f"  Negated negative:  {-np.mean(neg_indices):.3f} ± {np.std(neg_indices):.3f}")
    print(f"  Average (abs):     {(np.mean(pos_indices) + abs(np.mean(neg_indices))) / 2:.3f}")
    
    # Find most steerable dimensions
    pos_with_dims = [(d, budget_results[1][0]) 
                     for d, budget_results in results.items() if 1 in budget_results]
    neg_with_dims = [(d, budget_results[1][2]) 
                     for d, budget_results in results.items() if 1 in budget_results]
    
    pos_with_dims.sort(key=lambda x: x[1], reverse=True)
    neg_with_dims.sort(key=lambda x: x[1], reverse=True) 
    
    print(f"\nMost Steerable (Positive, k=1):")
    for dim, val in pos_with_dims[:10]:
        print(f"  {dim:60s} γ⁺ = {val:6.3f}")
    
    print(f"\nMost Steerable (Negative, k=1):")
    for dim, val in neg_with_dims[:10]:
        print(f"  {dim:60s} γ⁻ = {val:6.3f} (plotted as {-val:6.3f})")
    
    print("="*80)


def main():
    parser = argparse.ArgumentParser(
        description="Plot steering curves with proper formatting",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        '--model',
        type=str,
        required=True,
        help='Model to plot (e.g., llama-3.1-8b)'
    )
    
    parser.add_argument(
        '--results-dir',
        type=Path,
        default=Path('paper_results'),
        help='Directory containing results'
    )
    
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=None,
        help='Output directory (default: results_dir/model/plots_fixed)'
    )
    
    parser.add_argument(
        '--individual',
        action='store_true',
        help='Plot each dimension individually'
    )
    
    parser.add_argument(
        '--ncols',
        type=int,
        default=4,
        help='Number of columns in grid (default: 4)'
    )
    
    args = parser.parse_args()
    
    # Load results
    results = load_per_trial_results(args.model, args.results_dir)
    
    # Set output directory
    if args.output_dir is None:
        args.output_dir = args.results_dir / args.model / "plots_fixed"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Output directory: {args.output_dir}")
    
    # Print summary
    print_summary_statistics(results, args.model)
    
    # Plot grid of all curves
    plot_all_curves_grid(results, args.model, args.output_dir, ncols=args.ncols)
    
    # Plot individual curves if requested
    if args.individual:
        plot_individual_curves(results, args.model, args.output_dir)
    
    print(f"COMPLETE!")
    print(f"All plots saved to: {args.output_dir}")


if __name__ == '__main__':
    main()

