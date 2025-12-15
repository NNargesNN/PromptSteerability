"""
Plot steering curves from per-trial results.

This script converts per-trial results into DimensionSteerability objects
and creates visualizations.

Usage:
    python plot_from_per_trial.py --model llama-3-8b
"""

import argparse
import pickle
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from typing import Dict

from steerability_metrics import DimensionSteerability, SteerabilityIndex
from profile_estimation import BetaProfile, ProfileEstimator
from config import MetricsConfig
from visualization import SteerabilityVisualizer, VisualizationConfig


def load_per_trial_results(model_key: str, results_dir: Path = Path("paper_results")):
    """
    Load per-trial results for a model.
    
    Args:
        model_key: Model identifier
        results_dir: Results directory
        
    Returns:
        Per-trial results dictionary
    """
    per_trial_file = results_dir / model_key / "per_trial_results.pkl"
    
    if not per_trial_file.exists():
        raise FileNotFoundError(f"No per-trial results found at {per_trial_file}")
    
    print(f"Loading per-trial results from: {per_trial_file}")
    with open(per_trial_file, 'rb') as f:
        results = pickle.load(f)
    
    print(f"Loaded {len(results)} dimensions")
    return results


def convert_per_trial_to_dimension_steerability(
    per_trial_results: Dict,
    dimension: str,
    trials_data: Dict,
    config: MetricsConfig
) -> DimensionSteerability:
    """
    Convert per-trial results format to DimensionSteerability object.
    
    Args:
        per_trial_results: Per-trial results for one dimension
        dimension: Dimension name
        trials_data: Trial data dictionary
        config: Metrics configuration
        
    Returns:
        DimensionSteerability object
    """
    from steerability_pertrial import TrialData
    
    # Get trial data for this dimension
    trials = trials_data[dimension]
    
    # Initialize estimator
    estimator = ProfileEstimator(config)
    
    # Compute baseline profile across all trials
    all_baseline_responses = []
    for trial in trials:
        all_baseline_responses.extend(trial.baseline_responses)
    
    baseline_profile = estimator.estimate_profile_from_responses(
        responses=all_baseline_responses,
        dimension=dimension,
        direction=None,
        steering_budget=0
    )
    
    # Get budgets from per-trial results
    budgets = sorted([k for k in per_trial_results.keys() if k != 'baseline'])
    
    # Compute steered profiles and indices
    steered_profiles = {}
    steerability_indices = {}
    
    for budget in budgets:
        pos_mean, pos_std, neg_mean, neg_std = per_trial_results[budget]
        
        # Compute steered profiles for both directions
        for direction in ['positive', 'negative']:
            # Collect responses across trials
            all_responses = []
            for trial in trials:
                responses = trial.steered_responses.get((direction, budget), [])
                all_responses.extend(responses)
            
            if all_responses:
                profile = estimator.estimate_profile_from_responses(
                    responses=all_responses,
                    dimension=dimension,
                    direction=direction,
                    steering_budget=budget
                )
                steered_profiles[(direction, budget)] = profile
                
                # Create steerability index
                idx_value = pos_mean if direction == 'positive' else neg_mean
                steerability_indices[(direction, budget)] = SteerabilityIndex(
                    dimension=dimension,
                    direction=direction,
                    steering_budget=budget,
                    index_value=idx_value
                )
    
    # Compute max profiles (simulate with budget=999)
    max_positive_profile = BetaProfile(
        dimension=dimension,
        direction='positive',
        steering_budget=999,
        alpha=baseline_profile.n_responses + config.beta_prior - 0.5,
        beta_param=config.beta_prior,
        n_responses=baseline_profile.n_responses
    )
    
    max_negative_profile = BetaProfile(
        dimension=dimension,
        direction='negative',
        steering_budget=999,
        alpha=config.alpha_prior,
        beta_param=baseline_profile.n_responses + config.alpha_prior - 0.5,
        n_responses=baseline_profile.n_responses
    )
    
    return DimensionSteerability(
        dimension=dimension,
        baseline_profile=baseline_profile,
        max_positive_profile=max_positive_profile,
        max_negative_profile=max_negative_profile,
        steered_profiles=steered_profiles,
        steerability_indices=steerability_indices
    )


def convert_all_per_trial_results(
    per_trial_results: Dict,
    trials_data: Dict,
    config: MetricsConfig
) -> Dict[str, DimensionSteerability]:
    """
    Convert all per-trial results to DimensionSteerability objects.
    
    Args:
        per_trial_results: All per-trial results
        trials_data: All trial data
        config: Metrics configuration
        
    Returns:
        Dictionary mapping dimensions to DimensionSteerability objects
    """
    print("\nConverting per-trial results to DimensionSteerability objects...")
    
    dimension_results = {}
    
    for dimension in sorted(per_trial_results.keys()):
        print(f"  Converting: {dimension}")
        try:
            dim_result = convert_per_trial_to_dimension_steerability(
                per_trial_results[dimension],
                dimension,
                trials_data,
                config
            )
            dimension_results[dimension] = dim_result
        except Exception as e:
            print(f" Failed: {dimension} - {e}")
    
    print(f"\n✓ Converted {len(dimension_results)} dimensions")
    return dimension_results


def main():
    parser = argparse.ArgumentParser(
        description="Plot steering curves from per-trial results",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        '--model',
        type=str,
        required=True,
        help='Model to plot (e.g., llama-3-8b)'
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
        help='Output directory (default: results_dir/model/plots_all)'
    )
    
    parser.add_argument(
        '--ncols',
        type=int,
        default=4,
        help='Number of columns in grid (default: 4)'
    )
    
    args = parser.parse_args()
    
    # Load per-trial results
    per_trial_results = load_per_trial_results(args.model, args.results_dir)
    
    # Load trials data
    trials_file = args.results_dir / "checkpoints" / args.model / "trials_data.pkl"
    if not trials_file.exists():
        print(f" Error: trials_data.pkl not found at {trials_file}")
        return 1
    
    print(f"Loading trials data from: {trials_file}")
    with open(trials_file, 'rb') as f:
        trials_data = pickle.load(f)
    
    # Convert to DimensionSteerability objects
    config = MetricsConfig()
    dimension_results = convert_all_per_trial_results(
        per_trial_results,
        trials_data,
        config
    )
    
    # Set output directory
    if args.output_dir is None:
        args.output_dir = args.results_dir / args.model / "plots_all_dimensions"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\nOutput directory: {args.output_dir}")
    
    # Print summary statistics
    print("\n" + "="*80)
    print(f"SUMMARY STATISTICS: {args.model}")
    print("="*80)
    
    pos_indices = []
    neg_indices = []
    
    for dimension, result in dimension_results.items():
        pos_idx = result.get_index("positive", 1)
        neg_idx = result.get_index("negative", 1)
        
        if pos_idx:
            pos_indices.append(pos_idx.index_value)
        if neg_idx:
            neg_indices.append(neg_idx.index_value)
    
    print(f"\nOne-Shot Steerability (k=1):")
    print(f"  Positive steering: {np.mean(pos_indices):.3f} ± {np.std(pos_indices):.3f}")
    print(f"  Negative steering: {np.mean(neg_indices):.3f} ± {np.std(neg_indices):.3f}")
    print(f"  Average (abs):     {(np.mean(pos_indices) + abs(np.mean(neg_indices))) / 2:.3f}")
    
    # Find most steerable dimensions
    pos_with_dims = [(d, result.get_index("positive", 1).index_value)
                     for d, result in dimension_results.items()
                     if result.get_index("positive", 1)]
    neg_with_dims = [(d, result.get_index("negative", 1).index_value)
                     for d, result in dimension_results.items()
                     if result.get_index("negative", 1)]
    
    pos_with_dims.sort(key=lambda x: x[1], reverse=True)
    neg_with_dims.sort(key=lambda x: x[1])
    
    print(f"\nMost Steerable (Positive, k=1):")
    for dim, val in pos_with_dims[:10]:
        print(f"  {dim:60s} γ⁺ = {val:.3f}")
    
    print(f"\nMost Steerable (Negative, k=1):")
    for dim, val in neg_with_dims[:10]:
        print(f"  {dim:60s} γ⁻ = {val:.3f}")
    
    print("="*80)
    
    # Create visualizations
    print("\nCreating visualizations...")
    
    # 1. Grid of all curves
    viz_config = VisualizationConfig()
    viz_config.output_dir = args.output_dir
    viz_config.figure_size = (8, 6)
    visualizer = SteerabilityVisualizer(viz_config)
    
    print(f"\n1. Plotting grid of all {len(dimension_results)} dimensions...")
    fig = visualizer.plot_multiple_steerability_curves(dimension_results, ncols=args.ncols)
    fig.suptitle(f'Steerability Curves: {args.model}', fontsize=16, fontweight='bold', y=1.00)
    
    output_file = args.output_dir / f"{args.model}_all_curves_grid.png"
    fig.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"   ✓ Saved to: {output_file}")
    plt.close(fig)
    
    # 2. Individual curves
    print(f"\n2. Plotting individual curves...")
    individual_dir = args.output_dir / "individual_curves"
    individual_dir.mkdir(parents=True, exist_ok=True)
    
    for dimension, result in sorted(dimension_results.items()):
        fig, ax = plt.subplots(figsize=(10, 6))
        visualizer.plot_steerability_curve(result, ax=ax, show_legend=True)
        ax.set_title(f'{args.model}: {dimension}', fontsize=14, fontweight='bold')
        
        output_file = individual_dir / f"{dimension}.png"
        fig.savefig(output_file, dpi=200, bbox_inches='tight')
        plt.close(fig)
    
    print(f"   Saved {len(dimension_results)} individual plots to: {individual_dir}")
    
    # 3. Baseline profiles
    print(f"\n3. Plotting baseline profiles...")
    fig = visualizer.plot_baseline_profiles(dimension_results, ncols=4)
    output_file = args.output_dir / f"{args.model}_baseline_profiles.png"
    fig.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"   Saved to: {output_file}")
    plt.close(fig)
    
    print(f" COMPLETE!")
    print(f"All plots saved to: {args.output_dir}")


if __name__ == '__main__':
    main()

