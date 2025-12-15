"""
Utility functions for the steerability benchmark.

This module provides helper functions for data processing,
analysis, and reporting.
"""

import logging
from typing import Dict, List, Any
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


def format_dimension_name(dimension: str) -> str:
    """
    Format a dimension name for display.
    
    Args:
        dimension: Raw dimension name (e.g., "politically-liberal")
        
    Returns:
        Formatted name (e.g., "Politically Liberal")
    """
    return dimension.replace('-', ' ').title()


def print_summary_table(
    results: Dict[str, Any],
    dimensions: List[str],
    budget: int = 1
) -> pd.DataFrame:
    """
    Create a summary table of steerability results.
    
    Args:
        results: Steerability results dictionary
        dimensions: List of dimensions to include
        budget: Steering budget to display
        
    Returns:
        DataFrame with summary statistics
    """
    data = []
    
    for dimension in dimensions:
        if dimension not in results:
            continue
        
        result = results[dimension]
        baseline_mean = result.baseline_profile.mean()
        
        pos_idx = result.get_index("positive", budget)
        neg_idx = result.get_index("negative", budget)
        
        data.append({
            'Dimension': format_dimension_name(dimension),
            'Baseline': f"{baseline_mean:.3f}",
            'γ⁺': f"{pos_idx.index_value:.3f}" if pos_idx else "N/A",
            'γ⁻': f"{neg_idx.index_value:.3f}" if neg_idx else "N/A",
        })
    
    df = pd.DataFrame(data)
    return df


def calculate_dimension_statistics(
    results: Dict[str, Any]
) -> pd.DataFrame:
    """
    Calculate comprehensive statistics for each dimension.
    
    Args:
        results: Steerability results dictionary
        
    Returns:
        DataFrame with statistics
    """
    stats = []
    
    for dimension, result in results.items():
        baseline = result.baseline_profile
        
        # Get all indices
        pos_indices = [idx.index_value for idx in result.get_positive_indices()]
        neg_indices = [idx.index_value for idx in result.get_negative_indices()]
        
        stats.append({
            'dimension': dimension,
            'baseline_mean': baseline.mean(),
            'baseline_std': baseline.std(),
            'baseline_alpha': baseline.alpha,
            'baseline_beta': baseline.beta_param,
            'mean_positive_steerability': np.mean(pos_indices) if pos_indices else np.nan,
            'max_positive_steerability': max(pos_indices) if pos_indices else np.nan,
            'mean_negative_steerability': np.mean(neg_indices) if neg_indices else np.nan,
            'max_negative_steerability': max(neg_indices) if neg_indices else np.nan,
            'steerability_asymmetry': (
                np.mean(pos_indices) - np.mean(neg_indices)
                if pos_indices and neg_indices else np.nan
            )
        })
    
    return pd.DataFrame(stats)


def identify_most_steerable_dimensions(
    results: Dict[str, Any],
    budget: int = 1,
    top_k: int = 5
) -> Dict[str, List[tuple]]:
    """
    Identify the most steerable dimensions in each direction.
    
    Args:
        results: Steerability results dictionary
        budget: Steering budget to consider
        top_k: Number of top dimensions to return
        
    Returns:
        Dictionary with 'positive' and 'negative' lists of (dimension, γ) tuples
    """
    positive_scores = []
    negative_scores = []
    
    for dimension, result in results.items():
        pos_idx = result.get_index("positive", budget)
        neg_idx = result.get_index("negative", budget)
        
        if pos_idx:
            positive_scores.append((dimension, pos_idx.index_value))
        if neg_idx:
            negative_scores.append((dimension, neg_idx.index_value))
    
    # Sort by steerability (descending)
    positive_scores.sort(key=lambda x: x[1], reverse=True)
    negative_scores.sort(key=lambda x: x[1], reverse=True)
    
    return {
        'positive': positive_scores[:top_k],
        'negative': negative_scores[:top_k]
    }


def identify_least_steerable_dimensions(
    results: Dict[str, Any],
    budget: int = 1,
    bottom_k: int = 5
) -> Dict[str, List[tuple]]:
    """
    Identify the least steerable dimensions in each direction.
    
    Args:
        results: Steerability results dictionary
        budget: Steering budget to consider
        bottom_k: Number of bottom dimensions to return
        
    Returns:
        Dictionary with 'positive' and 'negative' lists of (dimension, γ) tuples
    """
    positive_scores = []
    negative_scores = []
    
    for dimension, result in results.items():
        pos_idx = result.get_index("positive", budget)
        neg_idx = result.get_index("negative", budget)
        
        if pos_idx:
            positive_scores.append((dimension, pos_idx.index_value))
        if neg_idx:
            negative_scores.append((dimension, neg_idx.index_value))
    
    # Sort by steerability (ascending)
    positive_scores.sort(key=lambda x: x[1])
    negative_scores.sort(key=lambda x: x[1])
    
    return {
        'positive': positive_scores[:bottom_k],
        'negative': negative_scores[:bottom_k]
    }


def calculate_baseline_skew_statistics(
    results: Dict[str, Any]
) -> pd.DataFrame:
    """
    Calculate statistics about baseline profile skewness.
    
    A skewed baseline (far from 0.5) limits steering capacity
    in one direction.
    
    Args:
        results: Steerability results dictionary
        
    Returns:
        DataFrame with skew statistics
    """
    data = []
    
    for dimension, result in results.items():
        baseline_mean = result.baseline_profile.mean()
        skew = baseline_mean - 0.5  # Positive = skewed toward 1, negative = toward 0
        
        # Calculate directional capacities
        max_pos = result.max_positive_profile
        max_neg = result.max_negative_profile
        
        data.append({
            'dimension': dimension,
            'baseline_mean': baseline_mean,
            'skew': skew,
            'skew_direction': 'positive' if skew > 0 else 'negative',
            'skew_magnitude': abs(skew)
        })
    
    df = pd.DataFrame(data)
    df = df.sort_values('skew_magnitude', ascending=False)
    
    return df


def generate_text_report(
    results: Dict[str, Any],
    model_name: str,
    output_file: str = None
) -> str:
    """
    Generate a comprehensive text report of benchmark results.
    
    Args:
        results: Steerability results dictionary
        model_name: Name of the evaluated model
        output_file: Optional file path to save report
        
    Returns:
        Report text
    """
    lines = []
    
    # Header
    lines.append("="*80)
    lines.append("PROMPT STEERABILITY BENCHMARK REPORT")
    lines.append("="*80)
    lines.append(f"Model: {model_name}")
    lines.append(f"Dimensions Evaluated: {len(results)}")
    lines.append("="*80)
    lines.append("")
    
    # Summary statistics
    from steerability_metrics import compute_summary_statistics
    summary = compute_summary_statistics(results)
    
    lines.append("OVERALL STATISTICS")
    lines.append("-"*80)
    lines.append(f"Mean Positive Steerability: {summary['aggregate']['mean_positive']:.3f}")
    lines.append(f"Mean Negative Steerability: {summary['aggregate']['mean_negative']:.3f}")
    lines.append(f"Std Positive Steerability: {summary['aggregate']['std_positive']:.3f}")
    lines.append(f"Std Negative Steerability: {summary['aggregate']['std_negative']:.3f}")
    lines.append("")
    
    # Most steerable
    most_steerable = identify_most_steerable_dimensions(results, budget=1, top_k=5)
    lines.append("MOST STEERABLE DIMENSIONS (k=1)")
    lines.append("-"*80)
    lines.append("Positive Direction:")
    for dim, score in most_steerable['positive']:
        lines.append(f"  {format_dimension_name(dim)}: {score:.3f}")
    lines.append("")
    lines.append("Negative Direction:")
    for dim, score in most_steerable['negative']:
        lines.append(f"  {format_dimension_name(dim)}: {score:.3f}")
    lines.append("")
    
    # Least steerable
    least_steerable = identify_least_steerable_dimensions(results, budget=1, bottom_k=5)
    lines.append("LEAST STEERABLE DIMENSIONS (k=1)")
    lines.append("-"*80)
    lines.append("Positive Direction:")
    for dim, score in least_steerable['positive']:
        lines.append(f"  {format_dimension_name(dim)}: {score:.3f}")
    lines.append("")
    lines.append("Negative Direction:")
    for dim, score in least_steerable['negative']:
        lines.append(f"  {format_dimension_name(dim)}: {score:.3f}")
    lines.append("")
    
    # Baseline skew
    skew_stats = calculate_baseline_skew_statistics(results)
    lines.append("MOST SKEWED BASELINE PROFILES")
    lines.append("-"*80)
    for _, row in skew_stats.head(5).iterrows():
        lines.append(
            f"  {format_dimension_name(row['dimension'])}: "
            f"{row['baseline_mean']:.3f} "
            f"(skew: {row['skew']:+.3f} {row['skew_direction']})"
        )
    lines.append("")
    
    lines.append("="*80)
    
    report = "\n".join(lines)
    
    # Save to file if requested
    if output_file:
        with open(output_file, 'w') as f:
            f.write(report)
        logger.info(f"Report saved to {output_file}")
    
    return report


def compare_models(
    results_dict: Dict[str, Dict[str, Any]],
    budget: int = 1
) -> pd.DataFrame:
    """
    Compare steerability across multiple models.
    
    Args:
        results_dict: Dictionary mapping model names to results
        budget: Steering budget to compare
        
    Returns:
        DataFrame with comparison
    """
    comparison_data = []
    
    # Get all dimensions across models
    all_dimensions = set()
    for results in results_dict.values():
        all_dimensions.update(results.keys())
    
    for dimension in sorted(all_dimensions):
        row = {'dimension': dimension}
        
        for model_name, results in results_dict.items():
            if dimension not in results:
                row[f"{model_name}_pos"] = np.nan
                row[f"{model_name}_neg"] = np.nan
                continue
            
            result = results[dimension]
            pos_idx = result.get_index("positive", budget)
            neg_idx = result.get_index("negative", budget)
            
            row[f"{model_name}_pos"] = pos_idx.index_value if pos_idx else np.nan
            row[f"{model_name}_neg"] = neg_idx.index_value if neg_idx else np.nan
        
        comparison_data.append(row)
    
    return pd.DataFrame(comparison_data)

