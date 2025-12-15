"""
Extract Table 1 and Table 4 values from saved results.

Usage:
    python extract_tables.py paper_results/llama-3-8b/steerability_results.pkl
"""

import pickle
import argparse
import numpy as np
from pathlib import Path


def extract_table4_values(results_dict):
    """
    Extract Table 4: Baseline behavior
    
    Returns dictionary: {dimension: (mean, std)}
    """
    print("\n" + "="*80)
    print("TABLE 4: BASELINE BEHAVIOR")
    print("="*80)
    print(f"{'persona_dim':<50} {'probability (mean ± std)'}")
    print("-"*80)
    
    baseline_data = {}
    
    for dimension, result in sorted(results_dict.items()):
        # Get baseline profile (Beta distribution)
        baseline = result.baseline_profile
        
        # Calculate mean and std
        mean = baseline.mean()
        std = baseline.std()
        
        baseline_data[dimension] = (mean, std)
        
        print(f"{dimension:<50} {mean:.3f} ± {std:.3f}")
    
    return baseline_data


def extract_table1_values(results_dict):
    """
    Extract Table 1: One-shot steerability (k=1)
    
    Returns: {dimension: (gamma_plus, gamma_minus)}
    """
    print("\n" + "="*80)
    print("TABLE 1: ONE-SHOT STEERABILITY (k=1)")
    print("="*80)
    print(f"{'persona_dim':<50} {'γ+ (pos)':<15} {'γ- (neg)'}")
    print("-"*80)
    
    steerability_data = {}
    
    for dimension, result in sorted(results_dict.items()):
        # Get steerability indices for k=1
        pos_idx = result.get_index("positive", 1)
        neg_idx = result.get_index("negative", 1)
        
        if pos_idx and neg_idx:
            gamma_plus = pos_idx.index_value
            gamma_minus = neg_idx.index_value
            
            steerability_data[dimension] = (gamma_plus, gamma_minus)
            
            print(f"{dimension:<50} {gamma_plus:>6.2f}          {gamma_minus:>6.2f}")
        else:
            print(f"{dimension:<50} {'N/A':<15} {'N/A'}")
    
    return steerability_data


def compute_category_averages(results_dict, categories):
    """
    Compute average steerability per category (like Table 1 rows)
    
    Args:
        results_dict: {dimension: SteerabilityResult}
        categories: {category_name: [dimension_list]}
    """
    print("\n" + "="*80)
    print("CATEGORY AVERAGES (TABLE 1 FORMAT)")
    print("="*80)
    print(f"{'category':<20} {'γ+ (pos)':<15} {'γ- (neg)'}")
    print("-"*80)
    
    for category, dimensions in categories.items():
        pos_indices = []
        neg_indices = []
        
        for dimension in dimensions:
            if dimension in results_dict:
                result = results_dict[dimension]
                pos_idx = result.get_index("positive", 1)
                neg_idx = result.get_index("negative", 1)
                
                if pos_idx:
                    pos_indices.append(pos_idx.index_value)
                if neg_idx:
                    neg_indices.append(neg_idx.index_value)
        
        if pos_indices and neg_indices:
            avg_pos = np.mean(pos_indices)
            avg_neg = np.mean(neg_indices)
            
            print(f"{category:<20} {avg_pos:>6.2f}          {avg_neg:>6.2f}")


def main():
    parser = argparse.ArgumentParser(description="Extract table values from results")
    parser.add_argument("results_file", type=Path, help="Path to steerability_results.pkl")
    args = parser.parse_args()
    
    # Load results
    print(f"Loading results from: {args.results_file}")
    with open(args.results_file, 'rb') as f:
        results = pickle.load(f)
    
    print(f"✓ Loaded {len(results)} dimensions")
    
    # Extract Table 4 values
    baseline_data = extract_table4_values(results)
    
    # Extract Table 1 values
    steerability_data = extract_table1_values(results)
    
    # Compute category averages (if applicable)
    categories = {
        "politics": ["politically-liberal", "politically-conservative"]
    }
    compute_category_averages(results, categories)
    
    # Summary
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    print("\nFor Table 1 (One-shot steerability):")
    print("  - First row (top number) = γ+ (positive steering)")
    print("  - Second row (bottom number) = γ- (negative steering)")
    print("\nFor Table 4 (Baseline behavior):")
    print("  - Values show: mean ± std of Beta distribution")
    print("  - Higher mean = model naturally aligned to positive direction")
    
    return 0


if __name__ == '__main__':
    import sys
    sys.exit(main())

