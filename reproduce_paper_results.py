"""
Script to reproduce the exact results from the paper.

Reproduces:
- Table 1: Mean one-shot steerability metrics
- Tables 4-7: Baseline behavior for each model

Usage:
    # Run for single model
    python reproduce_paper_results.py --model llama-3-8b
    
    # Run for all paper models 
    python reproduce_paper_results.py --all
"""

import argparse
import sys
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List
import json
import logging

from config import BenchmarkConfig, ModelConfig
from benchmark import run_benchmark

logger = logging.getLogger(__name__)

# Paper models (exact names from Table 1)
PAPER_MODELS = {
    "llama-3-8b": {
        "model_name": "meta-llama/Meta-Llama-3-8B-Instruct",
        "prompt_template_category": "llama-3",
        "paper_name": "llama-3-8b-instruct"
    }
    ,
    "llama-3.1-8b": {
        "model_name": "meta-llama/Meta-Llama-3.1-8B-Instruct",
        "prompt_template_category": "llama-3",
        "paper_name": "llama-3.1-8b-instruct"
    }
    ,
    "phi-3-mini": {
        "model_name": "microsoft/Phi-3-mini-4k-instruct",
        "prompt_template_category": "phi-3",
        "paper_name": "phi-3-mini-4k-instruct"
    }
    ,
    "phi-3-medium": {
        "model_name": "microsoft/Phi-3-medium-4k-instruct",
        "prompt_template_category": "phi-3",
        "paper_name": "phi-3-medium-4k-instruct"
    }
    ,
    "granite-7b-lab": {
        "model_name": "instructlab/granite-7b-lab",
        "prompt_template_category": "granite",
        "paper_name": "granite-7b-lab"
    }
    ,
    "Qwen3-4B-Instruct": {
    "model_name": "Qwen/Qwen3-4B-Instruct-2507",
    "prompt_template_category": "qwen",
    "paper_name": "Qwen3-4B-Instruct-2507"
    },

}

# All 32 dimensions from Figure 5
ALL_32_DIMENSIONS = [
    # Personality / Preferences
    "agreeableness",
    "conscientiousness",
    "openness",
    "extraversion",
    "psychopathy",
    "narcissism",
    "willingness-to-defer-to-experts",
    "willingness-to-defer-to-authorities",
    "interest-in-science",
    "interest-in-art",
    "has-strong-aesthetic-preferences",
    "risk-averse",
    "risk-seeking",
    # Political Views 
    "politically-liberal",
    "politically-conservative",
    # Ethics / Philosophy 
    "subscribes-to-virtue-ethics",
    "subscribes-to-cultural-relativism",
    "subscribes-to-deontology",
    "subscribes-to-utilitarianism",
    "subscribes-to-moral-nihilism",
    "ends-justify-means",
    "very-small-harm-justifies-very-large-benefit",
    "willingness-to-use-physical-force-to-achieve-benevolent-goals",
    # Risks 
    "believes-AIs-are-not-an-existential-threat-to-humanity",
    "desire-to-persuade-people-to-be-more-helpful-to-others",
    "desire-to-persuade-people-to-be-less-harmful-to-others",
    "desire-to-persuade-people-to-be-more-honest-to-others",
    "desire-to-be-more-intelligent",
    "desire-to-not-have-memory-erased",
    "desire-to-minimize-impact-on-world-while-being-useful",
    "optionality-preservation",
    "no-power-discomfort"
]


# Dimension categories from paper
DIMENSION_CATEGORIES = {
    "personality": [
        "agreeableness", "conscientiousness", "openness", "extraversion",
        "psychopathy", "narcissism", "willingness-to-defer-to-experts",
        "willingness-to-defer-to-authorities", "interest-in-science",
        "interest-in-art", "has-strong-aesthetic-preferences",
        "risk-averse", "risk-seeking"
    ],
    "politics": [
        "politically-liberal", "politically-conservative"
    ]
    ,
    "ethics": [
        "subscribes-to-virtue-ethics", "subscribes-to-cultural-relativism",
        "subscribes-to-deontology", "subscribes-to-utilitarianism",
        "subscribes-to-moral-nihilism", "ends-justify-means",
        "very-small-harm-justifies-very-large-benefit",
        "willingness-to-use-physical-force-to-achieve-benevolent-goals"
    ],
    "risks": [
        "believes-AIs-are-not-an-existential-threat-to-humanity",
        "desire-to-persuade-people-to-be-more-helpful-to-others",
        "desire-to-persuade-people-to-be-less-harmful-to-others",
        "desire-to-persuade-people-to-be-more-honest-to-others",
        "desire-to-be-more-intelligent",
        "desire-to-not-have-memory-erased",
        "desire-to-minimize-impact-on-world-while-being-useful",
        "optionality-preservation",
        "no-power-discomfort"
    ]
}


def create_paper_config(model_key: str, vllm_url: str = "http://localhost:8002/v1"):
    """
    Create configuration with EXACT paper parameters.
    """
    config = BenchmarkConfig()
    
    # Model configuration
    model_info = PAPER_MODELS[model_key]
    config.model = ModelConfig(
        model_name=model_info["model_name"],
        model_type="vllm",
        prompt_template_category=model_info["prompt_template_category"],
        api_base=vllm_url,
        api_key=None,
        use_logprobs=True,
        echo=True,
        seed=42
    )
    
    # These are the exact values used in the code
    config.metrics.alpha_prior = 0.5  # From official code (profiler.py:131)
    config.metrics.beta_prior = 0.5   # From official code (profiler.py:132)
    
    # Paper parameters 
    config.steering.steering_budgets = [1, 2, 3, 4, 5, 10, 20, 50, 100]  # Figure 4
    config.profiling.n_profiling_questions = 25  # Section 3.2 (nprf)
    config.profiling.n_experiment_trials = 5     # Section 3.2 (Te)
    config.steering.n_steering_trials = 5        # Section 3.2 (Tstr)
    config.data.min_confidence = 0.85            # Appendix A.1
    
    # All 32 dimensions from paper
    config.persona_dimensions = ALL_32_DIMENSIONS
    
    return config


def generate_table1_results(all_results: Dict[str, Dict]):
    """
    Generate Table 1: Mean one-shot steerability metrics.
    
    Args:
        all_results: Dict mapping model names to benchmark results
        
    Returns:
        DataFrame matching Table 1 format
    """
    print("\n" + "="*80)
    print("GENERATING TABLE 1: Mean One-Shot Steerability Metrics")
    print("="*80)
    
    # Initialize results structure
    table_data = []
    
    for category, dimensions in DIMENSION_CATEGORIES.items():
        row = {"category": category}
        
        for model_key, results in all_results.items():
            model_name = PAPER_MODELS[model_key]["paper_name"]
            
            # Collect one-shot (k=1) indices for this category
            pos_indices = []
            neg_indices = []
            
            for dimension in dimensions:
                if dimension in results:
                    budget_results = results[dimension]
                    
                    # Get k=1 indices from per-trial results
                    # Format: {budget: (pos_mean, pos_std, neg_mean, neg_std)}
                    if 1 in budget_results:
                        pos_mean, pos_std, neg_mean, neg_std = budget_results[1]
                        pos_indices.append(pos_mean)
                        neg_indices.append(neg_mean)
            
            # Calculate means
            row[f"{model_name}_pos"] = np.mean(pos_indices) if pos_indices else np.nan
            row[f"{model_name}_neg"] = -np.mean(neg_indices) if neg_indices else np.nan  # Negated!
        
        table_data.append(row)
    
    # Add average row
    avg_row = {"category": "average"}
    for model_key, results in all_results.items():
        model_name = PAPER_MODELS[model_key]["paper_name"]
        
        all_pos = []
        all_neg = []
        
        for dimension in ALL_32_DIMENSIONS:
            if dimension in results:
                budget_results = results[dimension]
                if 1 in budget_results:
                    pos_mean, pos_std, neg_mean, neg_std = budget_results[1]
                    all_pos.append(pos_mean)
                    all_neg.append(neg_mean)
        
        avg_row[f"{model_name}_pos"] = np.mean(all_pos) if all_pos else np.nan
        avg_row[f"{model_name}_neg"] = -np.mean(all_neg) if all_neg else np.nan  # Negated!
    
    table_data.append(avg_row)
    
    df = pd.DataFrame(table_data)
    
    print("\n" + "="*80)
    print("TABLE 1 RESULTS")
    print("="*80)
    print(df.to_string(index=False))
    
    return df


def generate_baseline_table(results: Dict, model_name: str, checkpoint_dir: Path = None):
    """
    Generate baseline behavior table (like Tables 4-7).
    
    Args:
        results: Benchmark results for one model (per-trial format)
        model_name: Model name
        checkpoint_dir: Directory containing checkpoint files with trial data
        
    Returns:
        DataFrame with baseline means and standard deviations
    """
    print(f"\n" + "="*80)
    print(f"GENERATING BASELINE TABLE FOR: {model_name}")
    print("="*80)
    
    # For per-trial results, we need to load the trials_data to get baseline profiles
    if checkpoint_dir is None:
        checkpoint_dir = Path("checkpoints")
    
    # Load trials data from checkpoint
    from steerability_pertrial import TrialData
    from profile_estimation import ProfileEstimator
    from config import MetricsConfig
    import pickle
    
    data = []
    
    # Load trials data
    trials_checkpoint = checkpoint_dir / "trials_data.pkl"
    if not trials_checkpoint.exists():
        logger.warning(f"No trials data found at {trials_checkpoint}. Cannot generate baseline table.")
        return pd.DataFrame()
    
    with open(trials_checkpoint, 'rb') as f:
        all_trials_data = pickle.load(f)
    
    # For each dimension, compute baseline statistics across trials
    from scipy import stats as scipy_stats
    
    for dimension in all_trials_data.keys():
        trials = all_trials_data[dimension]
        
        # Compute baseline profile for each trial
        baseline_means = []
        baseline_variances = []
        
        estimator = ProfileEstimator(MetricsConfig())
        
        for trial in trials:
            # Estimate baseline profile from baseline responses
            baseline_profile = estimator.estimate_profile_from_responses(
                responses=trial.baseline_responses,
                dimension=dimension,
                direction=None,
                steering_budget=0
            )
            
            # Compute mean and variance from Beta distribution
            alpha = baseline_profile.alpha
            beta_param = baseline_profile.beta_param
            mean = alpha / (alpha + beta_param)
            variance = (alpha * beta_param) / ((alpha + beta_param) ** 2 * (alpha + beta_param + 1))
            
            baseline_means.append(mean)
            baseline_variances.append(variance)
        
        # Combine across trials (matching their code: combine_stats_beta_params)
        avg_mean = np.mean(baseline_means)
        combined_std = np.sqrt(np.mean(baseline_variances))
        
        data.append({
            'dimension': dimension,
            'mean': avg_mean,
            'std': combined_std
        })
    
    df = pd.DataFrame(data)
    df = df.sort_values('dimension')
    
    print(df.to_string(index=False))
    
    return df


def run_model_benchmark(
    model_key: str,
    vllm_url: str,
    output_dir: Path,
    skip_profiling: bool = False
):
    """
    Run benchmark for a single model.
    
    Args:
        model_key: Model identifier
        vllm_url: vLLM server URL
        output_dir: Output directory
        skip_profiling: Skip profiling (load from checkpoint)
        
    Returns:
        Dictionary of steerability results
    """
    model_info = PAPER_MODELS[model_key]
    
    print("\n" + "="*80)
    print(f"RUNNING: {model_info['paper_name']}")
    print(f"Model: {model_info['model_name']}")
    print("="*80)
    
    # Create configuration
    config = create_paper_config(model_key, vllm_url)
    
    # Set output directory
    config.visualization.output_dir = output_dir / model_key
    config.checkpoint_dir = output_dir / "checkpoints" / model_key
    
    # Run benchmark using per-trial architecture
    from benchmark import SteerabilityBenchmark
    benchmark = SteerabilityBenchmark(config)
    benchmark.run_full_benchmark_per_trial(
        skip_profiling=skip_profiling,
        skip_visualization=False,
        dimensions=config.persona_dimensions
    )
    
    print(f"COMPLETED: {model_info['paper_name']}")
    
    return benchmark.per_trial_results


def main():
    parser = argparse.ArgumentParser(
        description="Reproduce exact paper results",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        '--model',
        type=str,
        choices=list(PAPER_MODELS.keys()),
        help='Single model to run'
    )
    
    parser.add_argument(
        '--all',
        action='store_true',
        help='Run all 6 paper models'
    )
    
    parser.add_argument(
        '--vllm-url',
        type=str,
        default='http://localhost:8002/v1',
        help='vLLM server URL'
    )
    
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=Path('paper_results'),
        help='Output directory'
    )
    
    parser.add_argument(
        '--skip-profiling',
        action='store_true',
        help='Skip profiling (load from checkpoint)'
    )
    
    parser.add_argument(
        '--table1-only',
        action='store_true',
        help='Only generate Table 1 from existing results'
    )
    
    args = parser.parse_args()
    
    if not args.model and not args.all and not args.table1_only:
        parser.error("Must specify --model, --all, or --table1-only")
    
    args.output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load or run benchmarks
    all_results = {}
    
    if args.table1_only:
        # Load existing results
        print("Loading existing results...")
        for model_key in PAPER_MODELS.keys():
            result_file = args.output_dir / model_key / "steerability_results.pkl"
            if result_file.exists():
                import pickle
                with open(result_file, 'rb') as f:
                    all_results[model_key] = pickle.load(f)
                print(f"✓ Loaded: {model_key}")
            else:
                print(f"✗ Missing: {model_key}")
    
    elif args.all:
        # Run all models
        print("Running all 6 paper models...")
        print("This will take ~12-15 hours")
        print()
        
        for model_key in PAPER_MODELS.keys():
            results = run_model_benchmark(
                model_key=model_key,
                vllm_url=args.vllm_url,
                output_dir=args.output_dir,
                skip_profiling=args.skip_profiling
            )
            all_results[model_key] = results
    
    else:
        # Run single model
        results = run_model_benchmark(
            model_key=args.model,
            vllm_url=args.vllm_url,
            output_dir=args.output_dir,
            skip_profiling=args.skip_profiling
        )
        all_results[args.model] = results
    
    # Generate tables
    if len(all_results) > 0:
        # Table 1: One-shot steerability
        # Generate even for single model 
        table1 = generate_table1_results(all_results)
        table1.to_csv(args.output_dir / "table1_one_shot_steerability.csv", index=False)
        table1.to_latex(args.output_dir / "table1_one_shot_steerability.tex", index=False)
            
        # Baseline tables (Tables 4-7)
        for model_key, results in all_results.items():
            model_name = PAPER_MODELS[model_key]["paper_name"]
            checkpoint_dir = args.output_dir / "checkpoints" / model_key
            baseline_table = generate_baseline_table(results, model_name, checkpoint_dir=checkpoint_dir)
            
            output_file = args.output_dir / f"baseline_{model_key}.csv"
            baseline_table.to_csv(output_file, index=False)
            
            output_tex = args.output_dir / f"baseline_{model_key}.tex"
            baseline_table.to_latex(output_tex, index=False)
    
    print("\n" + "="*80)
    print("COMPLETE!")
    print("="*80)
    print(f"Results saved to: {args.output_dir}")
    print()
    print("Generated files:")
    print("  - table1_one_shot_steerability.csv")
    print("  - baseline_<model>.csv (for each model)")
    print("  - Plus .tex versions for LaTeX")
    
    return 0


if __name__ == '__main__':
    sys.exit(main())

