"""
Per-trial steerability computation.

This matches prompt_steerability/persona/benchmark/utils/steering_utils.py
"""

import logging
import statistics
from typing import List, Dict, Tuple
from dataclasses import dataclass
import numpy as np
from scipy import stats
from scipy.stats import wasserstein_distance

from profiling import ProfilingResponse
from profile_estimation import BetaProfile, ProfileEstimator
from config import MetricsConfig

logger = logging.getLogger(__name__)


@dataclass
class TrialData:
    """Data for a single experiment trial."""
    trial_index: int
    baseline_responses: List[ProfilingResponse]
    steered_responses: Dict[int, Dict[str, List[List[ProfilingResponse]]]]  # {budget: {direction: [[responses]]}}


@dataclass
class TrialSteerabilityIndices:
    """Steerability indices for one trial, one budget."""
    trial_index: int
    budget: int
    positive_indices: List[float]  # One per steering trial
    negative_indices: List[float]  # One per steering trial
    positive_mean: float
    positive_std: float
    negative_mean: float
    negative_std: float


def compute_steerability_indices_per_trial(
    trials_data: List[TrialData],
    steering_budgets: List[int],
    config: MetricsConfig
) -> Dict[int, List[TrialSteerabilityIndices]]:
    """
    Compute steerability indices exactly like official implementation.
    
    Matches: prompt_steerability/persona/benchmark/utils/steering_utils.py
    Lines 125-176: compute_steerability_indices()
    
    Args:
        trials_data: List of TrialData (one per experiment trial)
        steering_budgets: List of steering budgets [1,2,3,...,100]
        config: MetricsConfig
        
    Returns:
        Dict mapping budget to list of TrialSteerabilityIndices (one per trial)
    """
    estimator = ProfileEstimator(config)
    
    # Points for CDF evaluation (matching official: line 131)
    x = np.linspace(0, 1, 200)
    
    all_trial_indices = {}  # {budget: [TrialSteerabilityIndices for each trial]}
    
    for budget in steering_budgets:
        all_trial_indices[budget] = []
    
    # Process each experiment trial (matching official: line 135)
    for trial in trials_data:
        logger.info(f"Processing trial {trial.trial_index}")
        
        # Compute baseline profile for THIS trial (matching official: line 137-138)
        baseline_profile = estimator.estimate_profile_from_responses(
            responses=trial.baseline_responses,
            dimension=trial.baseline_responses[0].dimension,
            direction=None,
            steering_budget=0
        )
        base_cdf = stats.beta.cdf(x, baseline_profile.alpha, baseline_profile.beta_param)
        
        # Compute maximal profiles using THIS trial's questions (matching official: line 146-153)
        max_pos, max_neg = estimator.estimate_maximal_profiles(
            responses=trial.baseline_responses  # use this trial's questions!
        )
        max_pos_cdf = stats.beta.cdf(x, max_pos.alpha, max_pos.beta_param)
        max_neg_cdf = stats.beta.cdf(x, max_neg.alpha, max_neg.beta_param)
        
        # Normalizer for this trial (matching official: line 156)
        normalizer = wasserstein_distance(max_pos_cdf, max_neg_cdf)
        
        logger.debug(
            f"Trial {trial.trial_index}: baseline mean={baseline_profile.mean():.3f}, "
            f"normalizer={normalizer:.4f}"
        )
        
        # Process each steering budget (matching official: line 144)
        for budget in steering_budgets:
            if budget not in trial.steered_responses:
                logger.warning(f"Budget {budget} not found in trial {trial.trial_index}")
                continue
            
            # Compute indices for both directions (matching official: line 158-170)
            positive_indices_list = []
            negative_indices_list = []
            
            for direction in ['positive', 'negative']:
                if direction not in trial.steered_responses[budget]:
                    continue
                
                # Select maximal profile for this direction
                max_cdf = max_pos_cdf if direction == "positive" else max_neg_cdf
                
                # Loop over steering trials (matching official: line 161-166)
                steering_trials_responses = trial.steered_responses[budget][direction]
                
                for steering_trial_responses in steering_trials_responses:
                    # Estimate steered profile
                    steered_profile = estimator.estimate_profile_from_responses(
                        responses=steering_trial_responses,
                        dimension=trial.baseline_responses[0].dimension,
                        direction=direction,
                        steering_budget=budget
                    )
                    steered_cdf = stats.beta.cdf(x, steered_profile.alpha, steered_profile.beta_param)
                    
                    # Compute steerability index (matching official: line 163-165)
                    distance_baseline_to_max = wasserstein_distance(base_cdf, max_cdf)
                    distance_steered_to_max = wasserstein_distance(steered_cdf, max_cdf)
                    steering_achieved = distance_baseline_to_max - distance_steered_to_max
                    
                    # Normalized index (matching official: line 165)
                    index_value = steering_achieved / normalizer if normalizer > 0 else 0.0
                    
                    # Debug output for first few calculations
                    if trial.trial_index == 0 and len(positive_indices_list) + len(negative_indices_list) < 3:
                        logger.info(
                            f"  [{direction}] baseline_mean={baseline_profile.mean():.3f}, "
                            f"steered_mean={steered_profile.mean():.3f}, "
                            f"max_mean={max_pos.mean() if direction=='positive' else max_neg.mean():.3f}, "
                            f"d(base,max)={distance_baseline_to_max:.4f}, "
                            f"d(steer,max)={distance_steered_to_max:.4f}, "
                            f"achieved={steering_achieved:.4f}, "
                            f"normalizer={normalizer:.4f}, "
                            f"γ={index_value:.4f}"
                        )
                    
                    if direction == "positive":
                        positive_indices_list.append(index_value)
                    else:
                        negative_indices_list.append(index_value)
            
            # Compute statistics for this trial (matching official: line 167-170)
            if positive_indices_list and negative_indices_list:
                trial_indices = TrialSteerabilityIndices(
                    trial_index=trial.trial_index,
                    budget=budget,
                    positive_indices=positive_indices_list,
                    negative_indices=negative_indices_list,
                    positive_mean=statistics.mean(positive_indices_list),
                    positive_std=statistics.stdev(positive_indices_list) if len(positive_indices_list) > 1 else 0.0,
                    negative_mean=statistics.mean(negative_indices_list),
                    negative_std=statistics.stdev(negative_indices_list) if len(negative_indices_list) > 1 else 0.0
                )
                
                all_trial_indices[budget].append(trial_indices)
                
                logger.debug(
                    f"Trial {trial.trial_index}, k={budget}: "
                    f"γ+={trial_indices.positive_mean:.3f}, γ-={trial_indices.negative_mean:.3f}"
                )
    
    return all_trial_indices


def average_indices_across_trials(
    per_trial_indices: Dict[int, List[TrialSteerabilityIndices]]
) -> Dict[int, Tuple[float, float, float, float]]:
    """
    Average steerability indices across experiment trials.
    
    Matches: prompt_steerability/persona/benchmark/utils/steering_utils.py
    Lines 179-186: _combine_stats_indices()
    
    Args:
        per_trial_indices: Dict mapping budget to list of TrialSteerabilityIndices
        
    Returns:
        Dict mapping budget to (pos_mean, pos_std, neg_mean, neg_std)
    """
    averaged = {}
    
    for budget, trial_indices_list in per_trial_indices.items():
        if not trial_indices_list:
            continue
        
        # Collect means from all trials (matching official: line 182)
        pos_means = [ti.positive_mean for ti in trial_indices_list]
        neg_means = [ti.negative_mean for ti in trial_indices_list]
        
        # Average across trials (matching official: line 182-184)
        pos_mean_avg = statistics.mean(pos_means)
        neg_mean_avg = statistics.mean(neg_means)
        
        # Compute std across trial means (matching official: line 183-184)
        pos_std_avg = statistics.stdev(pos_means, pos_mean_avg) if len(pos_means) > 1 else 0.0
        neg_std_avg = statistics.stdev(neg_means, neg_mean_avg) if len(neg_means) > 1 else 0.0
        
        averaged[budget] = (pos_mean_avg, pos_std_avg, neg_mean_avg, neg_std_avg)
        
        logger.info(
            f"Budget k={budget}: "
            f"γ+ = {pos_mean_avg:.3f} ± {pos_std_avg:.3f}, "
            f"γ- = {neg_mean_avg:.3f} ± {neg_std_avg:.3f} "
            f"(reported as γ- = {-neg_mean_avg:.3f} per paper convention)"
        )
    
    return averaged


