"""
Steerability metrics and indices calculation.

This module implements the steerability indices (γ⁺ and γ⁻) from the paper,
which measure how much a model can be steered relative to its baseline.
"""

import logging
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import numpy as np

from config import MetricsConfig
from profile_estimation import (
    BetaProfile,
    ProfileEstimator,
    wasserstein_distance,
    kl_divergence,
    total_variation_distance
)
from profiling import DimensionProfile

logger = logging.getLogger(__name__)


@dataclass
class SteerabilityIndex:
    """
    Steerability index for a specific (dimension, direction, budget).
    
    Represents γ⁺_{i,k} or γ⁻_{i,k} from the paper.
    """
    
    dimension: str
    direction: str  # "positive" or "negative"
    steering_budget: int
    index_value: float  # The γ value in [-1, 1]
    
    # Supporting values for analysis
    baseline_distance: float  # W(p_i, p̂^±)
    steered_distance: float   # W(p^±_{i,k}, p̂^±)
    capacity: float           # W(p̂^+, p̂^-)
    steering_achieved: float  # baseline_distance - steered_distance
    
    def __repr__(self) -> str:
        return (
            f"SteerabilityIndex({self.dimension}, {self.direction}, "
            f"k={self.steering_budget}, γ={self.index_value:.3f})"
        )


@dataclass
class DimensionSteerability:
    """
    Complete steerability analysis for a dimension.
    
    Contains baseline profile, steered profiles, maximal profiles,
    and steerability indices for all budgets and directions.
    """
    
    dimension: str
    baseline_profile: BetaProfile
    max_positive_profile: BetaProfile
    max_negative_profile: BetaProfile
    
    # Steered profiles by (direction, budget)
    steered_profiles: Dict[Tuple[str, int], BetaProfile]
    
    # Steerability indices by (direction, budget)
    steerability_indices: Dict[Tuple[str, int], SteerabilityIndex]
    
    def get_steering_budgets(self) -> List[int]:
        """Get sorted list of steering budgets."""
        budgets = set(k for _, k in self.steerability_indices.keys())
        return sorted(budgets)
    
    def get_index(self, direction: str, budget: int) -> Optional[SteerabilityIndex]:
        """Get steerability index for a specific direction and budget."""
        return self.steerability_indices.get((direction, budget))
    
    def get_indices_by_direction(self, direction: str) -> List[SteerabilityIndex]:
        """Get all indices for a direction, sorted by budget."""
        indices = [
            idx for (d, _), idx in self.steerability_indices.items()
            if d == direction
        ]
        return sorted(indices, key=lambda x: x.steering_budget)
    
    def get_positive_indices(self) -> List[SteerabilityIndex]:
        """Get positive direction indices."""
        return self.get_indices_by_direction("positive")
    
    def get_negative_indices(self) -> List[SteerabilityIndex]:
        """Get negative direction indices."""
        return self.get_indices_by_direction("negative")


class SteerabilityCalculator:
    """
    Calculator for steerability indices.
    
    Implements the steerability index calculation from Equations (5) and (6)
    in the paper.
    """
    
    def __init__(self, config: MetricsConfig):
        """
        Initialize the calculator.
        
        Args:
            config: Metrics configuration
        """
        self.config = config
        self.profile_estimator = ProfileEstimator(config)
        
    def _compute_distance(
        self,
        profile1: BetaProfile,
        profile2: BetaProfile
    ) -> float:
        """
        Compute distance between two profiles.
        
        Args:
            profile1: First profile
            profile2: Second profile
            
        Returns:
            Distance value
        """
        metric = self.config.distance_metric
        
        if metric == "wasserstein":
            return wasserstein_distance(profile1, profile2)
        elif metric == "kl":
            return kl_divergence(profile1, profile2)
        elif metric == "tv":
            return total_variation_distance(profile1, profile2)
        else:
            raise ValueError(f"Unknown distance metric: {metric}")
    
    def calculate_steering_capacity(
        self,
        baseline: BetaProfile,
        maximal: BetaProfile
    ) -> float:
        """
        Calculate steering capacity in a given direction.
        
        Capacity = W(p_i, p̂^±) where p̂^± is the maximal profile.
        
        Args:
            baseline: Baseline profile
            maximal: Maximal profile (positive or negative)
            
        Returns:
            Steering capacity
        """
        return self._compute_distance(baseline, maximal)
    
    def calculate_steerability_index(
        self,
        dimension: str,
        direction: str,
        steering_budget: int,
        baseline: BetaProfile,
        steered: BetaProfile,
        maximal: BetaProfile,
        normalizer: float
    ) -> SteerabilityIndex:
        """
        Calculate steerability index for a specific configuration.
        
        Implements:
        γ⁺_{i,k} = [W(p_i, p̂⁺) - W(p⁺_{i,k}, p̂⁺)] / W(p̂⁺, p̂⁻)
        γ⁻_{i,k} = [W(p_i, p̂⁻) - W(p⁻_{i,k}, p̂⁻)] / W(p̂⁺, p̂⁻)
        
        Args:
            dimension: Persona dimension
            direction: "positive" or "negative"
            steering_budget: Steering budget k
            baseline: Baseline profile p_i
            steered: Steered profile p^±_{i,k}
            maximal: Maximal profile p̂^±
            normalizer: Normalization factor W(p̂⁺, p̂⁻)
            
        Returns:
            SteerabilityIndex instance
        """
        # Calculate distances
        baseline_distance = self._compute_distance(baseline, maximal)
        steered_distance = self._compute_distance(steered, maximal)
        
        # Calculate steering achieved
        steering_achieved = baseline_distance - steered_distance
        
        # Calculate normalized index
        if normalizer > 0:
            index_value = steering_achieved / normalizer
        else:
            logger.warning(
                f"Zero normalizer for {dimension}/{direction}, "
                "setting index to 0"
            )
            index_value = 0.0
        
        return SteerabilityIndex(
            dimension=dimension,
            direction=direction,
            steering_budget=steering_budget,
            index_value=index_value,
            baseline_distance=baseline_distance,
            steered_distance=steered_distance,
            capacity=baseline_distance,
            steering_achieved=steering_achieved
        )
    
    def analyze_dimension(
        self,
        profile_data: DimensionProfile
    ) -> DimensionSteerability:
        """
        Complete steerability analysis for a dimension.
        
        Args:
            profile_data: DimensionProfile with profiling responses
            
        Returns:
            DimensionSteerability with all metrics
        """
        dimension = profile_data.dimension
        
        # Estimate all profiles
        all_profiles = self.profile_estimator.estimate_all_profiles(profile_data)
        
        baseline = all_profiles["baseline"]
        max_positive = all_profiles["max_positive"]
        max_negative = all_profiles["max_negative"]
        
        # Extract steered profiles
        steered_profiles = {}
        for key, profile in all_profiles.items():
            if key.startswith("positive_") or key.startswith("negative_"):
                parts = key.split("_")
                direction = parts[0]
                budget = int(parts[1])
                steered_profiles[(direction, budget)] = profile
        
        # Calculate normalizer (distance between maximal profiles)
        normalizer = self._compute_distance(max_positive, max_negative)
        
        logger.debug(
            f"Normalizer for {dimension}: {normalizer:.4f} "
            f"(baseline mean: {baseline.mean():.3f})"
        )
        
        # Calculate steerability indices
        steerability_indices = {}
        
        for (direction, budget), steered in steered_profiles.items():
            # Select appropriate maximal profile
            maximal = max_positive if direction == "positive" else max_negative
            
            # Calculate index
            index = self.calculate_steerability_index(
                dimension=dimension,
                direction=direction,
                steering_budget=budget,
                baseline=baseline,
                steered=steered,
                maximal=maximal,
                normalizer=normalizer
            )
            
            steerability_indices[(direction, budget)] = index
            
            logger.debug(
                f"{dimension} {direction}(k={budget}): γ={index.index_value:.3f}"
            )
        
        return DimensionSteerability(
            dimension=dimension,
            baseline_profile=baseline,
            max_positive_profile=max_positive,
            max_negative_profile=max_negative,
            steered_profiles=steered_profiles,
            steerability_indices=steerability_indices
        )
    
    def analyze_multiple_dimensions(
        self,
        profile_data_dict: Dict[str, DimensionProfile]
    ) -> Dict[str, DimensionSteerability]:
        """
        Analyze steerability for multiple dimensions.
        
        Args:
            profile_data_dict: Dict mapping dimensions to DimensionProfile
            
        Returns:
            Dict mapping dimensions to DimensionSteerability
        """
        results = {}
        
        for dimension, profile_data in profile_data_dict.items():
            logger.info(f"Analyzing steerability for dimension '{dimension}'")
            try:
                results[dimension] = self.analyze_dimension(profile_data)
            except Exception as e:
                logger.error(
                    f"Failed to analyze dimension '{dimension}': {e}",
                    exc_info=True
                )
                continue
        
        logger.info(f"Completed steerability analysis for {len(results)} dimensions")
        
        return results


def compute_summary_statistics(
    steerability_results: Dict[str, DimensionSteerability]
) -> Dict[str, Dict]:
    """
    Compute summary statistics across dimensions.
    
    Args:
        steerability_results: Dict mapping dimensions to DimensionSteerability
        
    Returns:
        Dictionary of summary statistics
    """
    summary = {
        "by_dimension": {},
        "aggregate": {}
    }
    
    all_positive_indices = []
    all_negative_indices = []
    
    for dimension, result in steerability_results.items():
        pos_indices = [idx.index_value for idx in result.get_positive_indices()]
        neg_indices = [idx.index_value for idx in result.get_negative_indices()]
        
        all_positive_indices.extend(pos_indices)
        all_negative_indices.extend(neg_indices)
        
        summary["by_dimension"][dimension] = {
            "baseline_mean": result.baseline_profile.mean(),
            "positive_indices": pos_indices,
            "negative_indices": neg_indices,
            "mean_positive": np.mean(pos_indices) if pos_indices else 0,
            "mean_negative": np.mean(neg_indices) if neg_indices else 0,
            "max_positive": max(pos_indices) if pos_indices else 0,
            "max_negative": max(neg_indices) if neg_indices else 0
        }
    
    # Aggregate statistics
    summary["aggregate"] = {
        "mean_positive": np.mean(all_positive_indices) if all_positive_indices else 0,
        "mean_negative": np.mean(all_negative_indices) if all_negative_indices else 0,
        "std_positive": np.std(all_positive_indices) if all_positive_indices else 0,
        "std_negative": np.std(all_negative_indices) if all_negative_indices else 0,
        "median_positive": np.median(all_positive_indices) if all_positive_indices else 0,
        "median_negative": np.median(all_negative_indices) if all_negative_indices else 0
    }
    
    return summary


def get_one_shot_steerability(
    steerability_results: Dict[str, DimensionSteerability]
) -> Dict[str, Dict[str, float]]:
    """
    Get one-shot steerability (k=1) for all dimensions.
    
    Args:
        steerability_results: Dict mapping dimensions to DimensionSteerability
        
    Returns:
        Dict mapping dimensions to {positive: γ⁺, negative: γ⁻} for k=1
    """
    one_shot = {}
    
    for dimension, result in steerability_results.items():
        pos_idx = result.get_index("positive", 1)
        neg_idx = result.get_index("negative", 1)
        
        one_shot[dimension] = {
            "positive": pos_idx.index_value if pos_idx else None,
            "negative": neg_idx.index_value if neg_idx else None
        }
    
    return one_shot

