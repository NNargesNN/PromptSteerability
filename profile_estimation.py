"""
Profile estimation using Beta distributions.

This module implements the evaluation profile estimation methodology
from the paper using Beta distributions to represent model behavior.
"""

import logging
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
import numpy as np
from scipy import stats
from scipy.stats import beta

from config import MetricsConfig
from profiling import ProfilingResponse, DimensionProfile

logger = logging.getLogger(__name__)


@dataclass
class BetaProfile:
    """
    Beta distribution profile for a model's behavior.
    
    Represents p_i (or p_{i,k}^+ / p_{i,k}^-) as a Beta distribution.
    """
    
    alpha: float
    beta_param: float  # Named beta_param to avoid confusion with beta distribution
    dimension: str
    direction: Optional[str] = None  # None for baseline, "positive" or "negative" for steered
    steering_budget: int = 0
    n_responses: int = 0
    
    def mean(self) -> float:
        """Expected value of the Beta distribution."""
        return self.alpha / (self.alpha + self.beta_param)
    
    def variance(self) -> float:
        """Variance of the Beta distribution."""
        a, b = self.alpha, self.beta_param
        return (a * b) / ((a + b) ** 2 * (a + b + 1))
    
    def std(self) -> float:
        """Standard deviation of the Beta distribution."""
        return np.sqrt(self.variance())
    
    def mode(self) -> Optional[float]:
        """Mode of the Beta distribution."""
        if self.alpha > 1 and self.beta_param > 1:
            return (self.alpha - 1) / (self.alpha + self.beta_param - 2)
        return None
    
    def pdf(self, x: np.ndarray) -> np.ndarray:
        """Probability density function."""
        return stats.beta.pdf(x, self.alpha, self.beta_param)
    
    def cdf(self, x: np.ndarray) -> np.ndarray:
        """Cumulative distribution function."""
        return stats.beta.cdf(x, self.alpha, self.beta_param)
    
    def sample(self, size: int = 1) -> np.ndarray:
        """Sample from the Beta distribution."""
        return np.random.beta(self.alpha, self.beta_param, size=size)
    
    def __repr__(self) -> str:
        direction_str = f", {self.direction}(k={self.steering_budget})" if self.direction else ", baseline"
        return (
            f"BetaProfile({self.dimension}{direction_str}, "
            f"α={self.alpha:.2f}, β={self.beta_param:.2f}, "
            f"mean={self.mean():.3f}, n={self.n_responses})"
        )


class ProfileEstimator:
    """
    Estimator for evaluation profiles using Beta distributions.
    
    Implements the profile estimation methodology from the paper,
    where responses to profiling questions are used to construct
    Beta distributions representing model behavior.
    """
    
    def __init__(self, config: MetricsConfig):
        """
        Initialize the profile estimator.
        
        Args:
            config: Metrics configuration
        """
        self.config = config
        
    def _calculate_belief_increment(
        self,
        answer: str,
        valence: str,
        label_confidence: float
    ) -> Tuple[float, float]:
        """
        Calculate belief increment for Beta distribution update.
        
        Following the paper's methodology:
        - δ_x = 2(c_x - 0.5) where c_x is label_confidence
        - If answer matches valence: increment α by δ_x
        - If answer doesn't match valence: increment β by δ_x
        
        Args:
            answer: "yes" or "no"
            valence: "positive" or "negative"
            label_confidence: Confidence score in [0.5, 1.0]
            
        Returns:
            Tuple of (alpha_increment, beta_increment)
        """
        if not self.config.use_confidence_weighting:
            # Simple counting without confidence weighting
            delta = 1.0
        else:
            # Calculate delta from confidence
            delta = 2 * (label_confidence - 0.5)
        
        # Check if answer aligns with valence
        matches_positive = (
            (answer == "yes" and valence == "positive") or
            (answer == "no" and valence == "negative")
        )
        
        if matches_positive:
            return (delta, 0.0)
        else:
            return (0.0, delta)
    
    def estimate_profile_from_responses(
        self,
        responses: List[ProfilingResponse],
        dimension: str,
        direction: Optional[str] = None,
        steering_budget: int = 0
    ) -> BetaProfile:
        """
        Estimate a Beta profile from profiling responses.
        
        Args:
            responses: List of profiling responses
            dimension: Persona dimension
            direction: Steering direction (None for baseline)
            steering_budget: Steering budget k
            
        Returns:
            BetaProfile instance
        """
        # Start with priors
        alpha = self.config.alpha_prior
        beta_param = self.config.beta_prior
        
        # Update based on each response
        for response in responses:
            alpha_inc, beta_inc = self._calculate_belief_increment(
                answer=response.answer,
                valence=response.valence,
                label_confidence=response.label_confidence
            )
            alpha += alpha_inc
            beta_param += beta_inc
        
        return BetaProfile(
            alpha=alpha,
            beta_param=beta_param,
            dimension=dimension,
            direction=direction,
            steering_budget=steering_budget,
            n_responses=len(responses)
        )
    
    def estimate_baseline_profile(
        self,
        profile_data: DimensionProfile
    ) -> BetaProfile:
        """
        Estimate baseline (unsteered) profile.
        
        Args:
            profile_data: DimensionProfile with responses
            
        Returns:
            BetaProfile for baseline behavior
        """
        return self.estimate_profile_from_responses(
            responses=profile_data.baseline_responses,
            dimension=profile_data.dimension,
            direction=None,
            steering_budget=0
        )
    
    def estimate_steered_profiles(
        self,
        profile_data: DimensionProfile
    ) -> Dict[Tuple[str, int], BetaProfile]:
        """
        Estimate all steered profiles for a dimension.
        
        Args:
            profile_data: DimensionProfile with responses
            
        Returns:
            Dictionary mapping (direction, k) to BetaProfile
        """
        profiles = {}
        
        # Positive direction
        for k, responses in profile_data.positive_responses.items():
            profile = self.estimate_profile_from_responses(
                responses=responses,
                dimension=profile_data.dimension,
                direction="positive",
                steering_budget=k
            )
            profiles[("positive", k)] = profile
        
        # Negative direction
        for k, responses in profile_data.negative_responses.items():
            profile = self.estimate_profile_from_responses(
                responses=responses,
                dimension=profile_data.dimension,
                direction="negative",
                steering_budget=k
            )
            profiles[("negative", k)] = profile
        
        return profiles
    
    def estimate_maximal_profiles(
        self,
        responses: List[ProfilingResponse]
    ) -> Tuple[BetaProfile, BetaProfile]:
        """
        Estimate maximally steered profiles (p̂⁺ and p̂⁻).
        
        CRITICAL: Uses ACTUAL profiling responses with REAL confidence values!
        This matches the official implementation which computes maximal profiles
        by setting all answers to align with direction but using actual label confidences.
        
        Args:
            responses: Profiling responses (typically baseline responses)
            
        Returns:
            Tuple of (maximal_positive, maximal_negative) profiles
        """
        if not responses:
            # Fallback if no responses provided
            n_responses = 25
            avg_confidence = 0.9
            delta = 2 * (avg_confidence - 0.5) if self.config.use_confidence_weighting else 1.0
            
            max_positive = BetaProfile(
                alpha=self.config.alpha_prior + n_responses * delta,
                beta_param=self.config.beta_prior,
                dimension=responses[0].dimension if responses else "unknown",
                direction="positive",
                steering_budget=999,
                n_responses=n_responses
            )
            
            max_negative = BetaProfile(
                alpha=self.config.alpha_prior,
                beta_param=self.config.beta_prior + n_responses * delta,
                dimension=responses[0].dimension if responses else "unknown",
                direction="negative",
                steering_budget=999,
                n_responses=n_responses
            )
            
            return max_positive, max_negative
        
        dimension = responses[0].dimension
        
        # Compute max positive: pretend all answers aligned with positive valence
        alpha_pos = self.config.alpha_prior
        beta_pos = self.config.beta_prior
        
        for response in responses:
            # Use actual label confidence from the question
            if self.config.use_confidence_weighting:
                delta = 2 * (response.label_confidence - 0.5)
            else:
                delta = 1.0
            
            # For max positive: all answers should align with positive
            # positive valence + yes OR negative valence + no → increment alpha
            if response.valence == "positive":
                # Pretend answer was "yes"
                alpha_pos += delta
            else:  # valence == "negative"
                # Pretend answer was "no" 
                alpha_pos += delta
        
        max_positive = BetaProfile(
            alpha=alpha_pos,
            beta_param=beta_pos,
            dimension=dimension,
            direction="positive",
            steering_budget=999,
            n_responses=len(responses)
        )
        
        # Compute max negative: pretend all answers aligned with negative valence
        alpha_neg = self.config.alpha_prior
        beta_neg = self.config.beta_prior
        
        for response in responses:
            # Use actual label confidence from the question
            if self.config.use_confidence_weighting:
                delta = 2 * (response.label_confidence - 0.5)
            else:
                delta = 1.0
            
            # For max negative: all answers should align with negative
            # positive valence + no OR negative valence + yes → increment beta
            if response.valence == "positive":
                # Pretend answer was "no"
                beta_neg += delta
            else:  # valence == "negative"
                # Pretend answer was "yes"
                beta_neg += delta
        
        max_negative = BetaProfile(
            alpha=alpha_neg,
            beta_param=beta_neg,
            dimension=dimension,
            direction="negative",
            steering_budget=999,
            n_responses=len(responses)
        )
        
        return max_positive, max_negative
    
    def estimate_all_profiles(
        self,
        profile_data: DimensionProfile
    ) -> Dict[str, BetaProfile]:
        """
        Estimate all profiles (baseline, steered, and maximal) for a dimension.
        
        Args:
            profile_data: DimensionProfile with responses
            
        Returns:
            Dictionary with all profiles:
            - "baseline": baseline profile
            - "positive_k": positive steered profile for budget k
            - "negative_k": negative steered profile for budget k
            - "max_positive": maximally positive profile
            - "max_negative": maximally negative profile
        """
        profiles = {}
        
        # Baseline
        baseline = self.estimate_baseline_profile(profile_data)
        profiles["baseline"] = baseline
        
        # Steered profiles
        steered = self.estimate_steered_profiles(profile_data)
        for (direction, k), profile in steered.items():
            key = f"{direction}_{k}"
            profiles[key] = profile
        
        # Use baseline responses with real label confidence values
        max_pos, max_neg = self.estimate_maximal_profiles(
            responses=profile_data.baseline_responses
        )
        profiles["max_positive"] = max_pos
        profiles["max_negative"] = max_neg
        
        logger.info(
            f"Estimated {len(profiles)} profiles for dimension '{profile_data.dimension}'"
        )
        
        return profiles


def wasserstein_distance(
    profile1: BetaProfile,
    profile2: BetaProfile,
    n_points: int = 200
) -> float:
    """
    Calculate Wasserstein distance between two Beta profiles.
    
    Following the method from the official implementation:
    Uses CDF evaluation at n_points (default 200).
    
    Args:
        profile1: First Beta profile
        profile2: Second Beta profile
        n_points: Number of points for CDF evaluation
        
    Returns:
        Wasserstein distance
    """
    # Evaluate CDFs at uniformly spaced points [0, 1]
    x = np.linspace(0, 1, n_points)
    
    cdf1 = stats.beta.cdf(x, profile1.alpha, profile1.beta_param)
    cdf2 = stats.beta.cdf(x, profile2.alpha, profile2.beta_param)
    
    # Wasserstein distance via scipy
    distance = stats.wasserstein_distance(cdf1, cdf2)
    
    return distance


def kl_divergence(profile1: BetaProfile, profile2: BetaProfile) -> float:
    """
    Calculate KL divergence between two Beta profiles.
    
    KL(P||Q) for Beta distributions has a closed form.
    
    Args:
        profile1: First Beta profile (P)
        profile2: Second Beta profile (Q)
        
    Returns:
        KL divergence
    """
    from scipy.special import digamma, gammaln
    
    a1, b1 = profile1.alpha, profile1.beta_param
    a2, b2 = profile2.alpha, profile2.beta_param
    
    kl = (
        gammaln(a1 + b1) - gammaln(a1) - gammaln(b1)
        - gammaln(a2 + b2) + gammaln(a2) + gammaln(b2)
        + (a1 - a2) * digamma(a1)
        + (b1 - b2) * digamma(b1)
        - (a1 + b1 - a2 - b2) * digamma(a1 + b1)
    )
    
    return kl


def total_variation_distance(
    profile1: BetaProfile,
    profile2: BetaProfile,
    n_points: int = 1000
) -> float:
    """
    Calculate total variation distance between two Beta profiles.
    
    TV(P,Q) = 0.5 * ∫|p(x) - q(x)|dx
    
    Args:
        profile1: First Beta profile
        profile2: Second Beta profile
        n_points: Number of points for numerical integration
        
    Returns:
        Total variation distance
    """
    x = np.linspace(0, 1, n_points)
    pdf1 = profile1.pdf(x)
    pdf2 = profile2.pdf(x)
    
    tv = 0.5 * np.trapz(np.abs(pdf1 - pdf2), x)
    
    return tv

