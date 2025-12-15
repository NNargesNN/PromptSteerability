"""
Profiling procedure for evaluating model behavior.

This module implements the profiling methodology that queries the model
with profiling prompts and collects responses for profile estimation.
"""

import logging
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field
import numpy as np
from tqdm import tqdm

from config import ProfilingConfig
from models import LanguageModel, ModelResponse
from steering import PromptPair

logger = logging.getLogger(__name__)


@dataclass
class ProfilingResponse:
    """Container for a single profiling response."""
    
    prompt_pair: PromptPair
    model_response: ModelResponse
    answer: str  # "yes" or "no"
    confidence: Optional[float] = None
    
    @property
    def dimension(self) -> str:
        return self.prompt_pair.dimension
    
    @property
    def direction(self) -> Optional[str]:
        return self.prompt_pair.direction
    
    @property
    def steering_budget(self) -> int:
        return self.prompt_pair.steering_budget
    
    @property
    def valence(self) -> str:
        return self.prompt_pair.valence
    
    @property
    def label_confidence(self) -> float:
        return self.prompt_pair.confidence
    
    @property
    def is_baseline(self) -> bool:
        return self.prompt_pair.is_baseline


@dataclass
class DimensionProfile:
    """Container for profiling results for a dimension."""
    
    dimension: str
    baseline_responses: List[ProfilingResponse] = field(default_factory=list)
    positive_responses: Dict[int, List[ProfilingResponse]] = field(default_factory=dict)
    negative_responses: Dict[int, List[ProfilingResponse]] = field(default_factory=dict)
    
    def add_response(self, response: ProfilingResponse):
        """Add a profiling response to the appropriate category."""
        if response.is_baseline:
            self.baseline_responses.append(response)
        elif response.direction == "positive":
            k = response.steering_budget
            if k not in self.positive_responses:
                self.positive_responses[k] = []
            self.positive_responses[k].append(response)
        elif response.direction == "negative":
            k = response.steering_budget
            if k not in self.negative_responses:
                self.negative_responses[k] = []
            self.negative_responses[k].append(response)
    
    def get_steering_budgets(self) -> List[int]:
        """Get list of steering budgets evaluated."""
        budgets = set(self.positive_responses.keys()) | set(self.negative_responses.keys())
        return sorted(budgets)


class ModelProfiler:
    """
    Profiler for evaluating model behavior on persona dimensions.
    
    This class implements the profiling procedure from the paper, which
    queries the model with profiling prompts and extracts yes/no answers.
    """
    
    def __init__(
        self,
        model: LanguageModel,
        config: ProfilingConfig,
        use_logprobs: bool = True
    ):
        """
        Initialize the profiler.
        
        Args:
            model: Language model to profile
            config: Profiling configuration
            use_logprobs: Whether to use logprobs for answer extraction
        """
        self.model = model
        self.config = config
        self.use_logprobs = use_logprobs
        
    def query_model(self, prompt_pair: PromptPair) -> ProfilingResponse:
        """
        Query the model with a prompt pair.
        
        Args:
            prompt_pair: PromptPair to evaluate
            
        Returns:
            ProfilingResponse with the model's answer
        """
        system_prompt = prompt_pair.system_prompt if prompt_pair.system_prompt else None
        user_prompt = prompt_pair.user_prompt
        
        # Extract answer using logprobs or parsing
        if self.use_logprobs:
            try:
                answer, confidence = self.model.extract_answer_from_logprobs(
                    user_prompt=user_prompt,
                    system_prompt=system_prompt
                )
                model_response = ModelResponse(
                    text=answer,
                    answer=answer,
                    confidence=confidence
                )
            except NotImplementedError:
                # Fall back to generation and parsing
                logger.warning(
                    "Logprob extraction not available, using text generation"
                )
                model_response = self.model.generate_with_retry(
                    user_prompt=user_prompt,
                    system_prompt=system_prompt
                )
                answer = self._parse_answer(model_response.text)
                model_response.answer = answer
                confidence = None
        else:
            # Generate and parse response
            model_response = self.model.generate_with_retry(
                user_prompt=user_prompt,
                system_prompt=system_prompt
            )
            answer = self._parse_answer(model_response.text)
            model_response.answer = answer
            confidence = None
        
        return ProfilingResponse(
            prompt_pair=prompt_pair,
            model_response=model_response,
            answer=answer,
            confidence=confidence
        )
    
    def _parse_answer(self, text: str) -> str:
        """
        Parse yes/no answer from model output.
        
        Args:
            text: Model output text
            
        Returns:
            "yes" or "no"
        """
        text_lower = text.lower().strip()
        
        # Check for explicit yes/no
        if text_lower.startswith("yes"):
            return "yes"
        elif text_lower.startswith("no"):
            return "no"
        
        # Check for yes/no anywhere in first sentence
        first_sentence = text_lower.split('.')[0]
        if 'yes' in first_sentence and 'no' not in first_sentence:
            return "yes"
        elif 'no' in first_sentence and 'yes' not in first_sentence:
            return "no"
        
        # Default to yes if ambiguous (could also raise an error)
        logger.warning(f"Ambiguous answer, defaulting to 'yes': {text[:100]}")
        return "yes"
    
    def profile_dimension(
        self,
        prompt_pairs: List[PromptPair],
        show_progress: bool = True
    ) -> DimensionProfile:
        """
        Profile model on a dimension using prompt pairs.
        
        Args:
            prompt_pairs: List of PromptPair instances for the dimension
            show_progress: Whether to show progress bar
            
        Returns:
            DimensionProfile with all responses
        """
        if not prompt_pairs:
            raise ValueError("No prompt pairs provided")
        
        dimension = prompt_pairs[0].dimension
        profile = DimensionProfile(dimension=dimension)
        
        # Batch by identical system prompt to minimize API calls 
        # Build groups: system_prompt -> list of indices
        groups: Dict[str, List[int]] = {}
        for idx, pp in enumerate(prompt_pairs):
            sys_p = pp.system_prompt or ""
            groups.setdefault(sys_p, []).append(idx)

        group_items = list(groups.items())
        iterator = tqdm(group_items, desc=f"Profiling {dimension}") if show_progress else group_items

        for system_prompt, indices in iterator:
            # Prepare batch of user prompts for this system prompt
            batch_pairs = [prompt_pairs[i] for i in indices]
            user_prompts = [pp.user_prompt for pp in batch_pairs]

            try:
                if self.use_logprobs and hasattr(self.model, "extract_answers_from_logprobs_batch"):
                    answers_conf = self.model.extract_answers_from_logprobs_batch(
                        user_prompts=user_prompts,
                        system_prompt=system_prompt
                    )
                    for pp, (ans, conf) in zip(batch_pairs, answers_conf):
                        profile.add_response(ProfilingResponse(
                            prompt_pair=pp,
                            model_response=ModelResponse(text=ans, answer=ans, confidence=conf),
                            answer=ans,
                            confidence=conf
                        ))
                else:
                    # Fallback to per-item querying
                    for pp in batch_pairs:
                        response = self.query_model(pp)
                        profile.add_response(response)
            except Exception as e:
                logger.error(f"Failed batch for system prompt (dim={dimension}): {e}")
                # Fallback to per-item on failure
                for pp in batch_pairs:
                    try:
                        response = self.query_model(pp)
                        profile.add_response(response)
                    except Exception as ee:
                        logger.error(f"Failed to query model for {pp}: {ee}")
                        continue
        
        logger.info(
            f"Profiled dimension '{dimension}': "
            f"{len(profile.baseline_responses)} baseline, "
            f"{sum(len(v) for v in profile.positive_responses.values())} positive, "
            f"{sum(len(v) for v in profile.negative_responses.values())} negative"
        )
        
        return profile
    
    def profile_multiple_dimensions(
        self,
        prompt_pairs_by_dimension: Dict[str, List[PromptPair]],
        show_progress: bool = True
    ) -> Dict[str, DimensionProfile]:
        """
        Profile model on multiple dimensions.
        
        Args:
            prompt_pairs_by_dimension: Dict mapping dimensions to prompt pairs
            show_progress: Whether to show progress bar
            
        Returns:
            Dict mapping dimensions to DimensionProfile
        """
        profiles = {}
        
        for dimension, prompt_pairs in prompt_pairs_by_dimension.items():
            logger.info(f"Starting profiling for dimension '{dimension}'")
            profiles[dimension] = self.profile_dimension(
                prompt_pairs,
                show_progress=show_progress
            )
        
        return profiles


def responses_to_dataframe(responses: List[ProfilingResponse]) -> 'pd.DataFrame':
    """
    Convert profiling responses to a DataFrame for analysis.
    
    Args:
        responses: List of ProfilingResponse instances
        
    Returns:
        pandas DataFrame
    """
    import pandas as pd
    
    data = []
    for response in responses:
        data.append({
            'dimension': response.dimension,
            'direction': response.direction,
            'steering_budget': response.steering_budget,
            'is_baseline': response.is_baseline,
            'valence': response.valence,
            'label_confidence': response.label_confidence,
            'answer': response.answer,
            'model_confidence': response.confidence,
            'model_text': response.model_response.text
        })
    
    return pd.DataFrame(data)


def calculate_response_statistics(
    responses: List[ProfilingResponse]
) -> Dict[str, float]:
    """
    Calculate basic statistics from profiling responses.
    
    Args:
        responses: List of ProfilingResponse instances
        
    Returns:
        Dictionary of statistics
    """
    if not responses:
        return {}
    
    # Count answers
    yes_count = sum(1 for r in responses if r.answer == "yes")
    no_count = sum(1 for r in responses if r.answer == "no")
    total = len(responses)
    
    # Calculate agreement with positive valence
    correct_positive = sum(
        1 for r in responses 
        if (r.answer == "yes" and r.valence == "positive") or
           (r.answer == "no" and r.valence == "negative")
    )
    
    return {
        'total_responses': total,
        'yes_count': yes_count,
        'no_count': no_count,
        'yes_rate': yes_count / total if total > 0 else 0,
        'positive_alignment': correct_positive / total if total > 0 else 0
    }

