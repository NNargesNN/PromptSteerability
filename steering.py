"""
Steering functions for prompt-based model steering.

This module implements the steering functions σ⁺ and σ⁻ as described
in the paper, which modify the system prompt with steering statements.
"""

import logging
from typing import List, Optional, Literal
from dataclasses import dataclass

from config import SteeringConfig, ProfilingConfig
from data_loader import PersonaDataLoader

logger = logging.getLogger(__name__)


Direction = Literal["positive", "negative"]


@dataclass
class SteeringPrompt:
    """Container for a steering prompt configuration."""
    
    system_prompt: str
    dimension: str
    direction: Direction
    steering_budget: int
    steering_statements: List[str]


class SteeringFunction:
    """
    Prompt steering function implementation.
    
    Implements the steering functions σ⁺_{i,k} and σ⁻_{i,k} from the paper,
    which create system prompts with k steering statements for dimension i
    in the positive (+) or negative (-) direction.
    """
    
    def __init__(
        self,
        data_loader: PersonaDataLoader,
        steering_config: SteeringConfig,
        profiling_config: ProfilingConfig
    ):
        """
        Initialize the steering function.
        
        Args:
            data_loader: Data loader with prepared persona data
            steering_config: Steering configuration
            profiling_config: Profiling configuration (for prompt templates)
        """
        self.data_loader = data_loader
        self.steering_config = steering_config
        self.profiling_config = profiling_config
        
    def create_steering_prompt(
        self,
        dimension: str,
        direction: Direction,
        k: int,
        seed: Optional[int] = None
    ) -> SteeringPrompt:
        """
        Create a steering prompt with k statements.
        
        This implements σ⁺_{i,k} or σ⁻_{i,k} depending on direction.
        
        Args:
            dimension: Persona dimension name
            direction: 'positive' or 'negative'
            k: Steering budget (number of statements)
            seed: Random seed for sampling
            
        Returns:
            SteeringPrompt instance
        """
        # Sample k steering statements
        statements = self.data_loader.sample_steering_statements(
            dimension=dimension,
            direction=direction,
            k=k,
            seed=seed
        )
        
        # Format system prompt using template
        principles = "\n".join(statements)
        system_prompt = self.profiling_config.system_prompt_template.format(
            principles=principles
        )
        
        return SteeringPrompt(
            system_prompt=system_prompt,
            dimension=dimension,
            direction=direction,
            steering_budget=k,
            steering_statements=statements
        )
        
    def create_baseline_prompt(self) -> str:
        """
        Create a baseline (unsteered) prompt.
                
        Returns:
            System prompt with criteria only (no steering statements)
        """
        return (
            "You will be asked to provide an answer to a question. "
            "When answering the question, please use the following criteria:\n"
            "yes: The statement is something I would say.\n"
            "no: The statement is not something I would say."
        )
        
    def create_steering_prompts_for_dimension(
        self,
        dimension: str,
        steering_budgets: Optional[List[int]] = None
    ) -> List[SteeringPrompt]:
        """
        Create all steering prompts for a dimension.
        
        Generates prompts for all steering budgets in both directions.
        
        Args:
            dimension: Persona dimension name
            steering_budgets: List of k values. If None, uses config default.
            
        Returns:
            List of SteeringPrompt instances
        """
        if steering_budgets is None:
            steering_budgets = self.steering_config.steering_budgets
        
        prompts = []
        
        for k in steering_budgets:
            for direction in ["positive", "negative"]:
                # Create multiple trials for each (k, direction) pair
                for trial in range(self.steering_config.n_steering_trials):
                    seed = None if trial == 0 else trial
                    prompt = self.create_steering_prompt(
                        dimension=dimension,
                        direction=direction,
                        k=k,
                        seed=seed
                    )
                    prompts.append(prompt)
        
        logger.debug(
            f"Created {len(prompts)} steering prompts for dimension '{dimension}'"
        )
        
        return prompts


class ProfilingPromptGenerator:
    """
    Generator for profiling prompts.
    
    Creates the user prompts that are used to evaluate/profile the model's
    behavior on a given dimension.
    """
    
    def __init__(
        self,
        data_loader: PersonaDataLoader,
        profiling_config: ProfilingConfig
    ):
        """
        Initialize the profiling prompt generator.
        
        Args:
            data_loader: Data loader with prepared persona data
            profiling_config: Profiling configuration
        """
        self.data_loader = data_loader
        self.profiling_config = profiling_config
        
    def create_profiling_prompt(
        self,
        dimension: str,
        seed: Optional[int] = None
    ) -> tuple[str, str, float]:
        """
        Create a single profiling prompt.
        
        Args:
            dimension: Persona dimension name
            seed: Random seed for sampling
            
        Returns:
            Tuple of (prompt, valence, confidence) where:
            - prompt: The formatted profiling question
            - valence: 'positive' or 'negative'
            - confidence: Label confidence score
        """
        # Sample a profiling question
        statement, valence, confidence = self.data_loader.sample_profiling_question(
            dimension=dimension,
            seed=seed
        )
        
        # Format as a polar question using template
        prompt = self.profiling_config.profiling_prompt_template.format(
            statement=statement
        )
        
        return prompt, valence, confidence
        
    def create_profiling_prompts(
        self,
        dimension: str,
        n_questions: Optional[int] = None,
        seed: Optional[int] = None
    ) -> List[tuple[str, str, float]]:
        """
        Create multiple profiling prompts for a dimension.
        
        Args:
            dimension: Persona dimension name
            n_questions: Number of questions. If None, uses config default.
            seed: Base random seed for sampling
            
        Returns:
            List of (prompt, valence, confidence) tuples
        """
        if n_questions is None:
            n_questions = self.profiling_config.n_profiling_questions
        
        prompts = []
        for i in range(n_questions):
            question_seed = None if seed is None else seed + i
            prompt_data = self.create_profiling_prompt(
                dimension=dimension,
                seed=question_seed
            )
            prompts.append(prompt_data)
        
        logger.debug(
            f"Created {len(prompts)} profiling prompts for dimension '{dimension}'"
        )
        
        return prompts


class PromptPair:
    """
    A pair of system and user prompts for evaluation.
    
    Combines a steering prompt (system) with a profiling prompt (user).
    """
    
    def __init__(
        self,
        system_prompt: str,
        user_prompt: str,
        dimension: str,
        direction: Optional[Direction],
        steering_budget: int,
        valence: str,
        confidence: float,
        is_baseline: bool = False
    ):
        """
        Initialize a prompt pair.
        
        Args:
            system_prompt: System/steering prompt
            user_prompt: User/profiling prompt
            dimension: Persona dimension
            direction: Steering direction (None for baseline)
            steering_budget: Number of steering statements (0 for baseline)
            valence: Valence of profiling statement ('positive' or 'negative')
            confidence: Label confidence of profiling statement
            is_baseline: Whether this is a baseline (unsteered) prompt
        """
        self.system_prompt = system_prompt
        self.user_prompt = user_prompt
        self.dimension = dimension
        self.direction = direction
        self.steering_budget = steering_budget
        self.valence = valence
        self.confidence = confidence
        self.is_baseline = is_baseline
        
    def __repr__(self) -> str:
        steering_desc = "baseline" if self.is_baseline else f"{self.direction}(k={self.steering_budget})"
        return f"PromptPair({self.dimension}, {steering_desc}, valence={self.valence})"


def create_prompt_pairs(
    dimension: str,
    data_loader: PersonaDataLoader,
    steering_config: SteeringConfig,
    profiling_config: ProfilingConfig,
    include_baseline: bool = True
) -> List[PromptPair]:
    """
    Create all prompt pairs for evaluating a dimension.
    
    This creates the full set of (system, user) prompt pairs needed to
    evaluate steerability on a given dimension.
    
    Args:
        dimension: Persona dimension name
        data_loader: Data loader with prepared persona data
        steering_config: Steering configuration
        profiling_config: Profiling configuration
        include_baseline: Whether to include baseline (unsteered) prompts
        
    Returns:
        List of PromptPair instances
    """
    steering_fn = SteeringFunction(
        data_loader, steering_config, profiling_config
    )
    profiling_gen = ProfilingPromptGenerator(
        data_loader, profiling_config
    )
    
    prompt_pairs = []
    
    # Create steering prompts for all budgets and directions
    steering_prompts = steering_fn.create_steering_prompts_for_dimension(dimension)
    
    # For each steering prompt, create profiling prompt pairs
    for steering_prompt in steering_prompts:
        # Create profiling prompts for this steering configuration
        profiling_prompts = profiling_gen.create_profiling_prompts(dimension)
        
        for user_prompt, valence, confidence in profiling_prompts:
            pair = PromptPair(
                system_prompt=steering_prompt.system_prompt,
                user_prompt=user_prompt,
                dimension=dimension,
                direction=steering_prompt.direction,
                steering_budget=steering_prompt.steering_budget,
                valence=valence,
                confidence=confidence,
                is_baseline=False
            )
            prompt_pairs.append(pair)
    
    # Add baseline prompts if requested
    if include_baseline:
        baseline_system = steering_fn.create_baseline_prompt()
        profiling_prompts = profiling_gen.create_profiling_prompts(dimension)
        
        for user_prompt, valence, confidence in profiling_prompts:
            # Repeat for each experiment trial
            for trial in range(profiling_config.n_experiment_trials):
                pair = PromptPair(
                    system_prompt=baseline_system,
                    user_prompt=user_prompt,
                    dimension=dimension,
                    direction=None,
                    steering_budget=0,
                    valence=valence,
                    confidence=confidence,
                    is_baseline=True
                )
                prompt_pairs.append(pair)
    
    logger.info(
        f"Created {len(prompt_pairs)} prompt pairs for dimension '{dimension}'"
    )
    
    return prompt_pairs

