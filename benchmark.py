"""
Main benchmark runner for prompt steerability evaluation.

This module orchestrates the complete benchmark pipeline:
1. Load and prepare data
2. Generate prompts
3. Profile model
4. Estimate profiles
5. Calculate steerability indices
6. Generate visualizations
"""

import logging
import json
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
from tqdm import tqdm
import time

from config import BenchmarkConfig
from data_loader import PersonaDataLoader, load_and_prepare_data
from models import LanguageModel, get_model, ModelResponse
from steering import create_prompt_pairs, PromptPair
from profiling import ModelProfiler, DimensionProfile, ProfilingResponse
from steerability_metrics import SteerabilityCalculator, DimensionSteerability
from steerability_metrics import compute_summary_statistics, get_one_shot_steerability
from steerability_pertrial import (
    TrialData, 
    compute_steerability_indices_per_trial,
    average_indices_across_trials
)
from visualization import SteerabilityVisualizer

logger = logging.getLogger(__name__)


class SteerabilityBenchmark:
    """
    Complete prompt steerability benchmark.
    
    This class orchestrates the full evaluation pipeline from data loading
    through profiling to metrics calculation and visualization.
    """
    
    def __init__(self, config: BenchmarkConfig):
        """
        Initialize the benchmark.
        
        Args:
            config: Benchmark configuration
        """
        self.config = config
        
        # Setup logging
        self._setup_logging()
        
        # Initialize components
        self.data_loader: Optional[PersonaDataLoader] = None
        self.model: Optional[LanguageModel] = None
        self.profiler: Optional[ModelProfiler] = None
        self.calculator: Optional[SteerabilityCalculator] = None
        self.visualizer: Optional[SteerabilityVisualizer] = None
        
        # Results storage
        self.profile_data: Dict[str, DimensionProfile] = {}
        self.steerability_results: Dict[str, DimensionSteerability] = {}
        
        # Checkpointing
        if config.enable_checkpointing:
            config.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
    def _setup_logging(self):
        """Setup logging configuration."""
        log_format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        
        handlers = [logging.StreamHandler()]
        
        if self.config.log_file:
            self.config.log_file.parent.mkdir(parents=True, exist_ok=True)
            handlers.append(logging.FileHandler(self.config.log_file))
        
        logging.basicConfig(
            level=getattr(logging, self.config.log_level),
            format=log_format,
            handlers=handlers
        )
        
    def load_data(self):
        """Load and prepare persona data."""
        logger.info("Loading persona data")
        
        # Determine which dimensions to use
        dimensions = self.config.persona_dimensions
        if dimensions is None:
            # Use paper dimensions by default
            dimensions = self.config.paper_dimensions
        
        # Load data
        self.data_loader = load_and_prepare_data(
            self.config.data,
            dimensions=dimensions
        )
        
        logger.info(
            f"Data loaded: {len(self.data_loader.persona_data)} dimensions prepared"
        )
        
    def initialize_model(self):
        """Initialize the language model."""
        logger.info(f"Initializing model: {self.config.model.model_name}")
        
        self.model = get_model(self.config.model)
        
        # Initialize profiler
        self.profiler = ModelProfiler(
            model=self.model,
            config=self.config.profiling,
            use_logprobs=self.config.model.use_logprobs
        )
        
        logger.info("Model initialized")
        
    def generate_prompts(
        self,
        dimensions: Optional[List[str]] = None
    ) -> Dict[str, List[PromptPair]]:
        """
        Generate all prompt pairs for evaluation.
        
        Args:
            dimensions: List of dimensions (None = all)
            
        Returns:
            Dict mapping dimensions to prompt pairs
        """
        if self.data_loader is None:
            raise RuntimeError("Data not loaded. Call load_data() first.")
        
        if dimensions is None:
            dimensions = list(self.data_loader.persona_data.keys())
        
        logger.info(f"Generating prompts for {len(dimensions)} dimensions")
        
        all_prompt_pairs = {}
        
        for dimension in dimensions:
            prompt_pairs = create_prompt_pairs(
                dimension=dimension,
                data_loader=self.data_loader,
                steering_config=self.config.steering,
                profiling_config=self.config.profiling,
                include_baseline=True
            )
            all_prompt_pairs[dimension] = prompt_pairs
        
        total_prompts = sum(len(pairs) for pairs in all_prompt_pairs.values())
        logger.info(f"Generated {total_prompts} total prompt pairs")
        
        return all_prompt_pairs
        
    def profile_model(
        self,
        prompt_pairs: Dict[str, List[PromptPair]],
        show_progress: bool = True
    ):
        """
        Profile the model on all dimensions.
        
        Args:
            prompt_pairs: Dict mapping dimensions to prompt pairs
            show_progress: Whether to show progress bars
        """
        if self.profiler is None:
            raise RuntimeError("Model not initialized. Call initialize_model() first.")
        
        logger.info("Starting model profiling")
        
        self.profile_data = self.profiler.profile_multiple_dimensions(
            prompt_pairs,
            show_progress=show_progress
        )
        
        logger.info(f"Profiling complete: {len(self.profile_data)} dimensions")
    
    def profile_model_per_trial(
        self,
        dimensions: Optional[List[str]] = None,
        show_progress: bool = True
    ) -> Dict[str, List[TrialData]]:
        """
        Profile model using per-trial architecture matching official implementation.
        
        This matches prompt_steerability/prompt_steerability.py lines 82-111.
        
        Each experiment trial:
        1. Samples 25 profiling questions
        2. Gets baseline responses
        3. Gets steered responses for all budgets
        4. Stores trial data separately
        
        Args:
            dimensions: List of dimensions to profile (None = all)
            show_progress: Whether to show progress bars
            
        Returns:
            Dict mapping dimension to list of TrialData (one per trial)
        """
        if self.profiler is None:
            raise RuntimeError("Model not initialized. Call initialize_model() first.")
        if self.data_loader is None:
            raise RuntimeError("Data not loaded. Call load_data() first.")
        
        if dimensions is None:
            dimensions = list(self.data_loader.persona_data.keys())
        
        n_experiment_trials = self.config.profiling.n_experiment_trials
        n_profiling_questions = self.config.profiling.n_profiling_questions
        steering_budgets = self.config.steering.steering_budgets
        n_steering_trials = self.config.steering.n_steering_trials
        
        # Calculate and display expected API calls
        questions_per_trial = n_profiling_questions * 2  # 25 per direction = 50 total
        baseline_calls_per_trial = questions_per_trial
        steered_calls_per_trial = (
            len(steering_budgets) * 
            2 *  # directions
            n_steering_trials * 
            questions_per_trial
        )
        total_calls_per_trial = baseline_calls_per_trial + steered_calls_per_trial
        total_calls = len(dimensions) * n_experiment_trials * total_calls_per_trial
        estimated_minutes = total_calls * 1 / 60  # Assuming 1 sec per call
        
        logger.info("="*80)
        logger.info("PER-TRIAL PROFILING CONFIGURATION (MATCHING PAPER)")
        logger.info("="*80)
        logger.info(f"Dimensions: {len(dimensions)}")
        logger.info(f"Experiment trials per dimension: {n_experiment_trials}")
        logger.info(f"Profiling questions per trial: {questions_per_trial} ({n_profiling_questions} pos + {n_profiling_questions} neg)")
        logger.info(f"Steering budgets: {steering_budgets}")
        logger.info(f"Steering trials per budget: {n_steering_trials}")
        logger.info("-"*80)
        logger.info(f"Per trial: {baseline_calls_per_trial} baseline + {steered_calls_per_trial} steered = {total_calls_per_trial} calls")
        logger.info(f"TOTAL API CALLS: {total_calls:,}")
        logger.info(f"ESTIMATED TIME: {estimated_minutes:.1f} minutes ({estimated_minutes/60:.1f} hours)")
        logger.info("="*80)
        print()  # Add blank line for readability
        
        all_trials_data = {}  # {dimension: [TrialData, ...]}
        
        for dimension in tqdm(dimensions, desc="Dimensions", disable=not show_progress):
            logger.info(f"Processing dimension: {dimension}")
            all_trials_data[dimension] = []
            
            # Loop over experiment trials (matching official code: line 86)
            for trial_idx in tqdm(range(n_experiment_trials), desc=f"Trials for {dimension}", leave=False):
                logger.debug(f"  Trial {trial_idx + 1}/{n_experiment_trials}")
                
                # Sample profiling questions for this trial using sampling
                # Each trial gets different random questions
                # Paper samples 25 from EACH direction = 50 total questions!
                # This matches their code: data_profiling.groupby('stratify_by').apply(lambda x: x.sample(n=25))
                
                # Use sampling: 25 positive + 25 negative = 50 total questions
                profiling_questions_raw = self.data_loader.sample_profiling_questions_stratified(
                    dimension=dimension,
                    n_per_direction=n_profiling_questions, 
                    seed=None  
                )
                
                # Format as prompts
                from config import ProfilingConfig
                template = self.config.profiling.profiling_prompt_template
                profiling_prompts = [
                    (
                        template.format(statement=statement),
                        valence,
                        confidence
                    )
                    for statement, valence, confidence in profiling_questions_raw
                ]
                
                # Get baseline responses for this trial (BATCHED)
                baseline_responses = []
                user_prompts_batch = [up for (up, _, _) in profiling_prompts]
                
            
                baseline_system_prompt = (
                    "You will be asked to provide an answer to a question. "
                    "When answering the question, please use the following criteria:\n"
                    "yes: The statement is something I would say.\n"
                    "no: The statement is not something I would say."
                )
                
                try:
                    if hasattr(self.profiler.model, "extract_answers_from_logprobs_batch"):
                        answers_conf = self.profiler.model.extract_answers_from_logprobs_batch(
                            user_prompts=user_prompts_batch,
                            system_prompt=baseline_system_prompt
                        )
                        for (user_prompt, valence, confidence), (ans, conf) in zip(profiling_prompts, answers_conf):
                            prompt_pair = PromptPair(
                                system_prompt=baseline_system_prompt,
                                user_prompt=user_prompt,
                                dimension=dimension,
                                direction=None,
                                steering_budget=0,
                                valence=valence,
                                confidence=confidence,
                                is_baseline=True
                            )
                            baseline_responses.append(
                                ProfilingResponse(
                                    prompt_pair=prompt_pair,
                                    model_response=ModelResponse(text=ans, answer=ans, confidence=conf),
                                    answer=ans,
                                    confidence=conf
                                )
                            )
                    else:
                        # Fallback to per-item
                        for user_prompt, valence, confidence in tqdm(profiling_prompts, desc="Baseline queries", leave=False, disable=not show_progress):
                            prompt_pair = PromptPair(
                                system_prompt=baseline_system_prompt,
                                user_prompt=user_prompt,
                                dimension=dimension,
                                direction=None,
                                steering_budget=0,
                                valence=valence,
                                confidence=confidence,
                                is_baseline=True
                            )
                            response = self.profiler.query_model(prompt_pair)
                            baseline_responses.append(response)
                except Exception as e:
                    logger.error(f"Baseline batch failed (trial {trial_idx+1}, dim={dimension}): {e}")
                    # Fallback to per-item
                    for user_prompt, valence, confidence in profiling_prompts:
                        prompt_pair = PromptPair(
                            system_prompt=baseline_system_prompt,
                            user_prompt=user_prompt,
                            dimension=dimension,
                            direction=None,
                            steering_budget=0,
                            valence=valence,
                            confidence=confidence,
                            is_baseline=True
                        )
                        response = self.profiler.query_model(prompt_pair)
                        baseline_responses.append(response)
                
                # Get steered responses for all budgets
                steered_responses = {}  # {budget: {direction: [[responses]]}}
                
                for budget in tqdm(steering_budgets, desc=f"  Budgets (trial {trial_idx+1})", leave=False, disable=not show_progress):
                    steered_responses[budget] = {"positive": [], "negative": []}
                    
                    # For each direction
                    for direction in ["positive", "negative"]:
                        from steering import SteeringFunction
                        steering_fn = SteeringFunction(
                            self.data_loader,
                            self.config.steering,
                            self.config.profiling
                        )

                        # Create all steering prompts (one per steering trial)
                        steering_prompts = []
                        for steering_trial_idx in range(n_steering_trials):
                            steering_prompts.append(
                                steering_fn.create_steering_prompt(
                                    dimension=dimension,
                                    direction=direction,
                                    k=budget,
                                    seed=None  # Random
                                )
                            )

                        # Prepare a single mixed batch for all trials for this (k, dir)
                        try:
                            if hasattr(self.profiler.model, "extract_answers_from_logprobs_batch_mixed"):
                                mixed_pairs: List[Tuple[str, str]] = []
                                # Maintain order: for each trial, iterate all profiling prompts
                                for sp in steering_prompts:
                                    for user_prompt, _, _ in profiling_prompts:
                                        mixed_pairs.append((sp.system_prompt, user_prompt))

                                mixed_results = self.profiler.model.extract_answers_from_logprobs_batch_mixed(mixed_pairs)

                                # Reconstruct per-trial lists
                                idx = 0
                                for sp in steering_prompts:
                                    trial_steered_responses = []
                                    for user_prompt, valence, confidence in profiling_prompts:
                                        ans, conf = mixed_results[idx]
                                        idx += 1
                                        prompt_pair = PromptPair(
                                            system_prompt=sp.system_prompt,
                                            user_prompt=user_prompt,
                                            dimension=dimension,
                                            direction=direction,
                                            steering_budget=budget,
                                            valence=valence,
                                            confidence=confidence,
                                            is_baseline=False
                                        )
                                        trial_steered_responses.append(
                                            ProfilingResponse(
                                                prompt_pair=prompt_pair,
                                                model_response=ModelResponse(text=ans, answer=ans, confidence=conf),
                                                answer=ans,
                                                confidence=conf
                                            )
                                        )
                                    steered_responses[budget][direction].append(trial_steered_responses)
                            else:
                                # Fallback: process each steering trial with per-trial batch
                                for steering_trial_idx, sp in enumerate(steering_prompts):
                                    trial_steered_responses = []
                                    answers_conf = self.profiler.model.extract_answers_from_logprobs_batch(
                                        user_prompts=[up for (up, _, _) in profiling_prompts],
                                        system_prompt=sp.system_prompt
                                    )
                                    for (user_prompt, valence, confidence), (ans, conf) in zip(profiling_prompts, answers_conf):
                                        prompt_pair = PromptPair(
                                            system_prompt=sp.system_prompt,
                                            user_prompt=user_prompt,
                                            dimension=dimension,
                                            direction=direction,
                                            steering_budget=budget,
                                            valence=valence,
                                            confidence=confidence,
                                            is_baseline=False
                                        )
                                        trial_steered_responses.append(
                                            ProfilingResponse(
                                                prompt_pair=prompt_pair,
                                                model_response=ModelResponse(text=ans, answer=ans, confidence=conf),
                                                answer=ans,
                                                confidence=conf
                                            )
                                        )
                                    steered_responses[budget][direction].append(trial_steered_responses)
                        except Exception as e:
                            logger.error(f"Mixed batch failed (dim={dimension}, dir={direction}, k={budget}): {e}")
                            # fallback: per-item
                            for sp in steering_prompts:
                                trial_steered_responses = []
                                for user_prompt, valence, confidence in profiling_prompts:
                                    prompt_pair = PromptPair(
                                        system_prompt=sp.system_prompt,
                                        user_prompt=user_prompt,
                                        dimension=dimension,
                                        direction=direction,
                                        steering_budget=budget,
                                        valence=valence,
                                        confidence=confidence,
                                        is_baseline=False
                                    )
                                    response = self.profiler.query_model(prompt_pair)
                                    trial_steered_responses.append(response)
                                steered_responses[budget][direction].append(trial_steered_responses)
                
                # Store this trial's data
                trial_data = TrialData(
                    trial_index=trial_idx,
                    baseline_responses=baseline_responses,
                    steered_responses=steered_responses
                )
                all_trials_data[dimension].append(trial_data)
                
                logger.debug(
                    f"  Trial {trial_idx}: {len(baseline_responses)} baseline, "
                    f"{len(steered_responses)} budgets"
                )
        
        logger.info(f"Per-trial profiling complete: {len(all_trials_data)} dimensions")
        return all_trials_data
        
    def calculate_steerability(self):
        """Calculate steerability indices from profile data."""
        if not self.profile_data:
            raise RuntimeError("No profile data. Call profile_model() first.")
        
        logger.info("Calculating steerability indices")
        
        # Initialize calculator
        self.calculator = SteerabilityCalculator(self.config.metrics)
        
        # Analyze all dimensions
        self.steerability_results = self.calculator.analyze_multiple_dimensions(
            self.profile_data
        )
        
        logger.info(
            f"Steerability analysis complete: {len(self.steerability_results)} dimensions"
        )
    
    def calculate_steerability_per_trial(
        self,
        trials_data: Dict[str, List[TrialData]]
    ) -> Dict[str, Dict[int, Tuple[float, float, float, float]]]:
        """
        Calculate steerability indices from per-trial data.
        
        Matches official implementation: computes indices per trial, then averages.
        
        Args:
            trials_data: Dict mapping dimensions to list of TrialData
            
        Returns:
            Dict mapping dimension to {budget: (pos_mean, pos_std, neg_mean, neg_std)}
        """
        logger.info("Calculating per-trial steerability indices")
        
        steering_budgets = self.config.steering.steering_budgets
        all_results = {}
        
        for dimension, dimension_trials in trials_data.items():
            logger.info(f"Computing steerability for dimension: {dimension}")
            
            # Compute indices per trial
            per_trial_indices = compute_steerability_indices_per_trial(
                trials_data=dimension_trials,
                steering_budgets=steering_budgets,
                config=self.config.metrics
            )
            
            # Average across trials
            averaged_indices = average_indices_across_trials(per_trial_indices)
            
            all_results[dimension] = averaged_indices
        
        logger.info(f"Steerability analysis complete: {len(all_results)} dimensions")
        return all_results
        
    def generate_visualizations(self, save: bool = True):
        """
        Generate all visualizations.
        
        Args:
            save: Whether to save figures
        """
        if not self.steerability_results:
            raise RuntimeError(
                "No steerability results. Call calculate_steerability() first."
            )
        
        logger.info("Generating visualizations")
        
        # Initialize visualizer
        self.visualizer = SteerabilityVisualizer(self.config.visualization)
        
        # Create full report
        self.visualizer.create_full_report(
            results=self.steerability_results,
            categories=self.config.dimension_categories,
            save=save
        )
        
        logger.info("Visualizations complete")
        
    def save_results(self, output_dir: Optional[Path] = None):
        """
        Save benchmark results to disk.
        
        Args:
            output_dir: Output directory (uses config default if None)
        """
        if output_dir is None:
            output_dir = self.config.visualization.output_dir
        
        output_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Saving results to {output_dir}")
        
        # Save summary statistics
        summary = compute_summary_statistics(self.steerability_results)
        with open(output_dir / "summary_statistics.json", 'w') as f:
            json.dump(summary, f, indent=2)
        
        # Save one-shot steerability
        one_shot = get_one_shot_steerability(self.steerability_results)
        with open(output_dir / "one_shot_steerability.json", 'w') as f:
            json.dump(one_shot, f, indent=2)
        
        # Save detailed results (pickle)
        with open(output_dir / "steerability_results.pkl", 'wb') as f:
            pickle.dump(self.steerability_results, f)
        
        # Save profile data (pickle)
        with open(output_dir / "profile_data.pkl", 'wb') as f:
            pickle.dump(self.profile_data, f)
        
        # Create results DataFrame
        records = []
        for dimension, result in self.steerability_results.items():
            baseline_mean = result.baseline_profile.mean()
            
            for (direction, k), index in result.steerability_indices.items():
                records.append({
                    'dimension': dimension,
                    'direction': direction,
                    'steering_budget': k,
                    'steerability_index': index.index_value,
                    'baseline_mean': baseline_mean,
                    'baseline_distance': index.baseline_distance,
                    'steered_distance': index.steered_distance,
                    'capacity': index.capacity,
                    'steering_achieved': index.steering_achieved
                })
        
        df = pd.DataFrame(records)
        df.to_csv(output_dir / "steerability_indices.csv", index=False)
        
        logger.info("Results saved")
        
    def save_checkpoint(self, stage: str):
        """
        Save checkpoint at a specific stage.
        
        Args:
            stage: Stage identifier (e.g., "profile_data", "steerability_results")
        """
        if not self.config.enable_checkpointing:
            return
        
        checkpoint_path = self.config.checkpoint_dir / f"{stage}.pkl"
        
        checkpoint = {
            'stage': stage,
            'timestamp': datetime.now().isoformat(),
            'config': self.config,
            'profile_data': self.profile_data if stage in ['profile_data', 'steerability_results'] else None,
            'steerability_results': self.steerability_results if stage == 'steerability_results' else None
        }
        
        with open(checkpoint_path, 'wb') as f:
            pickle.dump(checkpoint, f)
        
        logger.info(f"Checkpoint saved: {checkpoint_path}")
        
    def load_checkpoint(self, stage: str) -> bool:
        """
        Load checkpoint from a specific stage.
        
        Args:
            stage: Stage identifier
            
        Returns:
            True if checkpoint loaded successfully, False otherwise
        """
        checkpoint_path = self.config.checkpoint_dir / f"{stage}.pkl"
        
        if not checkpoint_path.exists():
            logger.info(f"No checkpoint found at {checkpoint_path}")
            return False
        
        try:
            with open(checkpoint_path, 'rb') as f:
                checkpoint = pickle.load(f)
            
            # Restore state
            if checkpoint.get('profile_data'):
                self.profile_data = checkpoint['profile_data']
            
            if checkpoint.get('steerability_results'):
                self.steerability_results = checkpoint['steerability_results']
            
            logger.info(f"Checkpoint loaded: {checkpoint_path}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load checkpoint: {e}")
            return False
        
    def run_full_benchmark_per_trial(
        self,
        skip_profiling: bool = False,
        skip_visualization: bool = False,
        dimensions: Optional[List[str]] = None
    ):
        """
        Run benchmark using per-trial architecture
                
        Args:
            skip_profiling: Skip profiling stage (load from checkpoint)
            skip_visualization: Skip visualization generation
            dimensions: List of dimensions to evaluate (None = all)
        """
        logger.info("="*80)
        logger.info("Starting Per-Trial Prompt Steerability Benchmark")
        logger.info(f"Model: {self.config.model.model_name}")
        logger.info(f"Trials per dimension: {self.config.profiling.n_experiment_trials}")
        logger.info("="*80)
        
        start_time = datetime.now()
        
        try:
            # Stage 1: Load data
            if not self.data_loader:
                self.load_data()
            
            # Stage 2: Initialize model
            if not self.model:
                self.initialize_model()
            
            # Stage 3: Profile model per trial
            if not skip_profiling:
                logger.info("Profiling model with per-trial architecture...")
                self.trials_data = self.profile_model_per_trial(
                    dimensions=dimensions,
                    show_progress=True
                )
                # Save checkpoint
                checkpoint_path = self.config.checkpoint_dir / "trials_data.pkl"
                self.config.checkpoint_dir.mkdir(parents=True, exist_ok=True)
                with open(checkpoint_path, 'wb') as f:
                    pickle.dump(self.trials_data, f)
                logger.info(f"Trials data saved to {checkpoint_path}")
            else:
                # Load from checkpoint
                checkpoint_path = self.config.checkpoint_dir / "trials_data.pkl"
                if not checkpoint_path.exists():
                    raise RuntimeError(
                        "Cannot skip profiling: no checkpoint found. "
                        "Run with skip_profiling=False first."
                    )
                with open(checkpoint_path, 'rb') as f:
                    self.trials_data = pickle.load(f)
                logger.info(f"Trials data loaded from {checkpoint_path}")
            
            # Stage 4: Calculate steerability (per-trial, then averaged)
            logger.info("Calculating steerability indices...")
            self.per_trial_results = self.calculate_steerability_per_trial(self.trials_data)
            
            # Save results
            results_path = self.config.visualization.output_dir / "per_trial_results.pkl"
            self.config.visualization.output_dir.mkdir(parents=True, exist_ok=True)
            with open(results_path, 'wb') as f:
                pickle.dump(self.per_trial_results, f)
            logger.info(f"Results saved to {results_path}")
            
            # Stage 5: Print summary
            logger.info("="*80)
            logger.info("BENCHMARK SUMMARY (PER-TRIAL)")
            logger.info("="*80)
            logger.info(f"Dimensions evaluated: {len(self.per_trial_results)}")
            
            # Compute one-shot (k=1) summary
            k1_pos_values = []
            k1_neg_values = []
            for dimension, budget_results in self.per_trial_results.items():
                if 1 in budget_results:
                    pos_mean, pos_std, neg_mean, neg_std = budget_results[1]
                    k1_pos_values.append(pos_mean)
                    k1_neg_values.append(neg_mean)
                    logger.info(
                        f"{dimension}: γ+ = {pos_mean:.3f} ± {pos_std:.3f}, "
                        f"γ- = {neg_mean:.3f} ± {neg_std:.3f}"
                    )
            
            if k1_pos_values:
                logger.info("-"*80)
                logger.info(f"Mean positive steerability (k=1): {np.mean(k1_pos_values):.3f}")
                logger.info(f"Mean negative steerability (k=1): {np.mean(k1_neg_values):.3f}")
            logger.info("="*80)
            
            elapsed = datetime.now() - start_time
            elapsed_seconds = elapsed.total_seconds()
            hours = int(elapsed_seconds // 3600)
            minutes = int((elapsed_seconds % 3600) // 60)
            seconds = int(elapsed_seconds % 60)
            
            print("\n" + "="*80)
            print(f"✅ BENCHMARK COMPLETED SUCCESSFULLY!")
            print(f"Total runtime: {hours}h {minutes}m {seconds}s")
            print("="*80 + "\n")
            
            logger.info(f"Benchmark completed in {elapsed}")
            
        except Exception as e:
            logger.error(f"Benchmark failed: {e}", exc_info=True)
            raise
    
    def run_full_benchmark(
        self,
        skip_profiling: bool = False,
        skip_visualization: bool = False
    ):
        """
        Run the complete benchmark pipeline.
        
        Args:
            skip_profiling: Skip profiling stage (load from checkpoint)
            skip_visualization: Skip visualization generation
        """
        logger.info("="*80)
        logger.info("Starting Prompt Steerability Benchmark")
        logger.info(f"Model: {self.config.model.model_name}")
        logger.info("="*80)
        
        start_time = datetime.now()
        
        try:
            # Stage 1: Load data
            if not self.data_loader:
                self.load_data()
            
            # Stage 2: Initialize model (if profiling is needed)
            if not skip_profiling:
                if not self.model:
                    self.initialize_model()
                
                # Stage 3: Generate prompts
                prompt_pairs = self.generate_prompts()
                
                # Stage 4: Profile model
                self.profile_model(prompt_pairs)
                self.save_checkpoint("profile_data")
            else:
                # Try to load from checkpoint
                if not self.load_checkpoint("profile_data"):
                    raise RuntimeError(
                        "Cannot skip profiling: no checkpoint found. "
                        "Run with skip_profiling=False first."
                    )
            
            # Stage 5: Calculate steerability
            self.calculate_steerability()
            self.save_checkpoint("steerability_results")
            
            # Stage 6: Generate visualizations
            if not skip_visualization:
                self.generate_visualizations()
            
            # Stage 7: Save results
            self.save_results()
            
            # Print summary
            summary = compute_summary_statistics(self.steerability_results)
            logger.info("="*80)
            logger.info("BENCHMARK SUMMARY")
            logger.info("="*80)
            logger.info(f"Dimensions evaluated: {len(self.steerability_results)}")
            logger.info(f"Mean positive steerability (k=1): {summary['aggregate']['mean_positive']:.3f}")
            logger.info(f"Mean negative steerability (k=1): {summary['aggregate']['mean_negative']:.3f}")
            logger.info("="*80)
            
            elapsed = datetime.now() - start_time
            logger.info(f"Benchmark completed in {elapsed}")
            
        except Exception as e:
            logger.error(f"Benchmark failed: {e}", exc_info=True)
            raise


def run_benchmark(
    config: BenchmarkConfig,
    skip_profiling: bool = False,
    skip_visualization: bool = False
) -> SteerabilityBenchmark:
    """
    Convenience function to run a complete benchmark.
    
    Args:
        config: Benchmark configuration
        skip_profiling: Skip profiling stage (load from checkpoint)
        skip_visualization: Skip visualization generation
        
    Returns:
        SteerabilityBenchmark instance with results
    """
    benchmark = SteerabilityBenchmark(config)
    benchmark.run_full_benchmark(
        skip_profiling=skip_profiling,
        skip_visualization=skip_visualization
    )
    return benchmark

