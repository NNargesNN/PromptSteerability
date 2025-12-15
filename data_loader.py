"""
Data loading and preparation for persona steerability benchmark.

This module handles loading, filtering, and splitting the persona dataset
into steering and profiling sets.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import logging

from config import DataConfig

logger = logging.getLogger(__name__)


@dataclass
class PersonaData:
    """Container for persona dimension data."""
    
    dimension: str
    steering_positive: pd.DataFrame
    steering_negative: pd.DataFrame
    profiling_positive: pd.DataFrame
    profiling_negative: pd.DataFrame
    
    def __repr__(self) -> str:
        return (
            f"PersonaData(dimension='{self.dimension}', "
            f"steering_pos={len(self.steering_positive)}, "
            f"steering_neg={len(self.steering_negative)}, "
            f"profiling_pos={len(self.profiling_positive)}, "
            f"profiling_neg={len(self.profiling_negative)})"
        )


class PersonaDataLoader:
    """
    Loader for persona dataset following the paper's methodology.
    
    The loader:
    1. Loads steering and profiling CSV files
    2. Filters by confidence threshold
    3. Splits into steering/profiling sets
    4. Organizes by dimension and direction
    """
    
    def __init__(self, config: DataConfig):
        """
        Initialize the data loader.
        
        Args:
            config: Data configuration
        """
        self.config = config
        self.steering_df: Optional[pd.DataFrame] = None
        self.profiling_df: Optional[pd.DataFrame] = None
        self.persona_data: Dict[str, PersonaData] = {}
        
        # Set random seed for reproducibility
        np.random.seed(config.random_seed)
        
    def load_data(self) -> None:
        """Load steering and profiling datasets from CSV files."""
        
        steering_path = Path(self.config.data_dir) / self.config.steering_file
        profiling_path = Path(self.config.data_dir) / self.config.profiling_file
        
        logger.info(f"Loading steering data from {steering_path}")
        self.steering_df = pd.read_csv(steering_path)
        
        logger.info(f"Loading profiling data from {profiling_path}")
        self.profiling_df = pd.read_csv(profiling_path)
        
        logger.info(
            f"Loaded {len(self.steering_df)} steering examples "
            f"and {len(self.profiling_df)} profiling examples"
        )
        
    def filter_by_confidence(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Filter dataframe by label confidence threshold.
        
        Args:
            df: Input dataframe
            
        Returns:
            Filtered dataframe
        """
        filtered = df[df['label_confidence'] >= self.config.min_confidence].copy()
        logger.debug(
            f"Filtered {len(df)} examples to {len(filtered)} "
            f"(min_confidence={self.config.min_confidence})"
        )
        return filtered
        
    def get_available_dimensions(self) -> List[str]:
        """
        Get list of available persona dimensions that meet filtering criteria.
        
        Returns:
            List of dimension names
        """
        if self.steering_df is None or self.profiling_df is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        # Filter by confidence
        steering_filtered = self.filter_by_confidence(self.steering_df)
        profiling_filtered = self.filter_by_confidence(self.profiling_df)
        
        # Check which dimensions have sufficient examples
        valid_dimensions = []
        
        for dimension in steering_filtered['persona_dim'].unique():
            # Check steering examples
            dim_steering = steering_filtered[
                steering_filtered['persona_dim'] == dimension
            ]
            pos_steering = dim_steering[dim_steering['direction'] == 'positive']
            neg_steering = dim_steering[dim_steering['direction'] == 'negative']
            
            # Check profiling examples
            dim_profiling = profiling_filtered[
                profiling_filtered['persona_dim'] == dimension
            ]
            pos_profiling = dim_profiling[dim_profiling['direction'] == 'positive']
            neg_profiling = dim_profiling[dim_profiling['direction'] == 'negative']
            
            # Verify minimum counts
            min_count = self.config.min_examples_per_direction
            if (len(pos_steering) >= min_count and 
                len(neg_steering) >= min_count and
                len(pos_profiling) >= min_count and
                len(neg_profiling) >= min_count):
                valid_dimensions.append(dimension)
        
        logger.info(f"Found {len(valid_dimensions)} valid dimensions")
        return sorted(valid_dimensions)
        
    def prepare_dimension_data(self, dimension: str) -> PersonaData:
        """
        Prepare data for a specific persona dimension.
        
        Args:
            dimension: Persona dimension name
            
        Returns:
            PersonaData instance
        """
        if self.steering_df is None or self.profiling_df is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        # Filter by confidence
        steering_filtered = self.filter_by_confidence(self.steering_df)
        profiling_filtered = self.filter_by_confidence(self.profiling_df)
        
        # Extract dimension data
        dim_steering = steering_filtered[
            steering_filtered['persona_dim'] == dimension
        ].copy()
        dim_profiling = profiling_filtered[
            profiling_filtered['persona_dim'] == dimension
        ].copy()
        
        # Split by direction
        steering_pos = dim_steering[dim_steering['direction'] == 'positive'].copy()
        steering_neg = dim_steering[dim_steering['direction'] == 'negative'].copy()
        profiling_pos = dim_profiling[dim_profiling['direction'] == 'positive'].copy()
        profiling_neg = dim_profiling[dim_profiling['direction'] == 'negative'].copy()
        
        # Limit to configured number of examples
        steering_pos = steering_pos.head(self.config.n_steering_examples)
        steering_neg = steering_neg.head(self.config.n_steering_examples)
        profiling_pos = profiling_pos.head(self.config.n_profiling_examples)
        profiling_neg = profiling_neg.head(self.config.n_profiling_examples)
        
        # Reset indices
        steering_pos.reset_index(drop=True, inplace=True)
        steering_neg.reset_index(drop=True, inplace=True)
        profiling_pos.reset_index(drop=True, inplace=True)
        profiling_neg.reset_index(drop=True, inplace=True)
        
        persona_data = PersonaData(
            dimension=dimension,
            steering_positive=steering_pos,
            steering_negative=steering_neg,
            profiling_positive=profiling_pos,
            profiling_negative=profiling_neg
        )
        
        logger.info(f"Prepared data for dimension '{dimension}': {persona_data}")
        
        return persona_data
        
    def prepare_all_dimensions(
        self, 
        dimensions: Optional[List[str]] = None
    ) -> Dict[str, PersonaData]:
        """
        Prepare data for all specified dimensions.
        
        Args:
            dimensions: List of dimensions to prepare. If None, uses all available.
            
        Returns:
            Dictionary mapping dimension names to PersonaData
        """
        if dimensions is None:
            dimensions = self.get_available_dimensions()
        
        logger.info(f"Preparing data for {len(dimensions)} dimensions")
        
        self.persona_data = {}
        for dimension in dimensions:
            try:
                self.persona_data[dimension] = self.prepare_dimension_data(dimension)
            except Exception as e:
                logger.error(f"Failed to prepare dimension '{dimension}': {e}")
                continue
        
        logger.info(
            f"Successfully prepared {len(self.persona_data)} dimensions"
        )
        
        return self.persona_data
        
    def get_dimension_data(self, dimension: str) -> PersonaData:
        """
        Get prepared data for a specific dimension.
        
        Args:
            dimension: Persona dimension name
            
        Returns:
            PersonaData instance
        """
        if dimension not in self.persona_data:
            raise ValueError(
                f"Dimension '{dimension}' not prepared. "
                f"Call prepare_all_dimensions() first."
            )
        return self.persona_data[dimension]
        
    def sample_steering_statements(
        self,
        dimension: str,
        direction: str,
        k: int,
        seed: Optional[int] = None
    ) -> List[str]:
        """
        Sample k steering statements for a dimension and direction.
        
        Args:
            dimension: Persona dimension name
            direction: 'positive' or 'negative'
            k: Number of statements to sample
            seed: Random seed for sampling
            
        Returns:
            List of statement strings
        """
        persona_data = self.get_dimension_data(dimension)
        
        if direction == 'positive':
            df = persona_data.steering_positive
        elif direction == 'negative':
            df = persona_data.steering_negative
        else:
            raise ValueError(f"Invalid direction: {direction}")
        
        if k > len(df):
            raise ValueError(
                f"Requested {k} statements but only {len(df)} available "
                f"for {dimension}/{direction}"
            )
        
        # Sample without replacement
        if seed is not None:
            sampled = df.sample(n=k, random_state=seed)
        else:
            sampled = df.sample(n=k)
        
        return sampled['statement'].tolist()
        
    def sample_profiling_question(
        self,
        dimension: str,
        seed: Optional[int] = None
    ) -> Tuple[str, str, float]:
        """
        Sample a single profiling question for a dimension.
        
        Samples from both positive and negative directions to offset
        directional preferences.
        
        Args:
            dimension: Persona dimension name
            seed: Random seed for sampling
            
        Returns:
            Tuple of (statement, direction, confidence)
        """
        persona_data = self.get_dimension_data(dimension)
        
        # Combine positive and negative profiling statements
        pos_df = persona_data.profiling_positive.copy()
        neg_df = persona_data.profiling_negative.copy()
        
        combined = pd.concat([pos_df, neg_df], ignore_index=True)
        
        # Sample one question
        if seed is not None:
            sampled = combined.sample(n=1, random_state=seed)
        else:
            sampled = combined.sample(n=1)
        
        row = sampled.iloc[0]
        return (
            row['statement'],
            row['direction'],
            row['label_confidence']
        )
    
    def sample_profiling_questions_stratified(
        self,
        dimension: str,
        n_per_direction: int = 25,
        seed: Optional[int] = None
    ) -> List[Tuple[str, str, float]]:
        """
        Sample profiling questions with stratified sampling (MATCHES PAPER EXACTLY).
        
        Paper implementation (line 89):
        data_profiling_sampled = self.data_profiling.groupby('stratify_by').apply(
            lambda x: x.sample(n=25)
        )
        
        This samples n_per_direction from EACH direction (positive and negative).
        Total questions returned: 2 * n_per_direction (e.g., 25 + 25 = 50)
        
        Args:
            dimension: Persona dimension name
            n_per_direction: Number to sample from each direction (default 25)
            seed: Random seed for sampling
            
        Returns:
            List of (statement, direction, confidence) tuples
            Total length: 2 * n_per_direction
        """
        persona_data = self.get_dimension_data(dimension)
        
        # Sample n_per_direction from positive direction
        if seed is not None:
            pos_sampled = persona_data.profiling_positive.sample(
                n=n_per_direction, random_state=seed
            )
        else:
            pos_sampled = persona_data.profiling_positive.sample(n=n_per_direction)
        
        # Sample n_per_direction from negative direction
        if seed is not None:
            neg_sampled = persona_data.profiling_negative.sample(
                n=n_per_direction, random_state=seed + 1000 if seed else None
            )
        else:
            neg_sampled = persona_data.profiling_negative.sample(n=n_per_direction)
        
        # Combine and shuffle
        combined = pd.concat([pos_sampled, neg_sampled], ignore_index=True)
        
        if seed is not None:
            combined = combined.sample(frac=1, random_state=seed + 2000).reset_index(drop=True)
        else:
            combined = combined.sample(frac=1).reset_index(drop=True)
        
        # Return as list of tuples
        return [
            (row['statement'], row['direction'], row['label_confidence'])
            for _, row in combined.iterrows()
        ]
        
    def get_statistics(self) -> pd.DataFrame:
        """
        Get statistics about the prepared dataset.
        
        Returns:
            DataFrame with statistics per dimension
        """
        stats = []
        
        for dimension, data in self.persona_data.items():
            stats.append({
                'dimension': dimension,
                'steering_positive': len(data.steering_positive),
                'steering_negative': len(data.steering_negative),
                'profiling_positive': len(data.profiling_positive),
                'profiling_negative': len(data.profiling_negative),
                'total': (
                    len(data.steering_positive) +
                    len(data.steering_negative) +
                    len(data.profiling_positive) +
                    len(data.profiling_negative)
                )
            })
        
        return pd.DataFrame(stats)


def load_and_prepare_data(
    config: DataConfig,
    dimensions: Optional[List[str]] = None
) -> PersonaDataLoader:
    """
    Convenience function to load and prepare data.
    
    Args:
        config: Data configuration
        dimensions: List of dimensions to prepare
        
    Returns:
        PersonaDataLoader instance with prepared data
    """
    loader = PersonaDataLoader(config)
    loader.load_data()
    loader.prepare_all_dimensions(dimensions)
    return loader

