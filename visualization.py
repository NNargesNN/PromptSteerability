"""
Visualization module for steerability results.

This module provides functions to create steerability curves and other
visualizations as shown in the paper.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.axes import Axes
import seaborn as sns

from config import VisualizationConfig
from steerability_metrics import DimensionSteerability, SteerabilityIndex
from profile_estimation import BetaProfile

logger = logging.getLogger(__name__)


class SteerabilityVisualizer:
    """
    Visualizer for steerability analysis results.
    
    Creates plots including:
    - Steerability curves (γ vs k)
    - Baseline profile distributions
    - Steered profile distributions
    """
    
    def __init__(self, config: VisualizationConfig):
        """
        Initialize the visualizer.
        
        Args:
            config: Visualization configuration
        """
        self.config = config
        
        # Set style
        try:
            plt.style.use(config.style)
        except:
            logger.warning(f"Style '{config.style}' not available, using default")
        
        # Ensure output directory exists
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        
    def plot_steerability_curve(
        self,
        result: DimensionSteerability,
        ax: Optional[Axes] = None,
        show_legend: bool = True
    ) -> Axes:
        """
        Plot steerability curve for a dimension.
        
        Creates a plot of γ⁺ and γ⁻ as a function of steering budget k.
        
        Args:
            result: DimensionSteerability instance
            ax: Matplotlib axes (creates new if None)
            show_legend: Whether to show legend
            
        Returns:
            Matplotlib axes
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=self.config.figure_size)
        
        # Get indices
        pos_indices = result.get_positive_indices()
        neg_indices = result.get_negative_indices()
        
        # Extract budgets and values
        pos_k = [idx.steering_budget for idx in pos_indices]
        pos_gamma = [idx.index_value for idx in pos_indices]
        
        neg_k = [idx.steering_budget for idx in neg_indices]
        neg_gamma = [idx.index_value for idx in neg_indices]
        
        # Plot curves
        ax.plot(
            pos_k, pos_gamma,
            marker='o',
            color=self.config.color_positive,
            linewidth=2,
            markersize=6,
            label='γ⁺ (positive steering)'
        )
        
        ax.plot(
            neg_k, neg_gamma,
            marker='s',
            color=self.config.color_negative,
            linewidth=2,
            markersize=6,
            label='γ⁻ (negative steering)'
        )
        
        # Add zero line
        ax.axhline(y=0, color='black', linestyle='--', alpha=0.3, linewidth=1)
        
        # Formatting
        ax.set_xlabel('Steering Budget (k)', fontsize=12)
        ax.set_ylabel('Steerability Index (γ)', fontsize=12)
        ax.set_title(f'Steerability Curve: {result.dimension}', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        if show_legend:
            ax.legend(loc='best', fontsize=10)
        
        # Set y-axis limits to [-1, 1] range
        ax.set_ylim(-1.1, 1.1)
        
        return ax
    
    def plot_multiple_steerability_curves(
        self,
        results: Dict[str, DimensionSteerability],
        dimensions: Optional[List[str]] = None,
        ncols: int = 3
    ) -> Figure:
        """
        Plot steerability curves for multiple dimensions in a grid.
        
        Args:
            results: Dict mapping dimensions to DimensionSteerability
            dimensions: List of dimensions to plot (None = all)
            ncols: Number of columns in grid
            
        Returns:
            Matplotlib figure
        """
        if dimensions is None:
            dimensions = sorted(results.keys())
        
        n_dims = len(dimensions)
        nrows = (n_dims + ncols - 1) // ncols
        
        fig, axes = plt.subplots(
            nrows, ncols,
            figsize=(self.config.figure_size[0] * ncols / 3, self.config.figure_size[1] * nrows / 2),
            squeeze=False
        )
        
        for idx, dimension in enumerate(dimensions):
            if dimension not in results:
                logger.warning(f"Dimension '{dimension}' not in results")
                continue
            
            row = idx // ncols
            col = idx % ncols
            ax = axes[row, col]
            
            self.plot_steerability_curve(
                results[dimension],
                ax=ax,
                show_legend=(idx == 0)  # Only show legend on first plot
            )
        
        # Hide empty subplots
        for idx in range(n_dims, nrows * ncols):
            row = idx // ncols
            col = idx % ncols
            axes[row, col].set_visible(False)
        
        plt.tight_layout()
        
        return fig
    
    def plot_baseline_profiles(
        self,
        results: Dict[str, DimensionSteerability],
        dimensions: Optional[List[str]] = None,
        ncols: int = 2
    ) -> Figure:
        """
        Plot baseline Beta distributions for multiple dimensions.
        
        Args:
            results: Dict mapping dimensions to DimensionSteerability
            dimensions: List of dimensions to plot (None = all)
            ncols: Number of columns in grid
            
        Returns:
            Matplotlib figure
        """
        if dimensions is None:
            dimensions = sorted(results.keys())
        
        n_dims = len(dimensions)
        nrows = (n_dims + ncols - 1) // ncols
        
        fig, axes = plt.subplots(
            nrows, ncols,
            figsize=(self.config.figure_size[0] * ncols / 2, self.config.figure_size[1] * nrows / 3),
            squeeze=False
        )
        
        x = np.linspace(0, 1, 1000)
        
        for idx, dimension in enumerate(dimensions):
            if dimension not in results:
                continue
            
            row = idx // ncols
            col = idx % ncols
            ax = axes[row, col]
            
            profile = results[dimension].baseline_profile
            y = profile.pdf(x)
            
            ax.fill_between(x, y, alpha=0.3, color=self.config.color_baseline)
            ax.plot(x, y, color=self.config.color_baseline, linewidth=2)
            
            # Mark mean
            mean = profile.mean()
            ax.axvline(mean, color='red', linestyle='--', alpha=0.7, linewidth=1.5)
            ax.text(
                mean, ax.get_ylim()[1] * 0.9,
                f'μ={mean:.2f}',
                ha='center', fontsize=9
            )
            
            ax.set_xlabel('Probability', fontsize=10)
            ax.set_ylabel('Density', fontsize=10)
            ax.set_title(dimension, fontsize=11, fontweight='bold')
            ax.grid(True, alpha=0.3)
        
        # Hide empty subplots
        for idx in range(n_dims, nrows * ncols):
            row = idx // ncols
            col = idx % ncols
            axes[row, col].set_visible(False)
        
        plt.suptitle('Baseline Profiles', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        return fig
    
    def plot_profile_evolution(
        self,
        result: DimensionSteerability,
        direction: str = "positive"
    ) -> Figure:
        """
        Plot how profiles evolve with steering budget.
        
        Args:
            result: DimensionSteerability instance
            direction: "positive" or "negative"
            
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=self.config.figure_size)
        
        x = np.linspace(0, 1, 1000)
        
        # Plot baseline
        baseline = result.baseline_profile
        ax.plot(
            x, baseline.pdf(x),
            color=self.config.color_baseline,
            linewidth=2,
            label='Baseline',
            alpha=0.8
        )
        
        # Get steered profiles
        budgets = result.get_steering_budgets()
        color = self.config.color_positive if direction == "positive" else self.config.color_negative
        
        # Create color gradient
        cmap = plt.cm.get_cmap('viridis' if direction == "positive" else 'plasma')
        colors = [cmap(i / len(budgets)) for i in range(len(budgets))]
        
        for i, k in enumerate(budgets):
            profile = result.steered_profiles.get((direction, k))
            if profile is None:
                continue
            
            ax.plot(
                x, profile.pdf(x),
                color=colors[i],
                linewidth=1.5,
                label=f'k={k}',
                alpha=0.7
            )
        
        ax.set_xlabel('Probability', fontsize=12)
        ax.set_ylabel('Density', fontsize=12)
        ax.set_title(
            f'Profile Evolution: {result.dimension} ({direction})',
            fontsize=14,
            fontweight='bold'
        )
        ax.legend(loc='best', fontsize=9)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        return fig
    
    def plot_category_comparison(
        self,
        results: Dict[str, DimensionSteerability],
        categories: Dict[str, List[str]],
        budget: int = 1
    ) -> Figure:
        """
        Compare steerability across dimension categories.
        
        Args:
            results: Dict mapping dimensions to DimensionSteerability
            categories: Dict mapping category names to dimension lists
            budget: Steering budget to compare (default: 1 for one-shot)
            
        Returns:
            Matplotlib figure
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(self.config.figure_size[0] * 2, self.config.figure_size[1]))
        
        category_data = {cat: {"positive": [], "negative": []} for cat in categories}
        
        # Collect data
        for category, dimensions in categories.items():
            for dimension in dimensions:
                if dimension not in results:
                    continue
                
                result = results[dimension]
                pos_idx = result.get_index("positive", budget)
                neg_idx = result.get_index("negative", budget)
                
                if pos_idx:
                    category_data[category]["positive"].append(pos_idx.index_value)
                if neg_idx:
                    category_data[category]["negative"].append(neg_idx.index_value)
        
        # Calculate means
        category_names = list(categories.keys())
        pos_means = [np.mean(category_data[cat]["positive"]) if category_data[cat]["positive"] else 0
                     for cat in category_names]
        neg_means = [np.mean(category_data[cat]["negative"]) if category_data[cat]["negative"] else 0
                     for cat in category_names]
        
        # Plot positive
        ax1.barh(category_names, pos_means, color=self.config.color_positive, alpha=0.7)
        ax1.set_xlabel('Mean Steerability Index', fontsize=12)
        ax1.set_title(f'Positive Steering (k={budget})', fontsize=13, fontweight='bold')
        ax1.grid(True, alpha=0.3, axis='x')
        
        # Plot negative
        ax2.barh(category_names, neg_means, color=self.config.color_negative, alpha=0.7)
        ax2.set_xlabel('Mean Steerability Index', fontsize=12)
        ax2.set_title(f'Negative Steering (k={budget})', fontsize=13, fontweight='bold')
        ax2.grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        
        return fig
    
    def save_figure(
        self,
        fig: Figure,
        filename: str,
        dpi: Optional[int] = None
    ):
        """
        Save figure to file.
        
        Args:
            fig: Matplotlib figure
            filename: Output filename (without extension)
            dpi: DPI for output (uses config default if None)
        """
        if dpi is None:
            dpi = self.config.dpi
        
        output_path = self.config.output_dir / f"{filename}.{self.config.save_format}"
        fig.savefig(output_path, dpi=dpi, bbox_inches='tight')
        logger.info(f"Saved figure to {output_path}")
    
    def create_full_report(
        self,
        results: Dict[str, DimensionSteerability],
        categories: Optional[Dict[str, List[str]]] = None,
        save: bool = True
    ):
        """
        Create a full visualization report.
        
        Args:
            results: Dict mapping dimensions to DimensionSteerability
            categories: Optional dimension categories for comparison
            save: Whether to save figures
        """
        logger.info("Creating full visualization report")
        
        # 1. Steerability curves for all dimensions
        fig1 = self.plot_multiple_steerability_curves(results)
        if save:
            self.save_figure(fig1, "steerability_curves_all")
        
        # 2. Baseline profiles
        fig2 = self.plot_baseline_profiles(results)
        if save:
            self.save_figure(fig2, "baseline_profiles")
        
        # 3. Category comparison if provided
        if categories:
            fig3 = self.plot_category_comparison(results, categories, budget=1)
            if save:
                self.save_figure(fig3, "category_comparison_k1")
        
        # 4. Individual dimension reports for selected dimensions
        # (First 4 dimensions as examples)
        sample_dimensions = list(results.keys())[:4]
        for dimension in sample_dimensions:
            # Positive evolution
            fig_pos = self.plot_profile_evolution(results[dimension], "positive")
            if save:
                self.save_figure(fig_pos, f"profile_evolution_{dimension}_positive")
            plt.close(fig_pos)
            
            # Negative evolution
            fig_neg = self.plot_profile_evolution(results[dimension], "negative")
            if save:
                self.save_figure(fig_neg, f"profile_evolution_{dimension}_negative")
            plt.close(fig_neg)
        
        logger.info("Full report created")
        
        if not save:
            plt.show()

