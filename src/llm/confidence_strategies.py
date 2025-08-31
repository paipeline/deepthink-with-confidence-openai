"""
Confidence calculation strategies for LLM reasoning.

This module provides different strategies for calculating and tracking confidence
scores during the reasoning process. Each strategy implements a different approach
to aggregating and analyzing confidence values.
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from dataclasses import dataclass, field


@dataclass
class ConfidenceMetrics:
    """Container for confidence metrics and statistics."""
    current_confidence: float
    min_confidence: float
    max_confidence: float
    mean_confidence: float
    variance: float
    trend: str  # 'increasing', 'decreasing', 'stable'
    history: List[float] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


class ConfidenceStrategy(ABC):
    """Abstract base class for confidence calculation strategies."""
    
    def __init__(self, initial_confidence: float = 1.0):
        """
        Initialize the confidence strategy.
        
        Args:
            initial_confidence: Starting confidence value (0-1)
        """
        self.initial_confidence = initial_confidence
        self.confidence_history: List[float] = []
        self.reset()
    
    def reset(self) -> None:
        """Reset the strategy to initial state."""
        self.confidence_history = [self.initial_confidence]
        self._reset_internal_state()
    
    @abstractmethod
    def _reset_internal_state(self) -> None:
        """Reset strategy-specific internal state."""
        pass
    
    @abstractmethod
    def update(self, new_confidence: float, **kwargs) -> float:
        """
        Update confidence based on new value and return updated confidence.
        
        Args:
            new_confidence: New confidence value to incorporate
            **kwargs: Additional strategy-specific parameters
            
        Returns:
            Updated confidence value
        """
        pass
    
    @abstractmethod
    def get_metrics(self) -> ConfidenceMetrics:
        """Get comprehensive confidence metrics."""
        pass
    
    def get_current_confidence(self) -> float:
        """Get the current confidence value."""
        return self.confidence_history[-1] if self.confidence_history else self.initial_confidence
    
    def get_history(self) -> List[float]:
        """Get the full confidence history."""
        return self.confidence_history.copy()
    
    def _calculate_trend(self, window_size: int = 3) -> str:
        """
        Calculate confidence trend over recent history.
        
        Args:
            window_size: Number of recent values to consider
            
        Returns:
            'increasing', 'decreasing', or 'stable'
        """
        if len(self.confidence_history) < window_size:
            return 'stable'
        
        recent = self.confidence_history[-window_size:]
        diffs = [recent[i+1] - recent[i] for i in range(len(recent)-1)]
        
        avg_diff = np.mean(diffs)
        if avg_diff > 0.01:  # Threshold for considering change significant
            return 'increasing'
        elif avg_diff < -0.01:
            return 'decreasing'
        else:
            return 'stable'


class DeepConfStrategy(ConfidenceStrategy):
    """
    DeepConf strategy - exponential decay with adaptive learning rate.
    
    This is the current implementation that uses exponential smoothing
    with an adaptive decay factor based on confidence differences.
    """
    
    def __init__(self, initial_confidence: float = 1.0, base_decay: float = 0.1):
        """
        Initialize DeepConf strategy.
        
        Args:
            initial_confidence: Starting confidence value
            base_decay: Base decay factor for exponential smoothing
        """
        super().__init__(initial_confidence)
        self.base_decay = base_decay
        self.current_confidence = initial_confidence
    
    def _reset_internal_state(self) -> None:
        """Reset DeepConf specific state."""
        self.current_confidence = self.initial_confidence
    
    def update(self, new_confidence: float, **kwargs) -> float:
        """
        Update confidence using exponential smoothing with adaptive decay.
        
        Args:
            new_confidence: New confidence value (0-1)
            
        Returns:
            Updated confidence value
        """
        # Adaptive decay based on confidence difference
        confidence_diff = abs(new_confidence - self.current_confidence)
        adaptive_decay = self.base_decay * (1 + confidence_diff)
        
        # Exponential smoothing
        self.current_confidence = (
            adaptive_decay * new_confidence + 
            (1 - adaptive_decay) * self.current_confidence
        )
        
        self.confidence_history.append(self.current_confidence)
        return self.current_confidence
    
    def get_metrics(self) -> ConfidenceMetrics:
        """Get comprehensive confidence metrics."""
        history = np.array(self.confidence_history)
        return ConfidenceMetrics(
            current_confidence=self.current_confidence,
            min_confidence=float(np.min(history)),
            max_confidence=float(np.max(history)),
            mean_confidence=float(np.mean(history)),
            variance=float(np.var(history)),
            trend=self._calculate_trend(),
            history=self.confidence_history.copy(),
            metadata={'strategy': 'deepconf', 'base_decay': self.base_decay}
        )


class MinConfidenceStrategy(ConfidenceStrategy):
    """
    Minimum confidence tracking strategy.
    
    This conservative strategy tracks the minimum confidence seen
    and uses it as a lower bound for risk assessment.
    """
    
    def __init__(self, initial_confidence: float = 1.0, recovery_rate: float = 0.05):
        """
        Initialize minimum confidence strategy.
        
        Args:
            initial_confidence: Starting confidence value
            recovery_rate: Rate at which confidence can recover from minimum
        """
        super().__init__(initial_confidence)
        self.recovery_rate = recovery_rate
        self.min_confidence = initial_confidence
        self.current_confidence = initial_confidence
    
    def _reset_internal_state(self) -> None:
        """Reset strategy specific state."""
        self.min_confidence = self.initial_confidence
        self.current_confidence = self.initial_confidence
    
    def update(self, new_confidence: float, **kwargs) -> float:
        """
        Update confidence tracking minimum with slow recovery.
        
        Args:
            new_confidence: New confidence value (0-1)
            
        Returns:
            Updated confidence value
        """
        # Update minimum
        self.min_confidence = min(self.min_confidence, new_confidence)
        
        # Allow slow recovery from minimum
        if new_confidence > self.min_confidence:
            recovery = self.recovery_rate * (new_confidence - self.min_confidence)
            self.current_confidence = self.min_confidence + recovery
        else:
            self.current_confidence = new_confidence
        
        self.confidence_history.append(self.current_confidence)
        return self.current_confidence
    
    def get_metrics(self) -> ConfidenceMetrics:
        """Get comprehensive confidence metrics."""
        history = np.array(self.confidence_history)
        return ConfidenceMetrics(
            current_confidence=self.current_confidence,
            min_confidence=self.min_confidence,
            max_confidence=float(np.max(history)),
            mean_confidence=float(np.mean(history)),
            variance=float(np.var(history)),
            trend=self._calculate_trend(),
            history=self.confidence_history.copy(),
            metadata={
                'strategy': 'min_confidence',
                'recovery_rate': self.recovery_rate,
                'tracked_minimum': self.min_confidence
            }
        )


class VarianceConfidenceStrategy(ConfidenceStrategy):
    """
    Variance-aware confidence strategy.
    
    This strategy considers the variance in confidence scores,
    penalizing high variability as it indicates uncertainty.
    """
    
    def __init__(self, initial_confidence: float = 1.0, 
                 variance_weight: float = 0.3,
                 window_size: int = 5):
        """
        Initialize variance confidence strategy.
        
        Args:
            initial_confidence: Starting confidence value
            variance_weight: Weight given to variance in calculation (0-1)
            window_size: Rolling window size for variance calculation
        """
        super().__init__(initial_confidence)
        self.variance_weight = variance_weight
        self.window_size = window_size
        self.current_confidence = initial_confidence
    
    def _reset_internal_state(self) -> None:
        """Reset strategy specific state."""
        self.current_confidence = self.initial_confidence
    
    def update(self, new_confidence: float, **kwargs) -> float:
        """
        Update confidence considering variance in recent history.
        
        Args:
            new_confidence: New confidence value (0-1)
            
        Returns:
            Updated confidence value
        """
        # Add new confidence to history first
        self.confidence_history.append(new_confidence)
        
        # Calculate variance over rolling window
        window = self.confidence_history[-self.window_size:]
        if len(window) > 1:
            variance = np.var(window)
            # Penalize high variance
            variance_penalty = self.variance_weight * variance
            self.current_confidence = new_confidence * (1 - variance_penalty)
        else:
            self.current_confidence = new_confidence
        
        # Update last value with adjusted confidence
        self.confidence_history[-1] = self.current_confidence
        
        return self.current_confidence
    
    def get_metrics(self) -> ConfidenceMetrics:
        """Get comprehensive confidence metrics."""
        history = np.array(self.confidence_history)
        current_variance = float(np.var(history[-self.window_size:]) 
                               if len(history) >= self.window_size else 0)
        
        return ConfidenceMetrics(
            current_confidence=self.current_confidence,
            min_confidence=float(np.min(history)),
            max_confidence=float(np.max(history)),
            mean_confidence=float(np.mean(history)),
            variance=current_variance,
            trend=self._calculate_trend(),
            history=self.confidence_history.copy(),
            metadata={
                'strategy': 'variance',
                'variance_weight': self.variance_weight,
                'window_size': self.window_size,
                'rolling_variance': current_variance
            }
        )


class TrendConfidenceStrategy(ConfidenceStrategy):
    """
    Trend-based confidence strategy.
    
    This strategy analyzes confidence trends and adjusts values
    based on momentum and direction of confidence changes.
    """
    
    def __init__(self, initial_confidence: float = 1.0,
                 momentum_weight: float = 0.2,
                 trend_window: int = 5):
        """
        Initialize trend confidence strategy.
        
        Args:
            initial_confidence: Starting confidence value
            momentum_weight: Weight given to trend momentum (0-1)
            trend_window: Window size for trend calculation
        """
        super().__init__(initial_confidence)
        self.momentum_weight = momentum_weight
        self.trend_window = trend_window
        self.current_confidence = initial_confidence
    
    def _reset_internal_state(self) -> None:
        """Reset strategy specific state."""
        self.current_confidence = self.initial_confidence
    
    def _calculate_momentum(self) -> float:
        """Calculate confidence momentum (rate of change)."""
        if len(self.confidence_history) < 2:
            return 0.0
        
        window = self.confidence_history[-self.trend_window:]
        if len(window) < 2:
            return 0.0
        
        # Linear regression slope as momentum
        x = np.arange(len(window))
        slope, _ = np.polyfit(x, window, 1)
        
        return float(slope)
    
    def update(self, new_confidence: float, **kwargs) -> float:
        """
        Update confidence considering trend momentum.
        
        Args:
            new_confidence: New confidence value (0-1)
            
        Returns:
            Updated confidence value
        """
        # Calculate momentum before adding new value
        momentum = self._calculate_momentum()
        
        # Adjust new confidence based on momentum
        momentum_adjustment = self.momentum_weight * momentum
        adjusted_confidence = new_confidence + momentum_adjustment
        
        # Ensure confidence stays in valid range
        self.current_confidence = max(0.0, min(1.0, adjusted_confidence))
        
        self.confidence_history.append(self.current_confidence)
        return self.current_confidence
    
    def get_metrics(self) -> ConfidenceMetrics:
        """Get comprehensive confidence metrics."""
        history = np.array(self.confidence_history)
        momentum = self._calculate_momentum()
        
        return ConfidenceMetrics(
            current_confidence=self.current_confidence,
            min_confidence=float(np.min(history)),
            max_confidence=float(np.max(history)),
            mean_confidence=float(np.mean(history)),
            variance=float(np.var(history)),
            trend=self._calculate_trend(),
            history=self.confidence_history.copy(),
            metadata={
                'strategy': 'trend',
                'momentum_weight': self.momentum_weight,
                'trend_window': self.trend_window,
                'current_momentum': momentum
            }
        )


class HybridConfidenceStrategy(ConfidenceStrategy):
    """
    Hybrid strategy that combines multiple strategies with weights.
    
    This allows for sophisticated confidence tracking by leveraging
    the strengths of different approaches.
    """
    
    def __init__(self, strategies: Dict[str, Tuple[ConfidenceStrategy, float]],
                 initial_confidence: float = 1.0):
        """
        Initialize hybrid strategy.
        
        Args:
            strategies: Dict mapping strategy names to (strategy, weight) tuples
            initial_confidence: Starting confidence value
        """
        self.strategies = strategies
        self.current_confidence = initial_confidence
        
        # Normalize weights
        total_weight = sum(weight for _, weight in strategies.values())
        self.weights = {name: weight/total_weight 
                       for name, (_, weight) in strategies.items()}
        
        # Call parent init after setting up strategies
        super().__init__(initial_confidence)
    
    def _reset_internal_state(self) -> None:
        """Reset all sub-strategies."""
        self.current_confidence = self.initial_confidence
        for strategy, _ in self.strategies.values():
            strategy.reset()
    
    def update(self, new_confidence: float, **kwargs) -> float:
        """
        Update confidence using weighted combination of strategies.
        
        Args:
            new_confidence: New confidence value (0-1)
            
        Returns:
            Updated confidence value
        """
        weighted_sum = 0.0
        
        # Update each strategy and combine results
        for name, (strategy, _) in self.strategies.items():
            strategy_confidence = strategy.update(new_confidence, **kwargs)
            weighted_sum += self.weights[name] * strategy_confidence
        
        self.current_confidence = weighted_sum
        self.confidence_history.append(self.current_confidence)
        
        return self.current_confidence
    
    def get_metrics(self) -> ConfidenceMetrics:
        """Get comprehensive confidence metrics combining all strategies."""
        history = np.array(self.confidence_history)
        
        # Collect metrics from all strategies
        strategy_metrics = {}
        for name, (strategy, _) in self.strategies.items():
            strategy_metrics[name] = {
                'confidence': strategy.get_current_confidence(),
                'weight': self.weights[name]
            }
        
        return ConfidenceMetrics(
            current_confidence=self.current_confidence,
            min_confidence=float(np.min(history)),
            max_confidence=float(np.max(history)),
            mean_confidence=float(np.mean(history)),
            variance=float(np.var(history)),
            trend=self._calculate_trend(),
            history=self.confidence_history.copy(),
            metadata={
                'strategy': 'hybrid',
                'sub_strategies': strategy_metrics,
                'weights': self.weights
            }
        )


# Factory function for creating strategies
def create_confidence_strategy(strategy_type: str, **kwargs) -> ConfidenceStrategy:
    """
    Factory function to create confidence strategies.
    
    Args:
        strategy_type: Type of strategy to create
        **kwargs: Strategy-specific parameters
        
    Returns:
        Configured confidence strategy
        
    Raises:
        ValueError: If strategy type is unknown
    """
    strategies = {
        'deepconf': DeepConfStrategy,
        'min': MinConfidenceStrategy,
        'variance': VarianceConfidenceStrategy,
        'trend': TrendConfidenceStrategy,
        'hybrid': HybridConfidenceStrategy
    }
    
    if strategy_type not in strategies:
        raise ValueError(f"Unknown strategy type: {strategy_type}. "
                        f"Available: {list(strategies.keys())}")
    
    return strategies[strategy_type](**kwargs)