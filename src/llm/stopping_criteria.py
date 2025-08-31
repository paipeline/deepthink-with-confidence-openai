"""
Stopping criteria implementations for early stopping in LLM generation.

This module provides various stopping criteria that can be used to determine when
to stop token generation based on confidence scores. All criteria are designed to
be compatible with the existing ConfidenceTracker system.
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Union
from dataclasses import dataclass, field
from collections import deque
import numpy as np
import statistics


@dataclass
class StoppingDecision:
    """Container for stopping decision and associated metadata."""
    should_stop: bool
    reason: str
    confidence: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class StoppingCriterion(ABC):
    """Abstract base class for stopping criteria."""
    
    def __init__(self, name: str):
        """
        Initialize the stopping criterion.
        
        Args:
            name: Human-readable name for this criterion
        """
        self.name = name
        # Don't call reset here - let subclasses initialize first
    
    def reset(self) -> None:
        """Reset the criterion to initial state."""
        self._reset_internal_state()
    
    @abstractmethod
    def _reset_internal_state(self) -> None:
        """Reset criterion-specific internal state."""
        pass
    
    @abstractmethod
    def should_stop(self, confidence_score: float, token_count: int) -> StoppingDecision:
        """
        Determine whether to stop generation based on confidence score.
        
        Args:
            confidence_score: Current confidence score
            token_count: Current token count
            
        Returns:
            StoppingDecision with decision and metadata
        """
        pass
    
    def update(self, confidence_score: float, token_count: int) -> StoppingDecision:
        """
        Update criterion state and return stopping decision.
        
        Args:
            confidence_score: Current confidence score
            token_count: Current token count
            
        Returns:
            StoppingDecision with decision and metadata
        """
        return self.should_stop(confidence_score, token_count)


class ThresholdStopping(StoppingCriterion):
    """
    Threshold-based stopping criterion (current implementation).
    
    Stops when confidence drops below a specified threshold, with optional
    warmup period and windowing.
    """
    
    def __init__(self, 
                 threshold: float = 17.0,
                 window_size: int = 2048,
                 warmup_tokens: int = 10,
                 name: str = "threshold"):
        """
        Initialize threshold stopping criterion.
        
        Args:
            threshold: Confidence threshold below which to stop
            window_size: Size of sliding window for averaging
            warmup_tokens: Number of tokens before stopping is enabled
            name: Name for this criterion
        """
        super().__init__(name)
        self.threshold = threshold
        self.window_size = window_size
        self.warmup_tokens = warmup_tokens
        self.confidence_window = deque(maxlen=window_size)
        self.confidence_sum = 0.0
        self.token_count = 0
        self.reset()  # Initialize state after attributes are set
    
    def _reset_internal_state(self) -> None:
        """Reset threshold stopping state."""
        self.confidence_window.clear()
        self.confidence_sum = 0.0
        self.token_count = 0
    
    def should_stop(self, confidence_score: float, token_count: int) -> StoppingDecision:
        """Check if should stop based on threshold."""
        # Update internal state
        self.token_count = token_count
        
        # Handle window updates
        if len(self.confidence_window) >= self.window_size:
            self.confidence_sum -= self.confidence_window[0]
        
        self.confidence_window.append(confidence_score)
        self.confidence_sum += confidence_score
        
        # Check warmup period
        if self.token_count < self.warmup_tokens:
            return StoppingDecision(
                should_stop=False,
                reason=f"warmup_period",
                confidence=confidence_score,
                metadata={
                    "tokens_until_warmup": self.warmup_tokens - self.token_count,
                    "warmup_tokens": self.warmup_tokens
                }
            )
        
        # Check if window is full enough for reliable decision
        if len(self.confidence_window) < min(self.window_size, 10):
            return StoppingDecision(
                should_stop=False,
                reason="insufficient_window",
                confidence=confidence_score,
                metadata={
                    "window_size": len(self.confidence_window),
                    "required_size": min(self.window_size, 10)
                }
            )
        
        # Calculate average confidence
        avg_confidence = self.confidence_sum / len(self.confidence_window)
        should_stop = avg_confidence < self.threshold
        
        return StoppingDecision(
            should_stop=should_stop,
            reason="low_confidence" if should_stop else "continuing",
            confidence=avg_confidence,
            metadata={
                "threshold": self.threshold,
                "current_confidence": confidence_score,
                "average_confidence": avg_confidence,
                "window_size": len(self.confidence_window)
            }
        )


class ConsecutiveLowStopping(StoppingCriterion):
    """
    Stops after N consecutive tokens with low confidence.
    
    This criterion is useful for catching sustained drops in confidence
    rather than temporary fluctuations.
    """
    
    def __init__(self,
                 threshold: float = 15.0,
                 consecutive_count: int = 5,
                 warmup_tokens: int = 10,
                 name: str = "consecutive_low"):
        """
        Initialize consecutive low stopping criterion.
        
        Args:
            threshold: Confidence threshold below which tokens are considered "low"
            consecutive_count: Number of consecutive low tokens required to stop
            warmup_tokens: Number of tokens before stopping is enabled
            name: Name for this criterion
        """
        super().__init__(name)
        self.threshold = threshold
        self.consecutive_count = consecutive_count
        self.warmup_tokens = warmup_tokens
        self.low_count = 0
        self.token_count = 0
        self.confidence_history = []
        self.reset()  # Initialize state after attributes are set
    
    def _reset_internal_state(self) -> None:
        """Reset consecutive low stopping state."""
        self.low_count = 0
        self.token_count = 0
        self.confidence_history = []
    
    def should_stop(self, confidence_score: float, token_count: int) -> StoppingDecision:
        """Check if should stop based on consecutive low confidence tokens."""
        self.token_count = token_count
        self.confidence_history.append(confidence_score)
        
        # Check warmup period
        if self.token_count < self.warmup_tokens:
            return StoppingDecision(
                should_stop=False,
                reason="warmup_period",
                confidence=confidence_score,
                metadata={
                    "tokens_until_warmup": self.warmup_tokens - self.token_count
                }
            )
        
        # Update consecutive count
        if confidence_score < self.threshold:
            self.low_count += 1
        else:
            self.low_count = 0
        
        should_stop = self.low_count >= self.consecutive_count
        
        return StoppingDecision(
            should_stop=should_stop,
            reason="consecutive_low_confidence" if should_stop else "continuing",
            confidence=confidence_score,
            metadata={
                "threshold": self.threshold,
                "consecutive_count": self.consecutive_count,
                "current_low_count": self.low_count,
                "recent_confidences": self.confidence_history[-self.consecutive_count:]
            }
        )


class TrendStopping(StoppingCriterion):
    """
    Stops when confidence shows a declining trend over time.
    
    This criterion uses regression analysis to detect confidence trends
    and stops when confidence is consistently declining.
    """
    
    def __init__(self,
                 trend_window: int = 10,
                 decline_threshold: float = -0.5,
                 min_r_squared: float = 0.3,
                 warmup_tokens: int = 15,
                 name: str = "trend"):
        """
        Initialize trend stopping criterion.
        
        Args:
            trend_window: Number of recent tokens to analyze for trend
            decline_threshold: Negative slope threshold indicating decline
            min_r_squared: Minimum R-squared for trend to be considered reliable
            warmup_tokens: Number of tokens before stopping is enabled
            name: Name for this criterion
        """
        super().__init__(name)
        self.trend_window = trend_window
        self.decline_threshold = decline_threshold
        self.min_r_squared = min_r_squared
        self.warmup_tokens = warmup_tokens
        self.confidence_history = []
        self.token_count = 0
        self.reset()  # Initialize state after attributes are set
    
    def _reset_internal_state(self) -> None:
        """Reset trend stopping state."""
        self.confidence_history = []
        self.token_count = 0
    
    def _calculate_trend(self, values: List[float]) -> Dict[str, float]:
        """Calculate trend statistics for the given values."""
        if len(values) < 3:
            return {"slope": 0.0, "r_squared": 0.0, "intercept": 0.0}
        
        x = np.arange(len(values))
        y = np.array(values)
        
        # Calculate linear regression
        try:
            slope, intercept = np.polyfit(x, y, 1)
            
            # Calculate R-squared
            y_pred = slope * x + intercept
            ss_res = np.sum((y - y_pred) ** 2)
            ss_tot = np.sum((y - np.mean(y)) ** 2)
            r_squared = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0.0
            
            return {
                "slope": float(slope),
                "r_squared": float(r_squared),
                "intercept": float(intercept)
            }
        except (np.linalg.LinAlgError, ValueError):
            return {"slope": 0.0, "r_squared": 0.0, "intercept": 0.0}
    
    def should_stop(self, confidence_score: float, token_count: int) -> StoppingDecision:
        """Check if should stop based on confidence trend."""
        self.token_count = token_count
        self.confidence_history.append(confidence_score)
        
        # Check warmup period
        if self.token_count < self.warmup_tokens:
            return StoppingDecision(
                should_stop=False,
                reason="warmup_period",
                confidence=confidence_score,
                metadata={
                    "tokens_until_warmup": self.warmup_tokens - self.token_count
                }
            )
        
        # Need enough data points for trend analysis
        if len(self.confidence_history) < self.trend_window:
            return StoppingDecision(
                should_stop=False,
                reason="insufficient_data",
                confidence=confidence_score,
                metadata={
                    "data_points": len(self.confidence_history),
                    "required_points": self.trend_window
                }
            )
        
        # Calculate trend on recent window
        recent_values = self.confidence_history[-self.trend_window:]
        trend_stats = self._calculate_trend(recent_values)
        
        # Stop if there's a significant declining trend
        is_declining = (trend_stats["slope"] < self.decline_threshold and 
                       trend_stats["r_squared"] >= self.min_r_squared)
        
        return StoppingDecision(
            should_stop=is_declining,
            reason="declining_confidence_trend" if is_declining else "continuing",
            confidence=confidence_score,
            metadata={
                "trend_slope": trend_stats["slope"],
                "r_squared": trend_stats["r_squared"],
                "decline_threshold": self.decline_threshold,
                "min_r_squared": self.min_r_squared,
                "trend_window": self.trend_window,
                "recent_values": recent_values[-5:]  # Last 5 for inspection
            }
        )


class CompositeStopping(StoppingCriterion):
    """
    Combines multiple stopping criteria with different combination modes.
    
    Supports AND, OR, and MAJORITY voting among constituent criteria.
    """
    
    def __init__(self,
                 criteria: List[StoppingCriterion],
                 mode: str = "OR",
                 name: str = "composite"):
        """
        Initialize composite stopping criterion.
        
        Args:
            criteria: List of stopping criteria to combine
            mode: Combination mode - "AND", "OR", or "MAJORITY"
            name: Name for this criterion
        """
        super().__init__(name)
        if not criteria:
            raise ValueError("At least one criterion must be provided")
        
        valid_modes = ["AND", "OR", "MAJORITY"]
        if mode not in valid_modes:
            raise ValueError(f"Mode must be one of {valid_modes}, got {mode}")
        
        self.criteria = criteria
        self.mode = mode
        self.decisions_history = []
        self.reset()  # Initialize state after attributes are set
    
    def _reset_internal_state(self) -> None:
        """Reset composite stopping state."""
        for criterion in self.criteria:
            criterion.reset()
        self.decisions_history = []
    
    def should_stop(self, confidence_score: float, token_count: int) -> StoppingDecision:
        """Check if should stop based on composite criteria."""
        # Get decisions from all criteria
        decisions = []
        for criterion in self.criteria:
            decision = criterion.should_stop(confidence_score, token_count)
            decisions.append(decision)
        
        self.decisions_history.append(decisions)
        
        # Apply combination logic
        stop_votes = sum(1 for d in decisions if d.should_stop)
        total_votes = len(decisions)
        
        if self.mode == "AND":
            should_stop = stop_votes == total_votes
            reason = "all_criteria_agree" if should_stop else "continuing"
        elif self.mode == "OR":
            should_stop = stop_votes > 0
            reason = "any_criterion_triggered" if should_stop else "continuing"
        elif self.mode == "MAJORITY":
            should_stop = stop_votes > total_votes / 2
            reason = "majority_criteria_agree" if should_stop else "continuing"
        
        # Collect metadata from all criteria
        criteria_metadata = {}
        stopping_criteria = []
        
        for i, (criterion, decision) in enumerate(zip(self.criteria, decisions)):
            criteria_metadata[f"{criterion.name}_{i}"] = {
                "should_stop": decision.should_stop,
                "reason": decision.reason,
                "confidence": decision.confidence,
                "metadata": decision.metadata
            }
            if decision.should_stop:
                stopping_criteria.append(criterion.name)
        
        return StoppingDecision(
            should_stop=should_stop,
            reason=reason,
            confidence=confidence_score,
            metadata={
                "mode": self.mode,
                "stop_votes": stop_votes,
                "total_votes": total_votes,
                "stopping_criteria": stopping_criteria,
                "criteria_details": criteria_metadata
            }
        )


class VarianceStopping(StoppingCriterion):
    """
    Stops when confidence variance exceeds a threshold.
    
    High variance can indicate uncertainty or instability in the model's
    confidence assessments.
    """
    
    def __init__(self,
                 variance_threshold: float = 5.0,
                 window_size: int = 10,
                 warmup_tokens: int = 15,
                 name: str = "variance"):
        """
        Initialize variance stopping criterion.
        
        Args:
            variance_threshold: Variance threshold above which to stop
            window_size: Window size for variance calculation
            warmup_tokens: Number of tokens before stopping is enabled
            name: Name for this criterion
        """
        super().__init__(name)
        self.variance_threshold = variance_threshold
        self.window_size = window_size
        self.warmup_tokens = warmup_tokens
        self.confidence_window = deque(maxlen=window_size)
        self.token_count = 0
        self.reset()  # Initialize state after attributes are set
    
    def _reset_internal_state(self) -> None:
        """Reset variance stopping state."""
        self.confidence_window.clear()
        self.token_count = 0
    
    def should_stop(self, confidence_score: float, token_count: int) -> StoppingDecision:
        """Check if should stop based on confidence variance."""
        self.token_count = token_count
        self.confidence_window.append(confidence_score)
        
        # Check warmup period
        if self.token_count < self.warmup_tokens:
            return StoppingDecision(
                should_stop=False,
                reason="warmup_period",
                confidence=confidence_score,
                metadata={
                    "tokens_until_warmup": self.warmup_tokens - self.token_count
                }
            )
        
        # Need enough data for variance calculation
        if len(self.confidence_window) < 5:
            return StoppingDecision(
                should_stop=False,
                reason="insufficient_data",
                confidence=confidence_score,
                metadata={
                    "data_points": len(self.confidence_window),
                    "required_points": 5
                }
            )
        
        # Calculate variance
        try:
            variance = statistics.variance(self.confidence_window)
            should_stop = variance > self.variance_threshold
            
            return StoppingDecision(
                should_stop=should_stop,
                reason="high_confidence_variance" if should_stop else "continuing",
                confidence=confidence_score,
                metadata={
                    "variance": variance,
                    "variance_threshold": self.variance_threshold,
                    "window_size": len(self.confidence_window),
                    "recent_confidences": list(self.confidence_window)[-5:]
                }
            )
        except statistics.StatisticsError:
            return StoppingDecision(
                should_stop=False,
                reason="variance_calculation_error",
                confidence=confidence_score,
                metadata={"error": "Could not calculate variance"}
            )


def create_stopping_criterion(criterion_type: str, **kwargs) -> StoppingCriterion:
    """
    Factory function to create stopping criteria.
    
    Args:
        criterion_type: Type of criterion to create
        **kwargs: Criterion-specific parameters
        
    Returns:
        Configured stopping criterion
        
    Raises:
        ValueError: If criterion type is unknown
    """
    criteria = {
        'threshold': ThresholdStopping,
        'consecutive': ConsecutiveLowStopping,
        'trend': TrendStopping,
        'composite': CompositeStopping,
        'variance': VarianceStopping
    }
    
    if criterion_type not in criteria:
        raise ValueError(f"Unknown criterion type: {criterion_type}. "
                        f"Available: {list(criteria.keys())}")
    
    return criteria[criterion_type](**kwargs)


def create_default_composite() -> CompositeStopping:
    """
    Create a default composite stopping criterion with sensible defaults.
    
    Returns:
        Composite criterion combining threshold, consecutive, and trend stopping
    """
    threshold_criterion = ThresholdStopping(
        threshold=17.0,
        window_size=2048,
        warmup_tokens=10,
        name="threshold_default"
    )
    
    consecutive_criterion = ConsecutiveLowStopping(
        threshold=15.0,
        consecutive_count=5,
        warmup_tokens=10,
        name="consecutive_default"
    )
    
    trend_criterion = TrendStopping(
        trend_window=10,
        decline_threshold=-0.5,
        min_r_squared=0.3,
        warmup_tokens=15,
        name="trend_default"
    )
    
    return CompositeStopping(
        criteria=[threshold_criterion, consecutive_criterion, trend_criterion],
        mode="OR",
        name="default_composite"
    )


# Compatibility adapter for existing ConfidenceTracker
class StoppingCriteriaAdapter:
    """
    Adapter to integrate new stopping criteria with existing ConfidenceTracker.
    
    This allows the existing ConfidenceTracker to use any of the new stopping
    criteria while maintaining backward compatibility.
    """
    
    def __init__(self, 
                 stopping_criterion: StoppingCriterion,
                 enable_visualization: bool = False,
                 thread_id: int = 0):
        """
        Initialize the adapter.
        
        Args:
            stopping_criterion: The stopping criterion to use
            enable_visualization: Whether to enable visualization features
            thread_id: Thread ID for logging and visualization
        """
        self.stopping_criterion = stopping_criterion
        self.enable_visualization = enable_visualization
        self.thread_id = thread_id
        self.total_tokens = 0
        self.confidence_history = []
        self.stopped_early = False
        self.stop_reason = None
        self.generation_time = 0.0
        self.last_decision = None
    
    def add_confidence_score(self, score: float) -> None:
        """Add a confidence score and update state."""
        self.total_tokens += 1
        decision = self.stopping_criterion.update(score, self.total_tokens)
        self.last_decision = decision
        
        # Track full history for visualization
        if self.enable_visualization:
            self.confidence_history.append({
                'token_count': self.total_tokens,
                'confidence_score': score,
                'decision': decision,
                'should_stop': decision.should_stop
            })
    
    def should_stop(self) -> bool:
        """Check if generation should stop."""
        if self.last_decision is None:
            return False
        return self.last_decision.should_stop
    
    def get_confidence_info(self) -> Dict[str, Any]:
        """Get current confidence tracking information."""
        decision = self.last_decision or StoppingDecision(False, "no_decision")
        
        return {
            'total_tokens': self.total_tokens,
            'should_stop': decision.should_stop,
            'stop_reason': decision.reason,
            'current_confidence': decision.confidence,
            'criterion_name': self.stopping_criterion.name,
            'criterion_metadata': decision.metadata,
            # Compatibility fields
            'thread_id': self.thread_id,
            'stopped_early': self.stopped_early,
            'generation_time': self.generation_time,
            'confidence_history': self.confidence_history if self.enable_visualization else []
        }
    
    def mark_stopped(self, reason: str = "criterion_triggered") -> None:
        """Mark this adapter as stopped early."""
        self.stopped_early = True
        self.stop_reason = reason
    
    def set_generation_time(self, time_seconds: float) -> None:
        """Set the generation time for this adapter."""
        self.generation_time = time_seconds
    
    def reset(self) -> None:
        """Reset the adapter and underlying criterion."""
        self.stopping_criterion.reset()
        self.total_tokens = 0
        self.confidence_history = []
        self.stopped_early = False
        self.stop_reason = None
        self.generation_time = 0.0
        self.last_decision = None