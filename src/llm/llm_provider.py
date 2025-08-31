from abc import ABC, abstractmethod
from typing import List, Dict, Optional, Tuple, Any
import os
import sys
from collections import deque
import threading
import concurrent.futures
import time

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from logger import logger
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import logging

# Import new confidence and stopping modules
try:
    from .confidence_strategies import create_confidence_strategy, ConfidenceStrategy, DeepConfStrategy
    from .stopping_criteria import create_stopping_criterion, StoppingCriteriaAdapter
    ADVANCED_FEATURES_AVAILABLE = True
except ImportError:
    ADVANCED_FEATURES_AVAILABLE = False
    logger.warning("Advanced confidence features not available. Using legacy implementation.")

class ConfidenceTracker:
    """Tracks confidence scores for early stopping based on DeepConf algorithm."""

    def __init__(self, window_size: int = 2048, threshold: float = 17.0, enable_visualization: bool = False, thread_id: int = 0, warmup_tokens: int = 10):
        self.window_size = window_size
        self.threshold = threshold
        self.warmup_tokens = warmup_tokens  # Number of tokens before early stopping is enabled
        self.confidence_scores = deque(maxlen=window_size)
        self.confidence_sum = 0.0
        self.total_tokens = 0

        # Visualization and tracking features
        self.enable_visualization = enable_visualization
        self.thread_id = thread_id
        self.confidence_history = []  # Full history for visualization
        self.stopped_early = False
        self.stop_reason = None
        self.generation_time = 0.0

    def add_confidence_score(self, score: float) -> None:
        """Add a confidence score to the sliding window."""
        if len(self.confidence_scores) >= self.window_size:
            # Remove oldest score from sum
            self.confidence_sum -= self.confidence_scores[0]

        self.confidence_scores.append(score)
        self.confidence_sum += score
        self.total_tokens += 1

        # Track full history for visualization
        if self.enable_visualization:
            self.confidence_history.append({
                'token_count': self.total_tokens,
                'confidence_score': score,
                'average_confidence': self.get_average_confidence(),
                'should_stop': self.should_stop()
            })

    def get_average_confidence(self) -> float:
        """Get the average confidence score over the current window."""
        if not self.confidence_scores:
            return 0.0  # Return 0 instead of inf when no scores available
        return self.confidence_sum / len(self.confidence_scores)

    def should_stop(self) -> bool:
        """Check if generation should stop based on confidence threshold."""
        # Check warmup period first
        if self.total_tokens < self.warmup_tokens:
            if self.enable_visualization:
                logger.debug(f"Thread {self.thread_id}: In warmup period ({self.total_tokens}/{self.warmup_tokens}) - no early stopping")
            return False  # Don't stop during warmup period
        
        window_filled = len(self.confidence_scores) >= self.window_size

        if not window_filled:
            if self.enable_visualization:
                logger.debug(f"Thread {self.thread_id}: Window not full ({len(self.confidence_scores)}/{self.window_size}) - no early stopping check")
            return False  # Need full window before checking

        avg_confidence = self.get_average_confidence()
        should_stop = avg_confidence < self.threshold

        if self.enable_visualization:
            status = "STOP" if should_stop else "CONTINUE"
            logger.debug(f"Thread {self.thread_id}: {status} - "
                        f"Avg: {avg_confidence:.2f}, Threshold: {self.threshold}, "
                        f"Window: {len(self.confidence_scores)}/{self.window_size}")

        return should_stop

    def get_confidence_info(self) -> Dict[str, Any]:
        """Get current confidence tracking information."""
        return {
            'average_confidence': self.get_average_confidence(),
            'total_tokens': self.total_tokens,
            'window_size': len(self.confidence_scores),
            'max_window_size': self.window_size,
            'threshold': self.threshold,
            'warmup_tokens': self.warmup_tokens,
            'in_warmup': self.total_tokens < self.warmup_tokens,
            'should_stop': self.should_stop(),
            # Visualization data
            'thread_id': self.thread_id,
            'stopped_early': self.stopped_early,
            'stop_reason': self.stop_reason,
            'generation_time': self.generation_time,
            'confidence_history': self.confidence_history if self.enable_visualization else []
        }

    def mark_stopped(self, reason: str = "low_confidence") -> None:
        """Mark this tracker as stopped early."""
        self.stopped_early = True
        self.stop_reason = reason

    def set_generation_time(self, time_seconds: float) -> None:
        """Set the generation time for this tracker."""
        self.generation_time = time_seconds

class LLMProvider(ABC):
    @abstractmethod
    def generate(self, messages: List[Dict[str, str]], **kwargs) -> str:
        pass

    @abstractmethod
    def generate_stream(self, messages: List[Dict[str, str]], **kwargs):
        pass

    @abstractmethod
    def generate_with_confidence(
        self,
        messages: List[Dict[str, str]],
        output_confidence: bool = True,
        window_size: int = 2048,
        threshold: float = 17.0,
        parallel_threads: int = 10,
        **kwargs
    ) -> Tuple[str, Optional[Dict[str, Any]]]:
        """Generate with confidence-based early stopping.

        Args:
            messages: List of message dictionaries
            output_confidence: Whether to return confidence information
            window_size: Size of confidence sliding window
            threshold: Confidence threshold for early stopping
            parallel_threads: Number of parallel threads for generation
            **kwargs: Additional arguments

        Returns:
            Tuple of (generated_text, confidence_info)
        """
        pass





class LLMProviderFactory:
    @staticmethod
    def create_provider(provider_type: str, model_name: str, system_prompt: Optional[str] = None, **kwargs) -> LLMProvider:

        from colorama import Fore, Style
        logger.info(f"Creating provider: type={Fore.BLUE}{provider_type}{Style.RESET_ALL}, model={Fore.CYAN}{model_name}{Style.RESET_ALL}")

        if provider_type == "langchain":
            from .langchain_provider import LangChainProvider
            return LangChainProvider(model_name, system_prompt=system_prompt, **kwargs)
        else:
            logger.error(f"Unknown provider type: {provider_type}")
            raise ValueError(f"Unknown provider type: {provider_type}")

def llm_instance(model_name: str, system_prompt: Optional[str] = None, **kwargs) -> LLMProvider:
    """
    Get a LLM instance.
    
    Args:
        model_name: Name of the model to use
        system_prompt: Optional custom system prompt to prepend to all messages
        **kwargs: Additional arguments passed to the model
        
    Returns:
        LLMProvider instance
        
    Raises:
        ValueError: If model_name is None or empty
    """
    if not model_name:
        raise ValueError("model_name cannot be None or empty")
    return LLMProviderFactory.create_provider("langchain", model_name, system_prompt=system_prompt, **kwargs)



