"""
DeepThink with Confidence - OpenAI Integration Library

A modular LLM provider system with support for multiple AI models
including OpenAI GPT, Anthropic Claude, and Google Gemini.
"""

from .llm import LLMProvider, LLMProviderFactory, llm_instance, LangChainProvider
from .logger import logger

__version__ = "0.1.0"
__author__ = "Your Name"
__email__ = "your.email@example.com"

__all__ = [
    "LLMProvider",
    "LLMProviderFactory",
    "llm_instance",
    "LangChainProvider",
    "logger",
]
