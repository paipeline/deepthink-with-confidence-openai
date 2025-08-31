"""
Tests for the LLM provider functionality
"""

import pytest
from unittest.mock import Mock, patch

from src.llm import LLMProvider, llm_instance


class TestLLMProvider:
    """Test cases for LLMProvider abstract base class"""

    def test_abstract_methods(self):
        """Test that LLMProvider defines the required abstract methods"""
        # This should raise TypeError when instantiated directly
        with pytest.raises(TypeError):
            LLMProvider()


class TestLLMInstance:
    """Test cases for the llm_instance function"""

    def test_llm_instance_with_valid_model(self):
        """Test llm_instance with a valid model name"""
        with patch('src.llm.llm_provider.LLMProviderFactory.create_provider') as mock_create:
            mock_provider = Mock()
            mock_create.return_value = mock_provider

            result = llm_instance("gpt-4.1-mini")

            mock_create.assert_called_once_with("langchain", "gpt-4.1-mini", system_prompt=None, **{})
            assert result == mock_provider

    def test_llm_instance_with_empty_model_name(self):
        """Test llm_instance raises ValueError for empty model name"""
        with pytest.raises(ValueError, match="model_name cannot be None or empty"):
            llm_instance("")

    def test_llm_instance_with_none_model_name(self):
        """Test llm_instance raises ValueError for None model name"""
        with pytest.raises(ValueError, match="model_name cannot be None or empty"):
            llm_instance(None)

    def test_llm_instance_with_system_prompt(self):
        """Test llm_instance with custom system prompt"""
        system_prompt = "You are a helpful assistant."

        with patch('src.llm.llm_provider.LLMProviderFactory.create_provider') as mock_create:
            mock_provider = Mock()
            mock_create.return_value = mock_provider

            result = llm_instance("gpt-4", system_prompt=system_prompt)

            mock_create.assert_called_once_with("langchain", "gpt-4.1-mini", system_prompt=system_prompt, **{})
            assert result == mock_provider
