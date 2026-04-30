"""
Example tests using DeepEval and Pytest with OpenAI and Ollama
"""

import pytest
import os
import sys
from pathlib import Path
from deepeval.test_case import LLMTestCase
from deepeval.metrics import AnswerRelevancyMetric
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm_client import LLMClient

# Load environment variables
load_dotenv()


@pytest.fixture
def llm_client():
    """Fixture to provide LLM client for tests"""
    return LLMClient(
        model_type=os.getenv("MODEL_TYPE", "both"),
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        ollama_host=os.getenv("OLLAMA_HOST", "http://localhost:11434"),
        ollama_model=os.getenv("OLLAMA_MODEL", "llama2"),
    )


class TestOpenAIModels:
    """Tests using OpenAI models"""

    def test_openai_available(self, llm_client):
        """Check if OpenAI is configured"""
        models = llm_client.available_models()
        assert "openai" in models
        if models["openai"]["configured"]:
            assert models["openai"]["model"] is not None

    @pytest.mark.skipif(not os.getenv("OPENAI_API_KEY"), reason="OpenAI API key not configured")
    def test_openai_summarization(self, llm_client):
        """Test OpenAI summarization"""
        prompt = "Summarize in one sentence: The quick brown fox jumps over the lazy dog."
        response = llm_client.call(prompt, model_type="openai")

        assert "openai" in response
        assert response["openai"].content
        assert len(response["openai"].content) > 0

    @pytest.mark.skipif(not os.getenv("OPENAI_API_KEY"), reason="OpenAI API key not configured")
    def test_openai_qa(self, llm_client):
        """Test OpenAI Q&A"""
        prompt = "What is machine learning?"
        response = llm_client.call(prompt, model_type="openai")

        assert "openai" in response
        assert response["openai"].content
        assert "learning" in response["openai"].content.lower() or "model" in response["openai"].content.lower()


class TestOllamaModels:
    """Tests using Ollama models"""

    def test_ollama_available(self, llm_client):
        """Check if Ollama is available"""
        models = llm_client.available_models()
        assert "ollama" in models
        # Ollama may not be available in all test environments

    def test_ollama_connection(self, llm_client):
        """Test connection to Ollama"""
        models = llm_client.available_models()
        if models["ollama"]["configured"]:
            assert models["ollama"]["host"]
            assert models["ollama"]["selected"]


class TestBothModels:
    """Tests comparing both models"""

    def test_both_models_available_status(self, llm_client):
        """Check availability of both models"""
        models = llm_client.available_models()
        assert "openai" in models
        assert "ollama" in models

    def test_model_responses_structure(self, llm_client):
        """Test that model responses have correct structure"""
        prompt = "Hello"
        responses = llm_client.call(prompt)

        # At least one model should respond
        assert len(responses) > 0

        for model_name, response in responses.items():
            if isinstance(response, dict) and "error" not in response:
                assert hasattr(response, 'content')
                assert hasattr(response, 'model')
                assert hasattr(response, 'model_type')


class TestDeepEvalIntegration:
    """Tests integrating DeepEval with LLM clients"""

    def test_example_relevancy_metric_passes(self):
        """Check DeepEval computes a relevancy score for a good answer."""
        test_case = LLMTestCase(
            input="What is a saguaro?",
            actual_output="A saguaro is a tree-like cactus (Carnegiea gigantea) native to the Sonoran Desert.",
        )

        metric = AnswerRelevancyMetric(threshold=0.7, async_mode=False)
        metric.measure(test_case)

        assert metric.score is not None
        assert 0.0 <= metric.score <= 1.0
        assert metric.success is True
        assert metric.reason

    def test_example_relevancy_metric_fails_for_irrelevant_answer(self):
        """Check thresholding catches irrelevant outputs."""
        test_case = LLMTestCase(
            input="What is a saguaro?",
            actual_output="Bananas are yellow and grow in tropical climates.",
        )

        metric = AnswerRelevancyMetric(threshold=0.7, async_mode=False)
        metric.measure(test_case)

        assert metric.score is not None
        assert metric.success is False


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
