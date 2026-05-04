"""
Configuration for DeepEval project
"""

import os
from enum import Enum
from typing import Optional


class ModelProvider(str, Enum):
    """Available model providers"""
    OPENAI = "openai"
    OLLAMA = "ollama"
    BOTH = "both"


class Config:
    """Configuration management"""

    # OpenAI Configuration
    OPENAI_API_KEY: Optional[str] = os.getenv("OPENAI_API_KEY")
    OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")
    OPENAI_TEMPERATURE: float = 0.7

    # Ollama Configuration
    OLLAMA_HOST: str = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "llama2")
    OLLAMA_TEMPERATURE: float = 0.7

    # Model Selection
    MODEL_TYPE: str = os.getenv("MODEL_TYPE", "both")

    # DeepEval Configuration
    DEEPEVAL_API_KEY: Optional[str] = os.getenv("DEEPEVAL_API_KEY")

    # BGE Embeddings Configuration
    EMBEDDINGS_MODEL: str = os.getenv("EMBEDDINGS_MODEL", "BAAI/bge-large-en-v1.5")
    EMBEDDINGS_USE_IPEX: bool = os.getenv("EMBEDDINGS_USE_IPEX", "False").lower() == "true"
    EMBEDDINGS_NORMALIZE: bool = os.getenv("EMBEDDINGS_NORMALIZE", "True").lower() == "true"

    # Application Configuration
    DEBUG: bool = os.getenv("DEBUG", "False").lower() == "true"
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")

    @classmethod
    def validate(cls) -> bool:
        """Validate configuration"""
        errors = []

        if cls.MODEL_TYPE == ModelProvider.OPENAI and not cls.OPENAI_API_KEY:
            errors.append("MODEL_TYPE is 'openai' but OPENAI_API_KEY is not set")

        if cls.MODEL_TYPE == ModelProvider.BOTH and not cls.OPENAI_API_KEY:
            errors.append(
                "MODEL_TYPE is 'both' but OPENAI_API_KEY is not set. "
                "OpenAI functionality will be unavailable."
            )

        if errors:
            for error in errors:
                print(f"⚠️  {error}")
            return len(errors) == 1  # Warn if mixing, but allow

        return True

    @classmethod
    def get_summary(cls) -> str:
        """Get configuration summary"""
        summary = [
            "\n📋 Configuration Summary",
            "=" * 60,
            f"Model Type: {cls.MODEL_TYPE}",
            f"OpenAI Model: {cls.OPENAI_MODEL}",
            f"OpenAI Configured: {'✅' if cls.OPENAI_API_KEY else '❌'}",
            f"Ollama Host: {cls.OLLAMA_HOST}",
            f"Ollama Model: {cls.OLLAMA_MODEL}",
            f"Embeddings Model: {cls.EMBEDDINGS_MODEL}",
            f"Embeddings IPEX: {'✅' if cls.EMBEDDINGS_USE_IPEX else '❌'}",
            f"Debug Mode: {'✅' if cls.DEBUG else '❌'}",
            "=" * 60,
        ]
        return "\n".join(summary)


if __name__ == "__main__":
    print(Config.get_summary())
    Config.validate()
