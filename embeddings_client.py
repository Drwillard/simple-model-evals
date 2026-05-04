"""
Embeddings client for BGE local embeddings using IPEX-LLM optimization
"""

import os
from typing import List, Optional
from pydantic import BaseModel


class EmbeddingResponse(BaseModel):
    """Standard embedding response model"""
    embeddings: List[List[float]]
    model: str
    dimension: int


class BGEEmbeddingsClient:
    """BGE embeddings client with IPEX-LLM optimization for local inference"""

    def __init__(
        self,
        model_name: str = "BAAI/bge-large-en-v1.5",
        normalize_embeddings: bool = True,
        use_ipex: bool = False,
    ):
        """
        Initialize BGE embeddings client

        Args:
            model_name: HuggingFace model ID for BGE embeddings
            normalize_embeddings: Whether to normalize embeddings
            use_ipex: Whether to use IPEX-LLM optimization (experimental, disabled by default)
        """
        self.model_name = model_name
        self.normalize_embeddings = normalize_embeddings
        self.use_ipex = use_ipex
        self.embedding_model = None
        self._initialize_model()

    def _initialize_model(self) -> None:
        """Initialize the embeddings model"""
        try:
            if self.use_ipex:
                try:
                    from langchain_community.embeddings import IpexLLMBgeEmbeddings

                    self.embedding_model = IpexLLMBgeEmbeddings(
                        model_name=self.model_name,
                        model_kwargs={},
                        encode_kwargs={"normalize_embeddings": self.normalize_embeddings},
                    )
                except (ImportError, Exception) as e:
                    # Fall back to HuggingFace embeddings if IPEX-LLM fails
                    print(f"⚠️  IPEX-LLM not available ({type(e).__name__}), using HuggingFace embeddings instead")
                    try:
                        from langchain_community.embeddings import HuggingFaceBgeEmbeddings

                        self.embedding_model = HuggingFaceBgeEmbeddings(
                            model_name=self.model_name,
                            model_kwargs={},
                            encode_kwargs={"normalize_embeddings": self.normalize_embeddings},
                        )
                    except ImportError:
                        raise ImportError(
                            "langchain-community not installed. Install with: "
                            "pip install langchain-community sentence-transformers"
                        )
            else:
                # Use standard sentence-transformers if IPEX not requested
                try:
                    from langchain_community.embeddings import HuggingFaceBgeEmbeddings

                    self.embedding_model = HuggingFaceBgeEmbeddings(
                        model_name=self.model_name,
                        model_kwargs={},
                        encode_kwargs={"normalize_embeddings": self.normalize_embeddings},
                    )
                except ImportError:
                    raise ImportError(
                        "langchain-community not installed. Install with: "
                        "pip install langchain-community sentence-transformers"
                    )
        except Exception as e:
            raise ValueError(f"Failed to initialize embeddings model: {e}")

    def embed_documents(self, documents: List[str]) -> EmbeddingResponse:
        """
        Embed a list of documents

        Args:
            documents: List of text documents to embed

        Returns:
            EmbeddingResponse with embeddings
        """
        if not self.embedding_model:
            raise ValueError("Embedding model not initialized")

        try:
            embeddings = self.embedding_model.embed_documents(documents)
            return EmbeddingResponse(
                embeddings=embeddings,
                model=self.model_name,
                dimension=len(embeddings[0]) if embeddings else 0,
            )
        except Exception as e:
            raise ValueError(f"Error embedding documents: {e}")

    def embed_query(self, query: str) -> List[float]:
        """
        Embed a single query

        Args:
            query: Text query to embed

        Returns:
            Query embedding as list of floats
        """
        if not self.embedding_model:
            raise ValueError("Embedding model not initialized")

        try:
            embedding = self.embedding_model.embed_query(query)
            return embedding
        except Exception as e:
            raise ValueError(f"Error embedding query: {e}")

    def embed_batch(self, texts: List[str], batch_size: int = 32) -> EmbeddingResponse:
        """
        Embed texts in batches for better performance

        Args:
            texts: List of texts to embed
            batch_size: Number of texts per batch

        Returns:
            EmbeddingResponse with all embeddings
        """
        if not self.embedding_model:
            raise ValueError("Embedding model not initialized")

        try:
            all_embeddings = []
            for i in range(0, len(texts), batch_size):
                batch = texts[i : i + batch_size]
                batch_embeddings = self.embedding_model.embed_documents(batch)
                all_embeddings.extend(batch_embeddings)

            return EmbeddingResponse(
                embeddings=all_embeddings,
                model=self.model_name,
                dimension=len(all_embeddings[0]) if all_embeddings else 0,
            )
        except Exception as e:
            raise ValueError(f"Error embedding batch: {e}")

    @property
    def embedding_dimension(self) -> int:
        """Get the dimension of embeddings for this model"""
        # Common dimensions for different BGE models
        model_dimensions = {
            "BAAI/bge-large-en-v1.5": 1024,
            "BAAI/bge-large-en": 1024,
            "BAAI/bge-base-en-v1.5": 768,
            "BAAI/bge-base-en": 768,
            "BAAI/bge-small-en-v1.5": 384,
            "BAAI/bge-small-en": 384,
        }
        return model_dimensions.get(self.model_name, 1024)


class EmbeddingsFactory:
    """Factory for creating embeddings clients"""

    @staticmethod
    def create_bge_embeddings(
        model_name: str = "BAAI/bge-large-en-v1.5",
        normalize_embeddings: bool = True,
        use_ipex: bool = True,
    ) -> BGEEmbeddingsClient:
        """
        Create a BGE embeddings client

        Args:
            model_name: HuggingFace model ID
            normalize_embeddings: Whether to normalize embeddings
            use_ipex: Whether to use IPEX-LLM optimization

        Returns:
            BGEEmbeddingsClient instance
        """
        return BGEEmbeddingsClient(
            model_name=model_name,
            normalize_embeddings=normalize_embeddings,
            use_ipex=use_ipex,
        )
