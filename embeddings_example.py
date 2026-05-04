"""
Example usage of BGE embeddings with IPEX-LLM optimization
"""

from embeddings_client import EmbeddingsFactory, BGEEmbeddingsClient
from config import Config


def example_basic_embeddings():
    """Basic example of using BGE embeddings"""
    print("\n🔍 Example 1: Basic Document Embeddings\n")

    # Create embeddings client
    embeddings = EmbeddingsFactory.create_bge_embeddings(
        model_name=Config.EMBEDDINGS_MODEL,
        normalize_embeddings=Config.EMBEDDINGS_NORMALIZE,
        use_ipex=Config.EMBEDDINGS_USE_IPEX,
    )

    # Embed documents
    documents = [
        "This is the first document.",
        "Here is the second document.",
        "The third document is also here.",
    ]

    result = embeddings.embed_documents(documents)
    print(f"Model: {result.model}")
    print(f"Dimension: {result.dimension}")
    print(f"Number of embeddings: {len(result.embeddings)}")
    print(f"First embedding (first 5 dims): {result.embeddings[0][:5]}\n")


def example_query_embeddings():
    """Example of embedding a query"""
    print("\n🔍 Example 2: Query Embeddings\n")

    embeddings = EmbeddingsFactory.create_bge_embeddings(
        model_name=Config.EMBEDDINGS_MODEL,
        normalize_embeddings=Config.EMBEDDINGS_NORMALIZE,
        use_ipex=Config.EMBEDDINGS_USE_IPEX,
    )

    query = "What is IPEX-LLM?"
    query_embedding = embeddings.embed_query(query)

    print(f"Query: {query}")
    print(f"Embedding dimension: {len(query_embedding)}")
    print(f"First 5 dimensions: {query_embedding[:5]}\n")


def example_batch_embeddings():
    """Example of batch embedding for better performance"""
    print("\n🔍 Example 3: Batch Embeddings\n")

    embeddings = EmbeddingsFactory.create_bge_embeddings(
        model_name=Config.EMBEDDINGS_MODEL,
        normalize_embeddings=Config.EMBEDDINGS_NORMALIZE,
        use_ipex=Config.EMBEDDINGS_USE_IPEX,
    )

    # Generate sample texts
    texts = [f"Document {i}: Sample text content for embedding {i}" for i in range(100)]

    result = embeddings.embed_batch(texts, batch_size=32)
    print(f"Total documents: {len(texts)}")
    print(f"Embeddings generated: {len(result.embeddings)}")
    print(f"Embedding dimension: {result.dimension}\n")


def example_similarity_search():
    """Example of using embeddings for similarity search"""
    print("\n🔍 Example 4: Semantic Similarity\n")

    import numpy as np

    embeddings = EmbeddingsFactory.create_bge_embeddings(
        model_name=Config.EMBEDDINGS_MODEL,
        normalize_embeddings=Config.EMBEDDINGS_NORMALIZE,
        use_ipex=Config.EMBEDDINGS_USE_IPEX,
    )

    # Documents to search
    documents = [
        "Python is a programming language",
        "Machine learning is about data",
        "Deep learning uses neural networks",
        "Dogs are loyal pets",
        "Cats are independent animals",
    ]

    # Query
    query = "What is artificial intelligence?"

    # Embed query and documents
    query_embedding = embeddings.embed_query(query)
    doc_result = embeddings.embed_documents(documents)

    # Calculate cosine similarity
    query_vec = np.array(query_embedding)
    similarities = []

    for doc_embedding in doc_result.embeddings:
        doc_vec = np.array(doc_embedding)
        similarity = np.dot(query_vec, doc_vec) / (
            np.linalg.norm(query_vec) * np.linalg.norm(doc_vec)
        )
        similarities.append(similarity)

    # Show results
    print(f"Query: {query}\n")
    print("Document Similarities:")
    for doc, sim in sorted(zip(documents, similarities), key=lambda x: x[1], reverse=True):
        print(f"  {sim:.4f} | {doc}")
    print()


if __name__ == "__main__":
    print("=" * 70)
    print("BGE Embeddings with IPEX-LLM - Examples")
    print("=" * 70)

    print(Config.get_summary())

    try:
        example_basic_embeddings()
        example_query_embeddings()
        example_batch_embeddings()
        example_similarity_search()

        print("✅ All examples completed successfully!")
    except Exception as e:
        print(f"❌ Error running examples: {e}")
        import traceback
        traceback.print_exc()
