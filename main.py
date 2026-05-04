"""
Main DeepEval project file
Example LLM testing with DeepEval using OpenAI, Anthropic, and Ollama
"""

import os
import json
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
from dotenv import load_dotenv
from llm_client import LLMClient
from config import Config
from embeddings_client import EmbeddingsFactory
from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
)
from deepeval.test_case import LLMTestCase

# Load environment variables
load_dotenv()


def initialize_client() -> LLMClient:
    """Initialize the LLM client with configured models"""
    model_type = os.getenv("MODEL_TYPE", "both")
    openai_api_key = os.getenv("OPENAI_API_KEY")
    openai_model = os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")
    anthropic_api_key = os.getenv("ANTHROPIC_API_KEY")
    anthropic_model = os.getenv("ANTHROPIC_MODEL", "claude-3-5-haiku-latest")
    ollama_host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    ollama_model = os.getenv("OLLAMA_MODEL", "llama2")

    client = LLMClient(
        model_type=model_type,
        openai_api_key=openai_api_key,
        openai_model=openai_model,
        anthropic_api_key=anthropic_api_key,
        anthropic_model=anthropic_model,
        ollama_host=ollama_host,
        ollama_model=ollama_model,
    )
    return client


def initialize_embeddings_client():
    """Initialize the shared embeddings client for similarity comparisons."""
    return EmbeddingsFactory.create_bge_embeddings(
        model_name=Config.EMBEDDINGS_MODEL,
        normalize_embeddings=Config.EMBEDDINGS_NORMALIZE,
        use_ipex=Config.EMBEDDINGS_USE_IPEX,
    )


def test_with_models(client: LLMClient, prompt: str, system_prompt: str = None):
    """Test a prompt with available models"""
    print(f"\n📝 Prompt: {prompt}")
    if system_prompt:
        print(f"🎯 System: {system_prompt}")

    responses = client.call(prompt, system_prompt)

    print("\n" + "=" * 60)
    for model_name, response in responses.items():
        if isinstance(response, dict) and "error" in response:
            print(f"❌ {model_name.upper()}: {response['error']}")
        else:
            print(f"\n✅ {model_name.upper()} ({response.model}):")
            print(
                "   "
                f"Latency={response.latency_seconds:.2f}s | "
                f"TTFT={response.ttft_seconds:.2f}s | "
                f"OutputTokens={response.output_tokens} | "
                f"Speed={response.tokens_per_second:.2f} tok/s"
            )
            print(f"   {response.content}\n")
    print("=" * 60)

    return responses


def evaluate_responses(
    prompt: str,
    responses: dict,
    reference_text: Optional[str] = None,
    embeddings_client=None,
) -> dict:
    """Evaluate each model response with DeepEval metrics and optional embedding similarity."""
    results = {}
    for model_name, response in responses.items():
        if isinstance(response, dict) and "error" in response:
            results[model_name] = {"error": response["error"]}
            continue

        test_case = LLMTestCase(
            input=prompt,
            actual_output=response.content,
        )
        metric = AnswerRelevancyMetric(threshold=0.7, async_mode=False)
        metric.measure(test_case)

        embedding_similarity = None
        if reference_text and embeddings_client is not None:
            embedding_similarity = _compute_embedding_similarity(
                embeddings_client, reference_text, response.content
            )

        results[model_name] = {
            "score": metric.score,
            "passed": metric.success,
            "reason": metric.reason,
            "latency_seconds": response.latency_seconds,
            "ttft_seconds": response.ttft_seconds,
            "output_tokens": response.output_tokens,
            "tokens_per_second": response.tokens_per_second,
            "embedding_similarity": embedding_similarity,
        }
    return results


def print_eval_summary(test_name: str, eval_results: dict):
    """Print compact comparison table for model metric results."""
    print(f"\nDeepEval Results ({test_name})")
    print("-" * 140)
    print(f"{'Model':<24} {'Score':<8} {'Pass':<6} {'Latency':<9} {'TTFT':<9} {'Speed':<10} {'EmbedSim':<9} Reason")
    print("-" * 140)
    for model_name, result in eval_results.items():
        if "error" in result:
            print(f"{model_name:<24} {'-':<8} {'NO':<6} {result['error']}")
            continue
        reason = (result["reason"] or "").replace("\n", " ").strip()
        if len(reason) > 35:
            reason = reason[:32] + "..."
        embed_sim = result.get("embedding_similarity")
        embed_sim_text = f"{embed_sim:<9.3f}" if embed_sim is not None else "-        "
        print(
            f"{model_name:<24} {result['score']:<8.3f} "
            f"{str(result['passed']):<6} "
            f"{result['latency_seconds']:<9.2f} "
            f"{result['ttft_seconds']:<9.2f} "
            f"{result['tokens_per_second']:<10.2f} "
            f"{embed_sim_text} {reason}"
        )
    print("-" * 140)


def _to_serializable(obj):
    if isinstance(obj, dict):
        return {k: _to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_serializable(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if hasattr(obj, "__dict__"):
        return _to_serializable(vars(obj))
    return str(obj)


def _compute_cosine_similarity(a: list[float], b: list[float]) -> float:
    a_vec = np.array(a, dtype=float)
    b_vec = np.array(b, dtype=float)
    if a_vec.size == 0 or b_vec.size == 0:
        return 0.0
    denom = np.linalg.norm(a_vec) * np.linalg.norm(b_vec)
    if denom == 0.0:
        return 0.0
    return float(np.dot(a_vec, b_vec) / denom)


def _compute_embedding_similarity(
    embeddings_client,
    reference_text: str,
    response_text: str,
) -> float:
    try:
        reference_embedding = embeddings_client.embed_query(reference_text)
        response_embedding = embeddings_client.embed_query(response_text)
        return _compute_cosine_similarity(reference_embedding, response_embedding)
    except Exception as exc:
        print(f"⚠️  Embedding similarity failed: {exc}")
        return 0.0


def _build_text_summary(run_results: list) -> str:
    lines = ["DeepEval Run Summary", "=" * 60]
    for item in run_results:
        lines.append(f"\nTask: {item['task']}")
        lines.append("-" * 60)
        for model_name, result in item["eval_results"].items():
            if "error" in result:
                lines.append(f"{model_name}: ERROR - {result['error']}")
                continue
            if "score" in result:
                lines.append(
                    f"{model_name}: score={result['score']:.3f}, "
                    f"pass={result['passed']}, "
                    f"latency={result.get('latency_seconds', 0.0):.2f}s, "
                    f"ttft={result.get('ttft_seconds', 0.0):.2f}s, "
                    f"speed={result.get('tokens_per_second', 0.0):.2f} tok/s, "
                    f"embed_sim={result.get('embedding_similarity', 0.0):.3f}, "
                    f"reason={result['reason']}"
                )
                continue
            perf = result.get("_performance")
            if perf:
                lines.append(
                    f"{model_name}: latency={perf.get('latency_seconds', 0.0):.2f}s, "
                    f"ttft={perf.get('ttft_seconds', 0.0):.2f}s, "
                    f"speed={perf.get('tokens_per_second', 0.0):.2f} tok/s, "
                    f"output_tokens={perf.get('output_tokens', 0)}"
                )
            for metric_name, metric_result in result.items():
                if metric_name in {"_performance", "embedding_similarity"}:
                    continue
                lines.append(
                    f"{model_name} | {metric_name}: score={metric_result['score']:.3f}, "
                    f"pass={metric_result['passed']}, reason={metric_result['reason']}"
                )
    return "\n".join(lines)


def save_results(run_results: list):
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    payload = {
        "generated_at": datetime.now().isoformat(),
        "tasks": _to_serializable(run_results),
    }

    json_text = json.dumps(payload, indent=2)
    txt_text = _build_text_summary(run_results)

    json_path = out_dir / f"deepeval_results_{timestamp}.json"
    txt_path = out_dir / f"deepeval_results_{timestamp}.txt"
    latest_json_path = out_dir / "deepeval_results_latest.json"
    latest_txt_path = out_dir / "deepeval_results_latest.txt"

    json_path.write_text(json_text, encoding="utf-8")
    txt_path.write_text(txt_text, encoding="utf-8")
    latest_json_path.write_text(json_text, encoding="utf-8")
    latest_txt_path.write_text(txt_text, encoding="utf-8")

    print("\nSaved results:")
    print(f"  - {json_path}")
    print(f"  - {txt_path}")
    print(f"  - {latest_json_path}")
    print(f"  - {latest_txt_path}")


def evaluate_rag_responses(
    prompt: str,
    expected_output: str,
    retrieval_context: list,
    responses: dict,
    embeddings_client=None,
) -> dict:
    """Evaluate responses with RAG-focused DeepEval metrics."""
    results = {}
    for model_name, response in responses.items():
        if isinstance(response, dict) and "error" in response:
            results[model_name] = {"error": response["error"]}
            continue

        test_case = LLMTestCase(
            input=prompt,
            actual_output=response.content,
            expected_output=expected_output,
            retrieval_context=retrieval_context,
        )
        metrics = [
            ContextualPrecisionMetric(threshold=0.7, async_mode=False),
            ContextualRecallMetric(threshold=0.7, async_mode=False),
            ContextualRelevancyMetric(threshold=0.7, async_mode=False),
        ]

        model_results = {}
        model_results["_performance"] = {
            "latency_seconds": response.latency_seconds,
            "ttft_seconds": response.ttft_seconds,
            "output_tokens": response.output_tokens,
            "tokens_per_second": response.tokens_per_second,
        }
        if embeddings_client is not None:
            model_results["embedding_similarity"] = _compute_embedding_similarity(
                embeddings_client, expected_output, response.content
            )

        for metric in metrics:
            metric.measure(test_case)
            metric_name = metric.__class__.__name__
            model_results[metric_name] = {
                "score": metric.score,
                "passed": metric.success,
                "reason": metric.reason,
            }
        results[model_name] = model_results
    return results


def print_rag_eval_summary(test_name: str, eval_results: dict):
    """Print RAG metric summary for each model."""
    print(f"\nDeepEval RAG Results ({test_name})")
    print("-" * 150)
    print(f"{'Model':<20} {'Metric':<28} {'Score':<8} {'Pass':<6} {'Latency':<9} {'TTFT':<9} {'Speed':<10} {'EmbedSim':<9} Reason")
    print("-" * 150)
    for model_name, model_results in eval_results.items():
        if "error" in model_results:
            print(f"{model_name:<20} {'-':<28} {'-':<8} {'NO':<6} {model_results['error']}")
            continue
        perf = model_results.get("_performance", {})
        latency = perf.get("latency_seconds", 0.0)
        ttft = perf.get("ttft_seconds", 0.0)
        speed = perf.get("tokens_per_second", 0.0)
        embed_sim = model_results.get("embedding_similarity")
        embed_sim_text = f"{embed_sim:<9.3f}" if embed_sim is not None else "-        "
        first_metric = True
        for metric_name, result in model_results.items():
            if metric_name in {"_performance", "embedding_similarity"}:
                continue
            reason = (result["reason"] or "").replace("\n", " ").strip()
            if len(reason) > 35:
                reason = reason[:32] + "..."
            print(
                f"{model_name:<20} {metric_name:<28} {result['score']:<8.3f} "
                f"{str(result['passed']):<6} "
                f"{latency:<9.2f} {ttft:<9.2f} {speed:<10.2f} "
                f"{embed_sim_text if first_metric else ' ' * 9} {reason}"
            )
            first_metric = False
    print("-" * 150)


def test_summarization_with_models(embeddings_client):
    """Example: Test summarization with both models"""
    print("\n\n🧪 TEST 1: Summarization Task")
    print("=" * 60)

    client = initialize_client()

    system_prompt = "You are a helpful assistant. Provide concise summaries."
    prompt = "Summarize this in 2 sentences: The saguaro cactus is a large, tree-like cactus species native to the Sonoran Desert in Arizona and Mexico. It can grow over 40 feet tall and live for more than 150 years, providing important habitat for desert wildlife."
    reference_output = (
        "The saguaro cactus is a tall, tree-like desert cactus native to the Sonoran Desert in Arizona and Mexico. "
        "It can live over 150 years and provides important habitat for wildlife."
    )

    responses = test_with_models(client, prompt, system_prompt)
    eval_results = evaluate_responses(
        prompt,
        responses,
        reference_text=reference_output,
        embeddings_client=embeddings_client,
    )
    print_eval_summary("Summarization", eval_results)
    return {"task": "Summarization", "responses": responses, "eval_results": eval_results}


def test_qa_with_models(embeddings_client):
    """Example: Test Q&A with both models"""
    print("\n\n🧪 TEST 2: Question Answering")
    print("=" * 60)

    client = initialize_client()

    system_prompt = "You are a helpful assistant. Answer questions accurately and concisely."
    prompt = "What does a saguaro cactus look like?"
    reference_output = (
        "A saguaro cactus is a tall, tree-like cactus with upward-reaching arms, native to the Sonoran Desert in Arizona and Mexico."
    )

    responses = test_with_models(client, prompt, system_prompt)
    eval_results = evaluate_responses(
        prompt,
        responses,
        reference_text=reference_output,
        embeddings_client=embeddings_client,
    )
    print_eval_summary("Q&A", eval_results)
    return {"task": "Q&A", "responses": responses, "eval_results": eval_results}


def test_creative_with_models(embeddings_client):
    """Example: Test creative writing with both models"""
    print("\n\n🧪 TEST 3: Creative Writing")
    print("=" * 60)

    client = initialize_client()

    prompt = "Write a short haiku about a saguaro cactus."
    reference_output = (
        "Moonlit cactus stands,\n"
        "arms reaching out into silent sand,\n"
        "desert dawn awakens."
    )

    responses = test_with_models(client, prompt)
    eval_results = evaluate_responses(
        prompt,
        responses,
        reference_text=reference_output,
        embeddings_client=embeddings_client,
    )
    print_eval_summary("Creative", eval_results)
    return {"task": "Creative", "responses": responses, "eval_results": eval_results}


def test_rag_with_models(embeddings_client):
    """Example: Evaluate retrieval quality with DeepEval RAG metrics."""
    print("\n\nRAG TEST: Retrieval Quality")
    print("=" * 60)

    client = initialize_client()

    prompt = "Based only on the retrieved context, what is a saguaro and where does it grow?"
    system_prompt = "Answer only using retrieved context. If context is insufficient, say so."
    retrieval_context = [
        "The saguaro (Carnegiea gigantea) is a tree-like cactus species in a monotypic genus.",
        "Saguaros are native to the Sonoran Desert in Arizona, Sonora (Mexico), and parts of southeastern California.",
        "Saguaros can grow over 12 meters (40 feet) tall and are the largest cactus in the United States.",
        "Saguaros often live more than 150 years and may not grow their first side arm until around 75-100 years.",
        "Saguaro flowers are Arizona's state wildflower, and Saguaro National Park was designated in 1933 to help protect them.",
        "Saguaros are a keystone species that provide food and habitat for many desert animals.",
        "Saguaros store significant rainwater and can visibly expand after rainfall, helping them survive drought.",
        "Bananas are rich in potassium and are a popular tropical fruit.",
    ]
    expected_output = (
        "A saguaro is a tree-like cactus (Carnegiea gigantea) native to the Sonoran Desert, including Arizona, "
        "Sonora in Mexico, and parts of southeastern California."
    )
    rag_prompt = (
        f"Retrieved context:\n- " + "\n- ".join(retrieval_context) + f"\n\nQuestion:\n{prompt}"
    )

    responses = test_with_models(client, rag_prompt, system_prompt)
    eval_results = evaluate_rag_responses(
        prompt=prompt,
        expected_output=expected_output,
        retrieval_context=retrieval_context,
        responses=responses,
        embeddings_client=embeddings_client,
    )
    print_rag_eval_summary("Saguaro Retrieval", eval_results)
    return {"task": "RAG", "responses": responses, "eval_results": eval_results}


def print_model_status(client: LLMClient):
    """Print available models and their status"""
    print("\n📊 Model Status Report")
    print("=" * 60)

    models = client.available_models()

    for provider, info in models.items():
        print(f"\n{provider.upper()}:")
        if info.get("configured"):
            print(f"  ✅ Status: Configured")
            if provider == "openai":
                models_list = info.get("models", [info["model"]])
                print(f"  Models: {', '.join(models_list)}")
            elif provider == "anthropic":
                print(f"  Model: {info['model']}")
            elif provider == "ollama":
                print(f"  Host: {info['host']}")
                print(f"  Selected Model: {info['selected']}")
                if info.get("available_models"):
                    print(f"  Available Models: {', '.join(info['available_models'][:3])}")
                    if len(info['available_models']) > 3:
                        print(f"                   ... and {len(info['available_models']) - 3} more")
        else:
            print(f"  ❌ Status: Not Available")
            print(f"  Reason: {info.get('reason', 'Unknown')}")

    print("\n" + "=" * 60)


def main():
    """Main function"""
    print("🚀 DeepEval Project - OpenAI, Anthropic & Ollama Testing")
    print("=" * 60)

    # Initialize client
    client = initialize_client()

    # Show available models
    print_model_status(client)

    # Run tests
    try:
        embeddings_client = initialize_embeddings_client()
        run_results = []
        run_results.append(test_summarization_with_models(embeddings_client))
        run_results.append(test_qa_with_models(embeddings_client))
        run_results.append(test_creative_with_models(embeddings_client))
        run_results.append(test_rag_with_models(embeddings_client))
        save_results(run_results)

        print("\n\n✅ All tests completed!")

    except Exception as e:
        print(f"\n❌ Error during testing: {e}")
        print("\n💡 Tips:")
        print("   - For OpenAI: Set OPENAI_API_KEY environment variable")
        print("   - For Anthropic: Set ANTHROPIC_API_KEY environment variable")
        print("   - For Ollama: Ensure Ollama is running on OLLAMA_HOST")
        print("   - Pull a model: docker-compose exec ollama ollama pull llama2")


if __name__ == "__main__":
    main()

