# DeepEval Docker Compose Project

A containerized setup for testing and evaluating LLM applications using DeepEval with OpenAI, Anthropic, and local Ollama models.

## Project Structure

```
.
├── Dockerfile              # Container configuration
├── docker-compose.yml      # Docker Compose orchestration
├── requirements.txt        # Python dependencies
├── llm_client.py           # Unified LLM client for OpenAI & Ollama
├── main.py                 # Main application with model testing
├── .env.example            # Environment variables template
├── .gitignore              # Git ignore rules
├── pytest.ini              # Pytest configuration
├── tests/
│   └── test_examples.py    # Test cases for both models
└── README.md               # This file
```

## Prerequisites

- Docker
- Docker Compose
- (Optional) Python 3.11+ for local development

## Quick Start

### Primary Run Command (Use This)

```bash
docker compose run -T --rm deepeval python main.py
```

Use `run --rm` for this project because `deepeval` is a one-off task container, not a long-running service for `exec`.

### 1. Setup Environment Variables

Copy `.env.example` to `.env`:

```bash
cp .env.example .env
```

Edit `.env` with your configuration:

```
# OpenAI (optional, required if MODEL_TYPE includes openai)
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_MODEL=gpt-4o-mini,gpt-4.1-mini

# Anthropic (optional, required if MODEL_TYPE includes anthropic)
ANTHROPIC_API_KEY=your_anthropic_api_key_here
ANTHROPIC_MODEL=claude-3-5-haiku-latest

# Ollama (optional, required if MODEL_TYPE includes ollama)
OLLAMA_HOST=http://host.docker.internal:11434
OLLAMA_MODEL=qwen2.5:7b

# CSV list of providers
MODEL_TYPE=openai,anthropic,ollama
```

### 2. Build and Run with Docker Compose

```bash
# Build the image
docker compose build

# Run main application (recommended)
docker compose run -T --rm deepeval python main.py

# Run tests
docker compose run -T --rm deepeval pytest tests/ -v
```

### 3. Pull a Model for Ollama

Once Ollama is running, pull a model:

```bash
# Pull llama2 model (recommended, ~4GB)
docker-compose exec ollama ollama pull llama2

# Or pull a smaller model
docker-compose exec ollama ollama pull neural-chat
docker-compose exec ollama ollama pull mistral
```

### 4. Run the Application

```bash
# Run main application (recommended)
docker compose run -T --rm deepeval python main.py

# Run tests
docker compose run -T --rm deepeval pytest tests/ -v

# Interactive Python
docker compose run -T --rm deepeval python
```

## Configuration

### Model Types

Configure which models to use via `MODEL_TYPE`:

- CSV providers, for example:
  - `openai`
  - `ollama`
  - `anthropic`
  - `openai,ollama`
  - `openai,anthropic,ollama`
- Legacy compatibility: `both` still maps to all providers.

### OpenAI Model Lists

`OPENAI_MODEL` accepts one model name or a CSV list.
When you provide a list, each OpenAI model is evaluated in the same run.

Examples:
- `OPENAI_MODEL=gpt-4o-mini`
- `OPENAI_MODEL=gpt-4o-mini,gpt-4.1-mini`

## DeepEval Features

This project includes setup for:

- **OpenAI Models**: Use GPT-3.5-turbo or other OpenAI models
- **Ollama Models**: Run open-source models locally (llama2, mistral, neural-chat, etc.)
- **Test Cases**: Define LLM test cases with inputs and expected outputs
- **Metrics**: Evaluate LLM outputs using various metrics (Summarization, Faithfulness, Relevance, etc.)
- **Unified Client**: Switch between models with a single interface
- **Embedding Similarity**: Compare model responses to reference texts using local BGE embeddings for semantic similarity scoring

## Using the LLM Client

### Basic Usage

```python
from llm_client import LLMClient

# Initialize client (auto-loads from .env)
client = LLMClient(model_type="both")

# Call both models
responses = client.call("What is Python?")

# Check available models
print(client.available_models())
```

### OpenAI Only

```python
from llm_client import LLMClient

client = LLMClient(model_type="openai", openai_model="gpt-4o-mini,gpt-4.1-mini")
response = client.call_openai("Your prompt here")
print(response.content)
```

### Anthropic Only

```python
from llm_client import LLMClient

client = LLMClient(model_type="anthropic", anthropic_model="claude-3-5-haiku-latest")
responses = client.call("Your prompt here")
print(responses["anthropic"].content)
```

### Ollama Only

```python
from llm_client import LLMClient

client = LLMClient(model_type="ollama", ollama_model="llama2")
response = client.call_ollama("Your prompt here")
print(response.content)
```

### With System Prompts

```python
client = LLMClient(model_type="both")
responses = client.call(
    prompt="Summarize this text",
    system_prompt="You are a helpful assistant"
)
```

## BGE Local Embeddings with IPEX-LLM

This project includes support for **BGE (Base General Embeddings)** with **IPEX-LLM optimization** for efficient local embeddings on CPU.

### Integration with Evaluations

Embedding similarity is automatically computed in `main.py` evaluations when reference texts are provided. The cosine similarity score (EmbedSim) is displayed alongside other metrics in the unified evaluation output, allowing for like-for-like comparison of model responses based on semantic closeness to expected outputs.

Example output table:
```
DeepEval Results (Summarization)
--------------------------------------------------------------------------------------------------------------------------------------------
Model                    Score    Pass   Latency   TTFT      Speed      EmbedSim  Reason
--------------------------------------------------------------------------------------------------------------------------------------------
ollama                   1.000    True   1.03      0.33      52.80      0.978     The score is 1.00 because the re...
--------------------------------------------------------------------------------------------------------------------------------------------
```

### Setup

The embeddings dependencies are included in `requirements.txt`:

```bash
# Install with Docker Compose
docker-compose build

# Or locally
pip install -r requirements.txt
```

### Configuration

Add these to your `.env` file:

```
# BGE Embeddings Configuration (IPEX-LLM optimized)
# Model options:
#   - BAAI/bge-large-en-v1.5 (1024 dimensions, recommended, ~380MB)
#   - BAAI/bge-base-en-v1.5 (768 dimensions, ~220MB)
#   - BAAI/bge-small-en-v1.5 (384 dimensions, faster, ~100MB)
EMBEDDINGS_MODEL=BAAI/bge-large-en-v1.5

# Use IPEX-LLM optimization for CPU inference (significant speedup on Intel CPUs)
EMBEDDINGS_USE_IPEX=True

# Normalize embeddings for similarity search
EMBEDDINGS_NORMALIZE=True
```

### Basic Usage

```python
from embeddings_client import EmbeddingsFactory
from config import Config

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
]
result = embeddings.embed_documents(documents)
print(f"Embedding dimension: {result.dimension}")
print(f"Model: {result.model}")

# Embed a query
query = "What is this about?"
query_embedding = embeddings.embed_query(query)

# Embed in batches for better performance
large_document_list = [f"Document {i}" for i in range(1000)]
batch_result = embeddings.embed_batch(large_document_list, batch_size=32)
```

### Semantic Similarity Example

```python
import numpy as np
from embeddings_client import EmbeddingsFactory

embeddings = EmbeddingsFactory.create_bge_embeddings()

# Documents
documents = [
    "Python is a programming language",
    "Machine learning is about data",
    "Deep learning uses neural networks",
    "Dogs are loyal pets",
    "Cats are independent animals",
]

# Query
query = "What is artificial intelligence?"

# Get embeddings
query_embedding = embeddings.embed_query(query)
doc_result = embeddings.embed_documents(documents)

# Calculate cosine similarity
query_vec = np.array(query_embedding)
for doc, doc_emb in zip(documents, doc_result.embeddings):
    doc_vec = np.array(doc_emb)
    similarity = np.dot(query_vec, doc_vec) / (
        np.linalg.norm(query_vec) * np.linalg.norm(doc_vec)
    )
    print(f"{similarity:.4f} | {doc}")
```

### Run Examples

```bash
# Docker
docker-compose run -T --rm deepeval python embeddings_example.py

# Locally
python embeddings_example.py
```

### Performance Notes

- **IPEX-LLM**: Optimized for Intel CPUs; provides 2-10x speedup on compatible hardware
- **First run**: Model download (100MB-400MB depending on model size)
- **Batch processing**: Use `embed_batch()` for 100+ documents for better throughput
- **Normalized embeddings**: Recommended for semantic search and similarity tasks

## Running Tests

### Test with Both Models

```bash
docker-compose exec deepeval pytest tests/ -v
```

### Test Specific Model

```bash
# Only OpenAI tests
docker-compose exec deepeval pytest tests/test_examples.py::TestOpenAIModels -v

# Only Ollama tests
docker-compose exec deepeval pytest tests/test_examples.py::TestOllamaModels -v
```

## Development

### Local Setup (Optional)

For local development without Docker:

```bash
# Create virtual environment
python -m venv venv

# Activate it (Windows)
venv\Scripts\activate
# Or (macOS/Linux)
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Create .env
cp .env.example .env

# Run the app
python main.py
```

### Local Ollama Setup

Install Ollama locally from https://ollama.ai, then pull a model:

```bash
ollama pull llama2
ollama pull mistral
```

Update `.env`:

```
OLLAMA_HOST=http://localhost:11434
```

## Available Ollama Models

Popular models you can pull:

- `llama2` - Meta's Llama 2 (recommended, ~4GB)
- `mistral` - Mistral 7B (~5GB)
- `neural-chat` - Intel's NeuralChat (~5GB)
- `dolphin-mixtral` - Dolphin 2.6 Mixtral (~26GB)
- `orca-mini` - Small and fast (~2GB)

Pull any model with:

```bash
docker-compose exec ollama ollama pull <model-name>
```

## Example: Running Main Application

```bash
# Build and start services
docker-compose up -d

# Pull a model
docker-compose exec ollama ollama pull llama2

# Run main.py (tests both models)
docker-compose exec deepeval python main.py
```

Output will show:
- Model status report
- Summarization test with both models
- Q&A test with both models
- Creative writing test with both models

## Useful Commands

```bash
# Rebuild after dependency changes
docker-compose build --no-cache

# View running services
docker-compose ps

# Check service logs
docker-compose logs ollama
docker-compose logs deepeval

# Clean up everything
docker-compose down -v

# Run bash in container
docker-compose exec deepeval bash

# List available Ollama models
docker-compose exec ollama ollama list

# Check model details
docker-compose exec ollama ollama show llama2

# Remove all containers
docker-compose down

# Remove containers and volumes
docker-compose down -v
```

## Environment Variables Reference

```
# OpenAI Configuration
OPENAI_API_KEY=your_openai_api_key
OPENAI_MODEL=gpt-4o-mini,gpt-4.1-mini

# Anthropic Configuration
ANTHROPIC_API_KEY=your_anthropic_api_key
ANTHROPIC_MODEL=claude-3-5-haiku-latest

# Ollama Configuration (Docker on Windows/Mac)
OLLAMA_HOST=http://host.docker.internal:11434
OLLAMA_MODEL=qwen2.5:7b

# Model Selection
MODEL_TYPE=openai,ollama     # CSV providers: openai, anthropic, ollama
                              # Legacy: "both" maps to all providers

# DeepEval
DEEPEVAL_TELEMETRY_OPT_OUT=true
```

## Troubleshooting

### Ollama not connecting

```bash
# Check if Ollama container is running
docker-compose ps

# Restart Ollama
docker-compose restart ollama

# Check Ollama logs
docker-compose logs ollama
```

### No models available in Ollama

```bash
# Pull a model
docker-compose exec ollama ollama pull llama2

# List downloaded models
docker-compose exec ollama ollama list
```

### OpenAI API key not working

1. Verify key is correct in `.env`
2. Set properly: `export OPENAI_API_KEY=your_key`
3. Check OpenAI account has credits

### Connection refused

Make sure services are running:

```bash
docker-compose up -d
docker-compose ps
```

## Performance Notes

- **OpenAI**: Faster responses but requires API key and incurs costs
- **Ollama**: Slower but free and runs locally
- **First Ollama run**: Model loading may take 10-30 seconds

## Next Steps

1. Configure both models in `.env`
2. Run `docker-compose up -d` to start services
3. Pull an Ollama model: `docker-compose exec ollama ollama pull llama2`
4. Run tests: `docker-compose exec deepeval pytest tests/ -v`
5. Create your own test cases in `tests/`

## Resources

- [DeepEval Documentation](https://docs.confident-ai.com/)
- [Ollama](https://ollama.ai/)
- [OpenAI API](https://platform.openai.com/)
- [Docker Documentation](https://docs.docker.com/)

## License

MIT

## Support

For issues:
- Check the Troubleshooting section
- Review DeepEval docs: https://docs.confident-ai.com/
- Check Ollama docs: https://ollama.ai/
