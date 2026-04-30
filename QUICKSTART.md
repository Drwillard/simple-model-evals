"""
Quick Start Guide for DeepEval with OpenAI and Ollama
"""

# QUICK START

## Primary Command (Use This)
```bash
docker compose run -T --rm deepeval python main.py
```

## 1. Initialize Project
```bash
python setup.py
```

## 2. Configure Models
Edit `.env`:
```
OPENAI_API_KEY=your_key_here
OLLAMA_HOST=http://ollama:11434
OLLAMA_MODEL=llama2
MODEL_TYPE=both
```

## 3. Start Services
```bash
docker compose build
```

## 4. Pull Ollama Model
```bash
docker-compose exec ollama ollama pull llama2
```

## 5. Run Tests
```bash
docker compose run -T --rm deepeval python main.py
docker compose run -T --rm deepeval pytest tests/ -v
```

---

# PROJECT STRUCTURE

## New Files Added

### Core Application Files
- `llm_client.py` - Unified LLM client for OpenAI and Ollama
- `config.py` - Configuration management
- `setup.py` - Automated setup script
- `main.py` - Example application with multi-model testing

### Test Files
- `tests/test_examples.py` - Test cases for both models

### Configuration Files
- `docker-compose.yml` - Updated with Ollama service
- `.env.example` - Updated with both model configs
- `requirements.txt` - Added ollama and httpx packages

### Documentation
- `README.md` - Comprehensive guide for both models

---

# USING THE LLM CLIENT

## Import and Initialize
```python
from llm_client import LLMClient

# Auto-load from .env
client = LLMClient(model_type="both")
```

## Test Both Models
```python
responses = client.call("What is machine learning?")
# Returns: {"openai": ModelResponse, "ollama": ModelResponse}
```

## Test Single Model
```python
# OpenAI only
response = client.call_openai("Your prompt")

# Ollama only
response = client.call_ollama("Your prompt")
```

## Check Model Status
```python
models = client.available_models()
# Shows which models are configured and available
```

---

# COMMON COMMANDS

## Docker Management
```bash
# Build
docker-compose build

# Start (background)
docker-compose up -d

# View logs
docker-compose logs -f deepeval
docker-compose logs -f ollama

# Stop
docker-compose down
```

## Ollama Operations
```bash
# List available models
docker-compose exec ollama ollama list

# Pull a model
docker-compose exec ollama ollama pull mistral

# Pull smaller model
docker-compose exec ollama ollama pull neural-chat

# Delete a model
docker-compose exec ollama ollama rm llama2
```

## Run Application
```bash
# Main app
docker-compose exec deepeval python main.py

# Tests
docker-compose exec deepeval pytest tests/ -v

# Specific test class
docker-compose exec deepeval pytest tests/test_examples.py::TestOpenAIModels -v

# Interactive shell
docker-compose exec deepeval bash

# Python REPL
docker-compose exec deepeval python
```

---

# AVAILABLE OLLAMA MODELS

## Recommended
- `llama2` - Meta's Llama 2 (4GB) - Balanced
- `mistral` - Mistral 7B (5GB) - Fast and capable
- `neural-chat` - Intel NeuralChat (5GB) - Conversational

## Other Options
- `orca-mini` - Small and fast (2GB)
- `dolphin-mixtral` - More capable (26GB)
- `vicuna` - Strong instruction following

Pull with: `docker-compose exec ollama ollama pull <model-name>`

---

# TROUBLESHOOTING

## Services not starting
```bash
docker-compose down -v
docker-compose up -d
```

## Ollama not responding
```bash
docker-compose logs ollama
docker-compose restart ollama
```

## No models available in Ollama
```bash
docker-compose exec ollama ollama pull llama2
docker-compose exec ollama ollama list
```

## OpenAI API errors
- Check API key in `.env`
- Verify account has credits
- Check API key is not expired

## Python import errors
```bash
docker-compose exec deepeval pip install -r requirements.txt
```

---

# EXAMPLE: Creating Custom Tests

## Basic Test
```python
from llm_client import LLMClient

client = LLMClient()
response = client.call("Your prompt here")

for model, resp in response.items():
    if "error" not in resp:
        print(f"{model}: {resp.content}")
```

## With System Prompt
```python
responses = client.call(
    prompt="Translate to Spanish: Hello",
    system_prompt="You are a professional translator"
)
```

## DeepEval Integration
```python
from deepeval.test_case import LLMTestCase
from deepeval.metrics import AnswerRelevancy
from llm_client import LLMClient

client = LLMClient()
response = client.call("What is Python?")

test_case = LLMTestCase(
    input="What is Python?",
    actual_output=response["openai"].content
)

metric = AnswerRelevancy()
# metric.measure(test_case)
```

---

# NEXT STEPS

1. ✅ Run setup.py
2. ✅ Configure .env
3. ✅ Start services
4. ✅ Pull Ollama model
5. ⭐ Run main.py to test both models
6. ⭐ Create custom test cases
7. ⭐ Integrate with DeepEval metrics

---

# RESOURCES

- DeepEval: https://docs.confident-ai.com/
- Ollama: https://ollama.ai/
- OpenAI API: https://platform.openai.com/
- Docker: https://docs.docker.com/
