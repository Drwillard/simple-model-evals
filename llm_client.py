"""
LLM Client abstraction for OpenAI, Ollama, and Anthropic models
"""

import os
import time
import json
from enum import Enum
from typing import Optional, Set
from openai import OpenAI
import requests
from pydantic import BaseModel


class ModelType(str, Enum):
    """Supported model types"""
    OPENAI = "openai"
    OLLAMA = "ollama"
    ANTHROPIC = "anthropic"
    BOTH = "both"


class ModelResponse(BaseModel):
    """Standard response model"""
    content: str
    model: str
    model_type: str
    latency_seconds: float
    ttft_seconds: float
    output_tokens: int
    tokens_per_second: float


class LLMClient:
    """Unified LLM client for OpenAI, Ollama, and Anthropic"""

    def __init__(
        self,
        model_type: str = "both",
        openai_api_key: Optional[str] = None,
        openai_model: str = "gpt-3.5-turbo",
        anthropic_api_key: Optional[str] = None,
        anthropic_model: str = "claude-3-5-haiku-latest",
        ollama_host: Optional[str] = None,
        ollama_model: str = "llama2",
    ):
        """
        Initialize LLM client

        Args:
            model_type: "openai", "ollama", "anthropic", or "both"
            openai_api_key: OpenAI API key
            openai_model: OpenAI model name
            anthropic_api_key: Anthropic API key
            anthropic_model: Anthropic model name
            ollama_host: Ollama API host
            ollama_model: Ollama model name
        """
        self.model_type = model_type
        self.openai_models = self._parse_csv_values(openai_model)
        self.openai_model = self.openai_models[0]
        self.anthropic_model = anthropic_model
        self.ollama_model = ollama_model
        self.ollama_host = ollama_host or os.getenv(
            "OLLAMA_HOST", "http://localhost:11434"
        )

        # Initialize OpenAI client
        api_key = openai_api_key or os.getenv("OPENAI_API_KEY")
        if api_key:
            self.openai_client = OpenAI(api_key=api_key)
        else:
            self.openai_client = None

        anthropic_key = anthropic_api_key or os.getenv("ANTHROPIC_API_KEY")
        self.anthropic_client = None
        self.anthropic_client_error = None
        if anthropic_key:
            try:
                from anthropic import Anthropic  # Imported lazily for optional dependency
                self.anthropic_client = Anthropic(api_key=anthropic_key)
            except ImportError:
                self.anthropic_client_error = (
                    "Anthropic SDK not installed. Install requirements and rebuild container."
                )

    @staticmethod
    def _parse_target_providers(model_type: str) -> Set[str]:
        """
        Parse provider selection from MODEL_TYPE.

        Supports:
        - single value: "openai"
        - csv list: "openai,anthropic,ollama"
        - legacy value: "both" (mapped to all providers)
        """
        raw = (model_type or "openai").strip().lower()
        if raw == "both":
            return {"openai", "anthropic", "ollama"}

        allowed = {"openai", "anthropic", "ollama"}
        selected = {item.strip() for item in raw.split(",") if item.strip()}
        selected = {item for item in selected if item in allowed}
        if not selected:
            return {"openai"}
        return selected

    @staticmethod
    def _parse_csv_values(values: str) -> list[str]:
        items = [v.strip() for v in (values or "").split(",") if v.strip()]
        return items if items else ["gpt-3.5-turbo"]

    def call_anthropic(self, prompt: str, system_prompt: Optional[str] = None) -> ModelResponse:
        """Call Anthropic model"""
        if self.anthropic_client_error:
            raise ValueError(self.anthropic_client_error)
        if not self.anthropic_client:
            raise ValueError("Anthropic API key not configured")

        try:
            started_at = time.perf_counter()
            response = self.anthropic_client.messages.create(
                model=self.anthropic_model,
                max_tokens=1024,
                system=system_prompt if system_prompt else None,
                messages=[{"role": "user", "content": prompt}],
            )
            ended_at = time.perf_counter()
            content_parts = []
            for block in response.content:
                text = getattr(block, "text", None)
                if text:
                    content_parts.append(text)
            content = "\n".join(content_parts).strip()
            latency = ended_at - started_at
            output_tokens = max(1, len(content.split())) if content else 0
            ttft = latency
            tokens_per_second = output_tokens / max(latency, 1e-6) if output_tokens else 0.0

            return ModelResponse(
                content=content,
                model=self.anthropic_model,
                model_type="anthropic",
                latency_seconds=latency,
                ttft_seconds=ttft,
                output_tokens=output_tokens,
                tokens_per_second=tokens_per_second,
            )
        except Exception as e:
            raise ValueError(f"Error calling Anthropic: {e}")

    def call_openai(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        model: Optional[str] = None,
    ) -> ModelResponse:
        """Call OpenAI model"""
        if not self.openai_client:
            raise ValueError("OpenAI API key not configured")

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        target_model = model or self.openai_model
        started_at = time.perf_counter()
        first_token_at = None
        parts = []
        response = self.openai_client.chat.completions.create(
            model=target_model,
            messages=messages,
            temperature=0.7,
            stream=True,
        )
        for chunk in response:
            delta = chunk.choices[0].delta.content if chunk.choices else None
            if delta:
                if first_token_at is None:
                    first_token_at = time.perf_counter()
                parts.append(delta)
        ended_at = time.perf_counter()
        content = "".join(parts).strip()
        latency = ended_at - started_at
        ttft = (first_token_at - started_at) if first_token_at is not None else latency
        output_tokens = max(1, len(content.split())) if content else 0
        generation_window = max(ended_at - (first_token_at or started_at), 1e-6)
        tokens_per_second = output_tokens / generation_window if output_tokens else 0.0

        return ModelResponse(
            content=content,
            model=target_model,
            model_type="openai",
            latency_seconds=latency,
            ttft_seconds=ttft,
            output_tokens=output_tokens,
            tokens_per_second=tokens_per_second,
        )

    def call_ollama(self, prompt: str, system_prompt: Optional[str] = None) -> ModelResponse:
        """Call Ollama model"""
        try:
            # Test connection first
            requests.get(f"{self.ollama_host}/api/tags", timeout=5)
        except requests.exceptions.RequestException as e:
            raise ValueError(
                f"Cannot connect to Ollama at {self.ollama_host}. "
                f"Make sure Ollama is running. Error: {e}"
            )

        full_prompt = ""
        if system_prompt:
            full_prompt = f"[SYSTEM]\n{system_prompt}\n\n[USER]\n{prompt}"
        else:
            full_prompt = prompt

        url = f"{self.ollama_host}/api/generate"
        data = {
            "model": self.ollama_model,
            "prompt": full_prompt,
            "stream": True,
        }

        try:
            started_at = time.perf_counter()
            first_token_at = None
            parts = []
            response = requests.post(url, json=data, timeout=120, stream=True)
            response.raise_for_status()
            for line in response.iter_lines(decode_unicode=True):
                if not line:
                    continue
                row = json.loads(line)
                token = row.get("response", "")
                if token:
                    if first_token_at is None:
                        first_token_at = time.perf_counter()
                    parts.append(token)
                if row.get("done"):
                    break
            ended_at = time.perf_counter()
            content = "".join(parts).strip()
            latency = ended_at - started_at
            ttft = (first_token_at - started_at) if first_token_at is not None else latency
            output_tokens = max(1, len(content.split())) if content else 0
            generation_window = max(ended_at - (first_token_at or started_at), 1e-6)
            tokens_per_second = output_tokens / generation_window if output_tokens else 0.0

            return ModelResponse(
                content=content,
                model=self.ollama_model,
                model_type="ollama",
                latency_seconds=latency,
                ttft_seconds=ttft,
                output_tokens=output_tokens,
                tokens_per_second=tokens_per_second,
            )
        except requests.exceptions.HTTPError as e:
            # Include Ollama's response body to make model/tag errors actionable.
            body = e.response.text if e.response is not None else ""
            raise ValueError(f"Error calling Ollama: {e}. Response: {body}")
        except requests.exceptions.RequestException as e:
            raise ValueError(f"Error calling Ollama: {e}")

    def call(
        self, prompt: str, system_prompt: Optional[str] = None, model_type: Optional[str] = None
    ) -> dict:
        """
        Call LLM model(s)

        Args:
            prompt: User prompt
            system_prompt: Optional system prompt
            model_type: Override default model type

        Returns:
            Dictionary with responses from requested models
        """
        target_type = model_type or self.model_type
        target_providers = self._parse_target_providers(target_type)
        results = {}

        if "openai" in target_providers:
            if self.openai_client:
                for model_name in self.openai_models:
                    result_key = f"openai:{model_name}"
                    try:
                        results[result_key] = self.call_openai(
                            prompt,
                            system_prompt,
                            model=model_name,
                        )
                    except ValueError as e:
                        results[result_key] = {"error": str(e)}
            else:
                results["openai"] = {"error": "OpenAI API key not configured"}

        if "anthropic" in target_providers:
            if self.anthropic_client or self.anthropic_client_error:
                try:
                    results["anthropic"] = self.call_anthropic(prompt, system_prompt)
                except ValueError as e:
                    results["anthropic"] = {"error": str(e)}
            else:
                results["anthropic"] = {"error": "Anthropic API key not configured"}

        if "ollama" in target_providers:
            try:
                results["ollama"] = self.call_ollama(prompt, system_prompt)
            except ValueError as e:
                results["ollama"] = {"error": str(e)}

        return results

    def available_models(self) -> dict:
        """Get information about available models"""
        models = {}

        if self.openai_client:
            models["openai"] = {
                "model": self.openai_model,
                "models": self.openai_models,
                "configured": True,
            }
        else:
            models["openai"] = {
                "model": self.openai_model,
                "models": self.openai_models,
                "configured": False,
                "reason": "API key not set",
            }

        if self.anthropic_client:
            models["anthropic"] = {
                "model": self.anthropic_model,
                "configured": True,
            }
        else:
            models["anthropic"] = {
                "model": self.anthropic_model,
                "configured": False,
                "reason": self.anthropic_client_error or "API key not set",
            }

        try:
            response = requests.get(f"{self.ollama_host}/api/tags", timeout=5)
            response.raise_for_status()
            ollama_models = response.json().get("models", [])
            models["ollama"] = {
                "host": self.ollama_host,
                "configured": True,
                "available_models": [m["name"] for m in ollama_models],
                "selected": self.ollama_model,
            }
        except requests.exceptions.RequestException as e:
            models["ollama"] = {
                "host": self.ollama_host,
                "configured": False,
                "reason": f"Cannot connect: {str(e)}",
            }

        return models
