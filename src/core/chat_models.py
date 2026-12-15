"""Chat model shared by attribution and LLM-based slicing."""

import json

import httpx
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from .settings import config

_ollama_url: str | None = None
_context_length: int | None = None
model_cache: dict[str, ChatOllama | ChatOpenAI] = {}


class StrictContextTransport(httpx.HTTPTransport):
    def handle_request(self, request: httpx.Request) -> httpx.Response:
        # The pinned Ollama SDK does not expose these top-level API fields.
        if request.url.path.endswith("/api/chat"):
            payload = json.loads(request.content)
            payload.update(truncate=False, shift=False)
            headers = request.headers.copy()
            headers.pop("content-length", None)
            request = httpx.Request(
                request.method, request.url, headers=headers, json=payload,
                extensions=request.extensions,
            )
        return super().handle_request(request)


def configure_ollama(url: str, context_length: int) -> None:
    global _ollama_url, _context_length
    _ollama_url = url
    _context_length = context_length
    model_cache.clear()


def configure_openai(model_name: str, base_url: str, api_key: str) -> None:
    global _ollama_url, _context_length
    _ollama_url = _context_length = None
    model_cache.clear()
    model_cache[model_name] = ChatOpenAI(
        model=model_name,
        temperature=config.model_temperature,
        api_key=api_key,
        base_url=base_url,
        use_responses_api=False,
    )


def get_chat_model(model_name: str) -> ChatOllama | ChatOpenAI:
    if model_name in model_cache:
        return model_cache[model_name]
    if _ollama_url is None or _context_length is None:
        raise RuntimeError("Configure the chat model before creating methods")
    model_cache[model_name] = ChatOllama(
        model=model_name,
        base_url=_ollama_url,
        temperature=config.model_temperature,
        seed=42,
        reasoning=False,
        num_ctx=_context_length,
        num_predict=256 if model_name.startswith("qwen3:") else None,
        sync_client_kwargs={"transport": StrictContextTransport()},
    )
    return model_cache[model_name]
