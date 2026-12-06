"""Interface for querying remote or network-local (Ollama) LLMs."""

import json
import os
from urllib import error, request

OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://192.168.1.249:11434")
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_OLLAMA_MODEL = "devstral:24b"


def _ollama_request(endpoint, payload=None, timeout=300):
    """Send a JSON GET or POST request to the Ollama HTTP API."""
    url = f"{OLLAMA_BASE_URL.rstrip('/')}{endpoint}"
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"

    req = request.Request(url, data=data, headers=headers)
    try:
        with request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except error.HTTPError as http_err:
        err_text = http_err.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {http_err.code}: {err_text}") from http_err

    if isinstance(body, dict) and "error" in body:
        raise RuntimeError(body["error"])
    return body


def _ensure_ollama_model(model):
    """Check if the model is available on the Ollama server; pull it if not."""
    tags_data = _ollama_request("/api/tags", timeout=10)
    available = {m.get("name") for m in tags_data.get("models", [])}
    is_present = model in available or (
        ":" not in model and f"{model}:latest" in available
    )
    if not is_present:
        print(f"Model '{model}' not found on Ollama server; pulling...")
        _ollama_request(
            "/api/pull",
            payload={"model": model, "stream": False},
            timeout=1800,
        )


def query_llm(prompt, model=None, local_model=False, system_prompt=None):
    """Wrapper function to call either OpenAI or the network Ollama instance."""
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    if local_model:
        target_model = model or DEFAULT_OLLAMA_MODEL
        try:
            _ensure_ollama_model(target_model)
            response = _ollama_request(
                "/api/chat",
                payload={
                    "model": target_model,
                    "messages": messages,
                    "stream": False,
                    "options": {"temperature": 0.0},
                },
            )
            return response["message"]["content"]
        except (error.URLError, RuntimeError, KeyError, ValueError, TimeoutError) as exc:
            print(f"Ollama API Error: {exc}")
            return ""

    target_model = model or DEFAULT_OPENAI_MODEL
    try:
        from openai import OpenAI  # pylint: disable=import-outside-toplevel

        client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
        response = client.chat.completions.create(
            model=target_model,
            messages=messages,
            temperature=0.0,  # 0.0 forces the model to be as deterministic as possible
        )
        return response.choices[0].message.content
    except Exception as exc:
        print(f"API Error: {exc}")
        return ""
