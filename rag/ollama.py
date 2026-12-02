"""Minimal client for the Ollama HTTP API."""
from __future__ import annotations

import json
import urllib.error
import urllib.request


class OllamaError(Exception):
    pass


class Ollama:
    def __init__(self, base_url: str, timeout: float = 300):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _post(self, path: str, payload: dict) -> dict:
        req = urllib.request.Request(
            self.base_url + path,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")
            try:
                detail = json.loads(detail).get("error", detail)
            except ValueError:
                pass
            if e.code == 404 and "not found" in str(detail):
                raise OllamaError(f"{detail}. Pull it with: docker compose exec ollama ollama pull {payload.get('model')}") from None
            raise OllamaError(f"Ollama returned {e.code}: {detail}") from None
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            raise OllamaError(f"Could not reach Ollama at {self.base_url}: {e}") from None

    def embed(self, model: str, texts: list[str], batch: int = 32) -> list[list[float]]:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), batch):
            resp = self._post("/api/embed", {"model": model, "input": texts[i:i + batch]})
            vectors.extend(resp["embeddings"])
        return vectors

    def chat(self, model: str, messages: list[dict], temperature: float = 0.2) -> str:
        resp = self._post("/api/chat", {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature},
        })
        return resp["message"]["content"].strip()
