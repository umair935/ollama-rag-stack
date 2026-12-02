"""HTTP API and web UI. Standard library only."""
from __future__ import annotations

import json
import logging
import os
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from .chunking import UnsupportedFile
from .ollama import OllamaError
from .pipeline import Pipeline, Settings

log = logging.getLogger("rag")
INDEX = (Path(__file__).parent / "static" / "index.html").read_bytes()
SAFE_NAME = re.compile(r"[^\w.\- ()]+")


def make_handler(pipeline: Pipeline):
    max_bytes = pipeline.s.max_upload_mb * 1024 * 1024

    class Handler(BaseHTTPRequestHandler):
        server_version = "ollama-rag"

        def log_message(self, fmt, *args):
            log.info("%s %s", self.address_string(), fmt % args)

        def _json(self, code: int, payload) -> None:
            body = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _error(self, code: int, message: str) -> None:
            self._json(code, {"error": message})

        def _body(self) -> bytes | None:
            length = int(self.headers.get("Content-Length") or 0)
            if length > max_bytes:
                self._error(413, f"File is larger than {pipeline.s.max_upload_mb} MB.")
                return None
            return self.rfile.read(length)

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/":
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(INDEX)))
                self.end_headers()
                self.wfile.write(INDEX)
            elif path == "/health":
                self._json(200, {"status": "ok", "embed_model": pipeline.s.embed_model,
                                 "chat_model": pipeline.s.chat_model})
            elif path == "/documents":
                self._json(200, pipeline.store.documents())
            else:
                self._error(404, "Not found")

        def do_POST(self):
            url = urlparse(self.path)
            if url.path == "/documents":
                name = SAFE_NAME.sub("_", unquote(parse_qs(url.query).get("name", [""])[0])).strip()
                if not name:
                    return self._error(400, "Pass the file name as ?name=report.pdf")
                data = self._body()
                if data is None:
                    return
                if not data:
                    return self._error(400, "The file is empty.")
                try:
                    return self._json(201, pipeline.ingest(name, data))
                except (UnsupportedFile, ValueError) as e:
                    return self._error(400, str(e))
                except OllamaError as e:
                    return self._error(502, str(e))
            if url.path == "/ask":
                raw = self._body()
                if raw is None:
                    return
                try:
                    payload = json.loads(raw or b"{}")
                    question = str(payload.get("question", ""))
                    top_k = payload.get("top_k")
                    top_k = int(top_k) if top_k is not None else None
                except (ValueError, TypeError):
                    return self._error(400, 'Send JSON like {"question": "..."}')
                try:
                    return self._json(200, pipeline.ask(question, top_k))
                except ValueError as e:
                    return self._error(400, str(e))
                except OllamaError as e:
                    return self._error(502, str(e))
            self._error(404, "Not found")

        def do_DELETE(self):
            m = re.fullmatch(r"/documents/([0-9a-f]+)", urlparse(self.path).path)
            if not m:
                return self._error(404, "Not found")
            if pipeline.store.delete_document(m.group(1)):
                return self._json(200, {"deleted": m.group(1)})
            self._error(404, "No such document")

    return Handler


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = Settings.from_env()
    pipeline = Pipeline(settings)
    port = int(os.environ.get("PORT", "8000"))
    log.info("Serving on :%d (embed=%s, chat=%s, ollama=%s)", port, settings.embed_model,
             settings.chat_model, settings.ollama_url)
    ThreadingHTTPServer(("0.0.0.0", port), make_handler(pipeline)).serve_forever()
