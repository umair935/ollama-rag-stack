import hashlib
import json
import math
import re
import threading
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from rag.chunking import Page, UnsupportedFile, chunk_pages, extract_pages, normalize
from rag.ollama import Ollama, OllamaError
from rag.pipeline import Pipeline, Settings, build_messages
from rag.server import make_handler
from rag.store import Store

DIM = 128


def fake_embedding(text: str) -> list[float]:
    """Deterministic bag-of-words vector so related texts score higher."""
    v = [0.0] * DIM
    for word in re.findall(r"[a-z]+", text.lower()):
        if len(word) > 2:
            v[int(hashlib.md5(word.encode()).hexdigest(), 16) % DIM] += 1.0
    return v


class FakeOllama(BaseHTTPRequestHandler):
    chats: list = []

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if body.get("model") == "missing-model":
            return self._send(404, {"error": f"model \"{body['model']}\" not found, try pulling it first"})
        if self.path == "/api/embed":
            return self._send(200, {"embeddings": [fake_embedding(t) for t in body["input"]]})
        if self.path == "/api/chat":
            FakeOllama.chats.append(body)
            return self._send(200, {"message": {"role": "assistant", "content": "The budget is 2 million rupees [1]."}})
        self._send(404, {"error": "not found"})

    def _send(self, code, payload):
        data = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def tiny_pdf(lines: list[str]) -> bytes:
    """Build a one-page PDF with the given lines of text, no libraries needed."""
    stream = "BT /F1 12 Tf 72 720 Td 14 TL " + " ".join(f"({l}) Tj T*" for l in lines) + " ET"
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = b"%PDF-1.4\n"
    offsets = []
    for i, obj in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{obj}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += "".join(f"{o:010d} 00000 n \n" for o in offsets).encode()
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return out


class ChunkingTests(unittest.TestCase):
    def test_normalize_rejoins_hyphenated_words(self):
        self.assertEqual(normalize("infra-\nstructure  is   here\n\n\n\nnext"), "infrastructure is here\n\nnext")

    def test_chunks_respect_size_and_overlap(self):
        text = " ".join(f"Sentence number {i} talks about topic {i}." for i in range(200))
        chunks = chunk_pages([Page(1, text)], size=300, overlap=60)
        self.assertTrue(all(len(c.text) <= 300 + 60 for c in chunks))
        self.assertGreater(len(chunks), 10)
        # consecutive chunks share some words
        self.assertTrue(set(chunks[0].text.split()[-4:]) & set(chunks[1].text.split()))

    def test_page_numbers_are_kept(self):
        chunks = chunk_pages([Page(1, "alpha"), Page(2, ""), Page(3, "gamma")])
        self.assertEqual([(c.page, c.text) for c in chunks], [(1, "alpha"), (3, "gamma")])

    def test_unsupported_file(self):
        with self.assertRaises(UnsupportedFile):
            extract_pages("photo.jpg", b"...")

    def test_pdf_extraction(self):
        pages = extract_pages("plan.pdf", tiny_pdf(["Project budget is 2 million rupees", "Deadline is March"]))
        self.assertEqual(len(pages), 1)
        self.assertIn("budget", pages[0].text)

    def test_broken_pdf(self):
        with self.assertRaises(UnsupportedFile):
            extract_pages("bad.pdf", b"%PDF-1.4 not really")


class StoreTests(unittest.TestCase):
    def test_search_ranks_by_similarity_and_delete_cascades(self):
        from rag.chunking import Chunk
        s = Store(":memory:")
        chunks = [Chunk(1, "cats purr"), Chunk(2, "dogs bark loudly"), Chunk(3, "taxes are due")]
        doc = s.add_document("pets.txt", 3, chunks, [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "m")
        hits = s.search([0.1, 0.9, 0.0], top_k=2)
        self.assertEqual([h.page for h in hits], [2, 1])
        self.assertAlmostEqual(hits[0].score, 0.9 / math.sqrt(0.82), places=4)
        self.assertEqual(s.search([1, 0, 0], embed_model="other"), [])
        self.assertTrue(s.delete_document(doc))
        self.assertEqual(s.search([1, 0, 0]), [])
        s.close()


class PromptTests(unittest.TestCase):
    def test_messages_number_the_passages(self):
        from rag.store import Hit
        msgs = build_messages("When?", [Hit("d", "plan.pdf", 4, "Deadline is March", 0.9)])
        self.assertEqual(msgs[0]["role"], "system")
        self.assertIn("[1] (plan.pdf, page 4)\nDeadline is March", msgs[1]["content"])
        self.assertTrue(msgs[1]["content"].endswith("Question: When?"))


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ollama = ThreadingHTTPServer(("127.0.0.1", 0), FakeOllama)
        threading.Thread(target=cls.ollama.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.ollama.shutdown()
        cls.ollama.server_close()

    def setUp(self):
        settings = Settings(ollama_url=f"http://127.0.0.1:{self.ollama.server_address[1]}",
                            embed_model="fake-embed", chat_model="fake-chat", db_path=":memory:", max_upload_mb=1)
        self.pipeline = Pipeline(settings)
        self.api = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.pipeline))
        threading.Thread(target=self.api.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.api.server_address[1]}"
        FakeOllama.chats.clear()

    def tearDown(self):
        self.api.shutdown()
        self.api.server_close()
        self.pipeline.store.close()

    def call(self, method, path, body=None, headers=None):
        data = body if isinstance(body, bytes) or body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.base + path, data=data, method=method, headers=headers or {})
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def test_upload_ask_and_delete(self):
        code, doc = self.call("POST", "/documents?name=plan.pdf",
                              tiny_pdf(["The project budget is 2 million rupees.", "Launch is planned for March."]))
        self.assertEqual(code, 201, doc)
        self.assertEqual(doc["pages"], 1)
        self.call("POST", "/documents?name=notes.txt", b"Lunch menu: biryani on Friday and daal on Monday.")

        code, docs = self.call("GET", "/documents")
        self.assertEqual({d["name"] for d in docs}, {"plan.pdf", "notes.txt"})

        code, r = self.call("POST", "/ask", {"question": "What is the project budget?"})
        self.assertEqual(code, 200, r)
        self.assertIn("[1]", r["answer"])
        self.assertEqual(r["sources"][0]["document"], "plan.pdf")
        self.assertIn("2 million", FakeOllama.chats[-1]["messages"][1]["content"])
        self.assertEqual(FakeOllama.chats[-1]["model"], "fake-chat")

        code, _ = self.call("DELETE", f"/documents/{doc['id']}")
        self.assertEqual(code, 200)
        code, _ = self.call("DELETE", f"/documents/{doc['id']}")
        self.assertEqual(code, 404)

    def test_unrelated_question_does_not_call_the_model(self):
        self.call("POST", "/documents?name=notes.txt", b"Lunch menu: biryani on Friday.")
        code, r = self.call("POST", "/ask", {"question": "kubernetes ingress controller"})
        self.assertEqual(code, 200)
        self.assertEqual(r["sources"], [])
        self.assertEqual(FakeOllama.chats, [])

    def test_no_documents_yet(self):
        code, r = self.call("POST", "/ask", {"question": "anything"})
        self.assertIn("No documents yet", r["answer"])

    def test_validation(self):
        self.assertEqual(self.call("POST", "/documents", b"x")[0], 400)
        self.assertEqual(self.call("POST", "/documents?name=a.exe", b"x")[0], 400)
        self.assertEqual(self.call("POST", "/documents?name=big.txt", b"a" * (1024 * 1024 + 1))[0], 413)
        self.assertEqual(self.call("POST", "/ask", b"not json")[0], 400)
        self.assertEqual(self.call("POST", "/ask", {"question": "  "})[0], 400)

    def test_index_page_and_health(self):
        with urllib.request.urlopen(self.base + "/") as r:
            self.assertIn(b"Ask your documents", r.read())
        code, h = self.call("GET", "/health")
        self.assertEqual(h["chat_model"], "fake-chat")

    def test_missing_model_message(self):
        client = Ollama(f"http://127.0.0.1:{self.ollama.server_address[1]}")
        with self.assertRaises(OllamaError) as ctx:
            client.embed("missing-model", ["hi"])
        self.assertIn("ollama pull missing-model", str(ctx.exception))

    def test_ollama_down(self):
        with self.assertRaises(OllamaError) as ctx:
            Ollama("http://127.0.0.1:1", timeout=2).chat("m", [])
        self.assertIn("Could not reach Ollama", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
