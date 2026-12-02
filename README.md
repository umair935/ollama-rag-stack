# ollama-rag-stack

Ask questions about your own PDFs and notes, and get answers with page references, using a language model that runs entirely on your machine. Nothing is sent to a cloud API.

[![CI](https://github.com/umair935/ollama-rag-stack/actions/workflows/ci.yml/badge.svg)](https://github.com/umair935/ollama-rag-stack/actions/workflows/ci.yml)
![Docker Compose](https://img.shields.io/badge/Docker%20Compose-2496ED?style=flat&logo=docker&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-000000?style=flat&logo=ollama&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=flat&logo=python&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-003B57?style=flat&logo=sqlite&logoColor=white)

## Quick start

```bash
git clone https://github.com/umair935/ollama-rag-stack
cd ollama-rag-stack
cp .env.example .env
docker compose up -d --build
```

The first start downloads the models (about 2.3 GB for the defaults), so give it a few minutes. Then open http://localhost:8000, drop in a PDF and ask a question.

## What it does

- Upload PDF, TXT or Markdown files from the browser or the API
- Text is split into overlapping chunks on paragraph and sentence boundaries, with page numbers kept
- Chunks are embedded with an Ollama embedding model and stored in SQLite
- A question is embedded, the closest passages are found by cosine similarity, and only those passages go to the chat model
- The model is told to answer only from the passages and cite them as [1], [2]; the UI shows each cited passage with its document and page
- Questions that match nothing in your documents are answered with "not found" without calling the model at all
- Light and dark UI, no build step

## Architecture

```
browser ──> api (Python, port 8000) ──> Ollama (embeddings + chat)
                 │
                 └── SQLite: documents, chunks, embeddings (Docker volume)

pull-models: one-shot container that downloads the models before the API starts
```

The API uses only the Python standard library plus `pypdf` for PDF text. Search is a brute-force cosine scan, which is plenty for a personal library of a few thousand chunks and keeps the stack free of a separate vector database.

## API

| Method | Path | Body | Returns |
|---|---|---|---|
| `POST` | `/documents?name=file.pdf` | raw file bytes | `{id, name, pages, chunks}` |
| `GET` | `/documents` | | list of documents |
| `DELETE` | `/documents/{id}` | | `{deleted}` |
| `POST` | `/ask` | `{"question": "...", "top_k": 4}` | `{answer, sources: [{n, document, page, score, text}]}` |
| `GET` | `/health` | | models in use |

```bash
curl -X POST "localhost:8000/documents?name=handbook.pdf" --data-binary @handbook.pdf
curl -X POST localhost:8000/ask -H 'Content-Type: application/json' -d '{"question": "How much annual leave do I get?"}'
```

## Configuration

Set in `.env`:

| Variable | Default | Notes |
|---|---|---|
| `EMBED_MODEL` | `nomic-embed-text` | Changing it later means re-uploading documents; old ones are skipped in search |
| `CHAT_MODEL` | `llama3.2:3b` | Needs about 4 GB of free RAM. `qwen2.5:1.5b` for smaller machines, `llama3.1:8b` with a GPU |
| `TOP_K` | `4` | Passages sent to the model per question |
| `MIN_SCORE` | `0.2` | Passages below this similarity are ignored |
| `MAX_UPLOAD_MB` | `25` | Upload size limit |

To use an NVIDIA GPU, uncomment the `deploy` block in `docker-compose.yml`.

## Limitations

- Scanned PDFs without a text layer are rejected; there is no OCR.
- Small local models can still get details wrong. Check the cited passages, which is why they are shown.

## Development

```bash
pip install -r requirements.txt
python -m unittest -v
```

Unit tests cover chunking, PDF extraction, search, the prompt and every API route against a fake Ollama server. In CI, a second job starts the real stack with small models (`all-minilm` and `qwen2.5:0.5b`), uploads a sample handbook and checks that the right passage is retrieved and an answer comes back.

## License

MIT
