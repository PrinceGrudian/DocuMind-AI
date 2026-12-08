# DocuMind AI

DocuMind AI is a chat-first AI assistant with separate Normal Chat and Document
Chat modes. Normal Chat answers general questions using the configured Qwen model.
Document Chat retrieves page-grounded passages from uploaded PDF and UTF-8 TXT
files and cites the source documents. The application uses FastAPI, Streamlit,
SQLite, ChromaDB, Sentence Transformers, and a configurable Hugging Face causal
language model.

The default generation candidate is `Qwen/Qwen2.5-3B-Instruct`; the embedding model
is `sentence-transformers/all-MiniLM-L6-v2`. Models are not downloaded at process
startup. The first upload/index or chat operation can download model files from
Hugging Face if they are not already cached. No paid API is used.

## Requirements

- Python 3.12
- Internet access for the first model download (or pre-populated Hugging Face cache)
- CPU is supported; CUDA is used when `DOCUMIND_MODEL_DEVICE=auto` and available
- A writable project data directory

## Windows setup

From the project directory in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Optional configuration can be supplied through environment variables or a local
`.env` file. Do not commit credentials or API keys.

For CUDA, install the PyTorch build appropriate for the installed CUDA runtime using
the official PyTorch installation selector, then install the remaining project
requirements. CPU inference needs no external API key.

## Run locally

Start the backend in one PowerShell window:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --reload
```

Start the dashboard in another:

```powershell
$env:DOCUMIND_API_URL = "http://127.0.0.1:8000"
.\.venv\Scripts\python.exe -m streamlit run frontend\app.py
```

The chat interface opens at `http://localhost:8501`. The API is at
`http://localhost:8000`; interactive API documentation is at `/docs`. The
frontend backend URL is configurable with `DOCUMIND_API_URL` or in its sidebar.
It has no hard-coded deployment endpoint.

## API

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | API liveness |
| `GET` | `/model-info` | Configured models and lazy-load state |
| `POST` | `/documents/upload` | Validate, extract, chunk, embed, and index a PDF/TXT file |
| `GET` | `/documents` | List stored document metadata and indexing status |
| `POST` | `/documents/{document_id}/index` | Retry indexing a previously extracted document |
| `DELETE` | `/documents/{document_id}` | Remove the original, page text, metadata, and vectors |
| `POST` | `/chat` | Retrieve evidence and generate a grounded answer |
| `GET` | `/conversations` | List or search persisted conversation titles |
| `POST` | `/conversations` | Create a normal or document chat |
| `GET` | `/conversations/{conversation_id}` | Retrieve a conversation and its messages |
| `PATCH` | `/conversations/{conversation_id}` | Rename a conversation or update its mode/documents |
| `DELETE` | `/conversations/{conversation_id}` | Delete a conversation and its messages |
| `POST` | `/conversations/{conversation_id}/messages` | Generate and persist a chat exchange |

`POST /chat` accepts a question, optional document IDs, optional `top_k`, and recent
user/assistant turns for resolving conversational references. History is not treated
as evidence. The response includes the answer, an abstention flag, and source records
with document ID, filename, page number, relevance score, and excerpt.

Conversations and their messages are stored in the configured SQLite database.
Normal Chat calls the existing Qwen generator directly and does not invoke document
embeddings or retrieval. Document Chat uses the existing MiniLM/ChromaDB pipeline;
when evidence is insufficient, it abstains rather than supplying a general-knowledge
answer. The legacy `/chat` document-Q&A endpoint remains available.

An upload is only reported as indexed after extraction, embedding, and vector storage
complete. If indexing fails, the document remains visible with `indexing_failed`;
the API returns an error rather than claiming success.

## Configuration and pipeline

Set optional overrides in the backend environment or a local `.env` file. The main
settings are:

| Setting | Default | Meaning |
| --- | --- | --- |
| `DOCUMIND_LLM_MODEL` | `Qwen/Qwen2.5-3B-Instruct` | Hugging Face generation model ID |
| `DOCUMIND_LLM_PROVIDER` | `local` | `local` or `endpoint` generation provider |
| `DOCUMIND_LLM_ENDPOINT_URL` | empty | HTTP POST URL used by the external endpoint provider |
| `DOCUMIND_LLM_ENDPOINT_API_KEY` | empty | Optional bearer API key; keep it in `.env`, never in source |
| `DOCUMIND_LLM_ENDPOINT_TIMEOUT_SECONDS` | `120` | External endpoint request timeout |
| `DOCUMIND_LLM_ENDPOINT_TLS_VERIFY` | `true` | Enable or disable TLS certificate verification |
| `DOCUMIND_LLM_TEMPERATURE` | `0.0` | Generation temperature sent to the external endpoint |
| `DOCUMIND_EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model ID |
| `DOCUMIND_MODEL_DEVICE` | `auto` | `auto`, `cpu`, or `cuda` |
| `DOCUMIND_CHUNK_SIZE_WORDS` | `250` | Maximum words per page-grounded chunk |
| `DOCUMIND_CHUNK_OVERLAP_WORDS` | `40` | Overlap between chunks on the same page |
| `DOCUMIND_RETRIEVAL_TOP_K` | `5` | Maximum retrieved chunks |
| `DOCUMIND_RETRIEVAL_MAX_DISTANCE` | `0.7` | Maximum accepted Chroma cosine distance |
| `DOCUMIND_MAX_INPUT_TOKENS` | `8192` | Application prompt input cap |
| `DOCUMIND_MAX_OUTPUT_TOKENS` | `512` | Generation output cap |
| `DOCUMIND_MAX_UPLOAD_BYTES` | `20971520` | Maximum upload size (20 MiB) |
| `DOCUMIND_API_TIMEOUT_SECONDS` | `120` | Default frontend API timeout; model and upload operations allow up to 600 seconds |
| `DOCUMIND_API_URL` | unset | FastAPI URL used by the Streamlit frontend |

Chunk size and overlap are word-based, not tokenizer token counts. The configured
input/output limits are application caps, not claims about the model's native context
window. Embeddings are normalized before storage and retrieval uses cosine distance.
The default MiniLM embedding model outputs 384-dimensional vectors; a replacement
model's actual dimension is reported after the first embedding operation.

See [the architecture overview](docs/architecture.md) for the ingestion and question
answering flow.

For Streamlit Community Cloud, set `DOCUMIND_API_URL` to the deployed FastAPI URL.
Configure the backend model, database, upload, and vector-store environment variables
on the backend deployment (for example Render). Keep model endpoint credentials
server-side; `/model-info` and the frontend settings panel never return API keys.
Persistent storage must be configured on the backend host for document files,
ChromaDB, and SQLite conversations to survive restarts.

## Model, compute, and limitations

- Qwen2.5-3B-Instruct is a roughly 3-billion-parameter decoder-only Transformer
  using its Hugging Face tokenizer/chat template. This project performs inference;
  it does not train or fine-tune the model.
- Sentence Transformers provides the embedding encoder. The default MiniLM model is
  a 6-layer encoder with a 384-dimensional sentence embedding.
- A rough weight-only memory estimate for 3B parameters is about 6 GB at FP16 or
  12 GB at FP32. Runtime memory is higher because of framework overhead, activations,
  and the KV cache. These are arithmetic estimates, not measured DocuMind benchmarks.
  CPU is supported but will generally be slower; GPU memory needs depend on sequence
  length and the PyTorch build.
- Retrieval thresholds are heuristic. Semantic similarity is not proof of
  entailment; the model can still produce unsupported wording. Always inspect the
  displayed source excerpts for high-stakes decisions.
- Scanned/image-only PDFs, OCR, tables, access control, multi-user isolation, and
  encrypted-at-rest storage are not implemented. The current deployment is intended
  for a trusted local/demo environment.

## Tests and evaluation

Run the test suite:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

The tests use small generated documents and fake model/vector components so they do
not download model weights. Run the real local evaluation after installing
requirements and allowing first-use model downloads:

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate
```

The evaluation dataset is in `evaluation/dataset.json`. The runner measures retrieval
relevance, token F1 against reference answers, lexical context overlap, abstention
accuracy for an unsupported question, and end-to-end question latency. Token F1 and
lexical context overlap are lightweight proxies, not human or model-judge scores.
No actual model-evaluation results are claimed until the runner is executed with the
configured models; its measured output is written to `evaluation/results.json`.

## Docker

With Docker Compose installed:

```powershell
docker compose up --build
```

The API is exposed at port 8000 and the dashboard at port 8501. SQLite, uploaded
files, Chroma data, and the Hugging Face cache use persistent volumes. The default
container configuration is CPU-oriented; GPU passthrough requires a compatible
NVIDIA Container Toolkit and a corresponding Compose device reservation. Compose
binds both web ports to localhost. No free-tier cloud target has been validated:
low-memory ephemeral web tiers are not a reliable fit for local 3B inference and
persistent vector/document storage.
