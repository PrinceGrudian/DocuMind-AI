# DocuMind AI architecture

```mermaid
flowchart LR
    UI[Streamlit dashboard] -->|HTTP| API[FastAPI]
    API --> DS[Document service]
    DS --> DP[PDF / UTF-8 TXT extraction]
    DP --> SQL[(SQLite metadata + page text)]
    DS --> CH[Word-window chunker]
    CH --> EMB[Sentence Transformers encoder]
    EMB --> VDB[(Persistent ChromaDB<br/>cosine vectors)]
    API --> QA[RAG orchestration]
    QA --> EMB
    QA --> VDB
    QA --> PROMPT[Grounded prompt builder]
    PROMPT --> LLM[Lazy Hugging Face Qwen inference]
    LLM --> API
    API -->|answers + source IDs/pages| UI
```

## Ingestion

1. The API accepts PDF and UTF-8 TXT uploads and enforces a configured byte limit.
2. `pypdf` extracts text page by page. Image-only PDFs are rejected with an explicit
   message; OCR is not implemented.
3. Original files, extracted page text, and metadata are persisted locally. SHA-256
   prevents exact duplicate file uploads.
4. Each page is split into sentence-aware, overlapping word windows. Page boundaries
   are retained for citations.
5. Normalized sentence-transformer vectors are upserted into a persistent Chroma
   collection configured for cosine distance.

## Question answering

1. The question is embedded using the same encoder as ingestion.
2. Chroma returns the configured top-k chunks, optionally filtered by document IDs.
3. Results above the configured cosine-distance threshold are discarded.
4. The prompt marks retrieved excerpts as untrusted evidence, includes source IDs,
   and directs the model to abstain when evidence is insufficient.
5. The answer and a separate list of source document/page references are returned.

Model weights are loaded lazily, on first indexing or generation request—not when the
API or UI starts. The API can therefore be health-checked and its system endpoints
tested without downloading multi-gigabyte generation weights.
