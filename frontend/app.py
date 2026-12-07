"""Streamlit dashboard for the DocuMind AI document assistant."""

import math
import os

import requests
import streamlit as st
from dotenv import load_dotenv

try:
    from frontend.api import get_api_timeout_seconds, request_exception_message
except ModuleNotFoundError as exc:
    if exc.name != "frontend":
        raise
    from api import get_api_timeout_seconds, request_exception_message

load_dotenv()

st.set_page_config(
    page_title="DocuMind AI",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        --ink: #e9f1fb;
        --muted: #91a2b9;
        --surface: #111d2d;
        --surface-raised: #17263a;
        --line: rgba(165, 190, 220, .14);
        --accent: #61d5c3;
    }
    .stApp {
        background:
            radial-gradient(ellipse at 82% 0%, rgba(35, 101, 112, .20), transparent 34%),
            #0a1320;
        color: var(--ink);
    }
    [data-testid="stSidebar"] {
        background: #0e1928;
        border-right: 1px solid var(--line);
    }
    .hero {
        padding: 1.65rem 1.8rem;
        border: 1px solid var(--line);
        border-radius: 20px;
        background: linear-gradient(120deg, #13263a, #12232e 72%, #173b3d);
        margin-bottom: 1.3rem;
    }
    .hero-kicker {
        color: var(--accent);
        font-size: .76rem;
        font-weight: 700;
        letter-spacing: .16em;
        text-transform: uppercase;
    }
    .hero h1 {
        margin: .35rem 0;
        color: var(--ink);
        font-size: 2rem;
        letter-spacing: -.04em;
    }
    .hero p, .muted {
        color: var(--muted);
    }
    div[data-testid="stMetric"] {
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: 15px;
        padding: 1rem 1.1rem;
    }
    div[data-testid="stMetricLabel"] p {
        color: var(--muted);
    }
    .stButton > button {
        border-radius: 10px;
        border: 1px solid rgba(97, 213, 195, .4);
        transition: .15s ease;
    }
    .stButton > button[kind="primary"] {
        background: var(--accent);
        color: #09201e;
        font-weight: 700;
        border: 0;
    }
    div[data-testid="stChatMessage"] {
        background: rgba(17, 29, 45, .72);
        border: 1px solid var(--line);
        border-radius: 14px;
    }
    .source-card {
        border-left: 3px solid var(--accent);
        padding: .65rem .85rem;
        margin: .45rem 0;
        background: rgba(23, 38, 58, .7);
        border-radius: 0 10px 10px 0;
        color: var(--muted);
        font-size: .9rem;
    }
    @media (max-width: 700px) {
        .hero { padding: 1.2rem; }
        .hero h1 { font-size: 1.55rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def api_url() -> str:
    return st.sidebar.text_input(
        "Backend URL",
        value=os.getenv("DOCUMIND_API_URL", "https://documind-ai-ih0l.onrender.com"),
        help="Address of the DocuMind FastAPI service.",
    ).rstrip("/")


def request_error(response: requests.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return response.text or f"Request failed with HTTP {response.status_code}"
    detail = body.get("detail", body)
    if isinstance(detail, dict):
        message = detail.get("message", str(detail))
        document_id = detail.get("document_id")
        if document_id:
            message = f"{message} (document ID: {document_id})"
        return message
    return str(detail)


def load_documents(base_url: str) -> list[dict[str, object]]:
    try:
        response = requests.get(
            f"{base_url}/documents", timeout=api_timeout_seconds
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        st.error(request_exception_message("Loading the document library", exc))
        return []
    return response.json()


try:
    api_timeout_seconds = get_api_timeout_seconds()
except ValueError as exc:
    st.error(f"Invalid DOCUMIND_API_TIMEOUT_SECONDS: {exc}")
    st.stop()

base_url = api_url()
max_upload_bytes = int(
    os.getenv("DOCUMIND_MAX_UPLOAD_BYTES", str(20 * 1024 * 1024))
)
max_upload_size_mb = max(1, math.ceil(max_upload_bytes / (1024 * 1024)))

with st.sidebar:
    st.markdown("### System status")
    try:
        health_response = requests.get(
            f"{base_url}/health", timeout=api_timeout_seconds
        )
        health_response.raise_for_status()
        st.success("API online")
    except requests.RequestException as exc:
        st.error(request_exception_message("Checking API health", exc))

    try:
        model_response = requests.get(
            f"{base_url}/model-info", timeout=api_timeout_seconds
        )
        model_response.raise_for_status()
        model_info = model_response.json()
        st.caption("Configured models")
        st.caption("Generation")
        st.write(model_info["llm_model"])
        st.caption("Embeddings")
        st.write(model_info["embedding_model"])
        st.caption(
            f"Device: {model_info['device']} · "
            f"LLM: {'loaded' if model_info['model_loaded'] else 'lazy'} · "
            f"Embeddings: "
            f"{'loaded' if model_info['embedding_model_loaded'] else 'lazy'}"
        )
    except requests.RequestException as exc:
        st.caption(request_exception_message("Loading model information", exc))

documents = load_documents(base_url)

st.markdown(
    """
    <section class="hero">
      <div class="hero-kicker">Private document intelligence</div>
      <h1>Know what your documents say.</h1>
      <p>Search your business files with source-grounded answers and page-level citations.</p>
    </section>
    """,
    unsafe_allow_html=True,
)

document_count = len(documents)
indexed_count = sum(1 for item in documents if item.get("status") == "indexed")
page_count = sum(int(item.get("page_count", 0)) for item in documents)
metric_columns = st.columns(3)
metric_columns[0].metric("Documents", document_count)
metric_columns[1].metric("Indexed", indexed_count)
metric_columns[2].metric("Pages processed", page_count)

library_tab, assistant_tab, system_tab = st.tabs(
    ["Document library", "Ask your documents", "System"]
)

with library_tab:
    upload_column, info_column = st.columns([1.2, 0.8], gap="large")
    with upload_column:
        st.subheader("Add a document")
        uploaded_file = st.file_uploader(
            "Choose a PDF or UTF-8 text file",
            type=["pdf", "txt"],
            max_upload_size=max_upload_size_mb,
            help="Files are extracted, chunked, embedded, and indexed locally.",
        )
        if st.button(
            "Upload and index",
            type="primary",
            disabled=uploaded_file is None,
            use_container_width=True,
        ):
            if uploaded_file is not None:
                try:
                    with st.spinner("Extracting text and building the search index…"):
                        response = requests.post(
                            f"{base_url}/documents/upload",
                            files={
                                "file": (
                                    uploaded_file.name,
                                    uploaded_file.getvalue(),
                                    uploaded_file.type or "application/octet-stream",
                                )
                            },
                            timeout=(10, 600),
                        )
                    if response.ok:
                        st.success(
                            f"Indexed {response.json()['filename']} successfully."
                        )
                        st.rerun()
                    else:
                        st.error(request_error(response))
                except requests.RequestException as exc:
                    st.error(request_exception_message("Uploading document", exc))

    with info_column:
        st.subheader("Processing pipeline")
        st.markdown(
            """
            <div class="source-card">01 &nbsp; Validate type and file size</div>
            <div class="source-card">02 &nbsp; Extract searchable text by page</div>
            <div class="source-card">03 &nbsp; Chunk, embed, and index locally</div>
            """,
            unsafe_allow_html=True,
        )

    st.divider()
    st.subheader("Your library")
    if not documents:
        st.info("No documents yet. Upload a PDF or TXT file to get started.")
    for document in documents:
        document_id = str(document["document_id"])
        with st.container(border=True):
            details, retry_action, delete_action = st.columns([4, 1, 1])
            with details:
                st.markdown(f"**{document['filename']}**")
                st.caption(
                    f"{document['page_count']} pages · "
                    f"{int(document['file_size_bytes']) / 1024:.1f} KB · "
                    f"Status: {document['status']}"
                )
            with retry_action:
                if document.get("status") != "indexed" and st.button(
                    "Retry index",
                    key=f"reindex-{document_id}",
                    help="Retry chunking, embedding, and vector indexing.",
                ):
                    try:
                        response = requests.post(
                            f"{base_url}/documents/{document_id}/index",
                            timeout=(10, 600),
                        )
                        if response.ok:
                            st.success("Document indexed.")
                            st.rerun()
                        else:
                            st.error(request_error(response))
                    except requests.RequestException as exc:
                        st.error(request_exception_message("Reindexing document", exc))
            with delete_action:
                if st.button("Delete", key=f"delete-{document_id}"):
                    try:
                        response = requests.delete(
                            f"{base_url}/documents/{document_id}",
                            timeout=api_timeout_seconds,
                        )
                        if response.ok:
                            st.success("Document deleted.")
                            st.rerun()
                        else:
                            st.error(request_error(response))
                    except requests.RequestException as exc:
                        st.error(request_exception_message("Deleting document", exc))

with assistant_tab:
    st.subheader("Ask a question")
    st.caption(
        "Answers use retrieved document evidence. Check the cited document and page."
    )
    indexed_documents = [
        item for item in documents if item.get("status") == "indexed"
    ]
    selection = st.multiselect(
        "Search within",
        options=[str(item["document_id"]) for item in indexed_documents],
        format_func=lambda document_id: next(
            str(item["filename"])
            for item in indexed_documents
            if item["document_id"] == document_id
        ),
        placeholder="All indexed documents",
    )
    conversation = st.session_state.setdefault("documind_conversation", [])
    if st.button("Clear conversation", key="clear-conversation"):
        conversation.clear()
        st.rerun()
    for turn in conversation:
        with st.chat_message(turn["role"]):
            st.markdown(turn["content"])
            for source in turn.get("sources", []):
                with st.expander(
                    f"{source['source_id']} · {source['filename']} · "
                    f"page {source['page_number']}"
                ):
                    st.write(source["excerpt"])

    question = st.chat_input(
        "Ask about a policy, contract, report, or other uploaded file"
    )
    if question:
        history = [
            {"role": item["role"], "content": item["content"]}
            for item in conversation[-8:]
        ]
        with st.spinner("Searching evidence and preparing an answer…"):
            try:
                response = requests.post(
                    f"{base_url}/chat",
                    json={
                        "question": question,
                        "document_ids": selection or None,
                        "history": history,
                    },
                    timeout=(10, 600),
                )
                if response.ok:
                    result = response.json()
                    conversation.append({"role": "user", "content": question})
                    conversation.append(
                        {
                            "role": "assistant",
                            "content": result["answer"],
                            "sources": result["sources"],
                        }
                    )
                    st.rerun()
                else:
                    st.error(request_error(response))
            except requests.RequestException as exc:
                st.error(request_exception_message("Answering the question", exc))

with system_tab:
    st.subheader("Runtime configuration")
    try:
        response = requests.get(
            f"{base_url}/model-info", timeout=api_timeout_seconds
        )
        response.raise_for_status()
        st.json(response.json())
    except requests.RequestException as exc:
        st.warning(request_exception_message("Retrieving model status", exc))
    st.markdown(
        """
        - Models load only when indexing or answering requires them.
        - Uploaded originals and extracted page text remain in the configured local data stores.
        - A response without adequate retrieval evidence is explicitly marked as unsupported.
        """
    )
