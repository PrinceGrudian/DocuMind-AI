"""Chat-first Streamlit interface for DocuMind AI."""

import base64
import math
import os

import requests
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv

try:
    from frontend.api import (
        get_api_timeout_seconds,
        get_max_upload_bytes,
        request_exception_message,
    )
except ModuleNotFoundError as exc:
    if exc.name != "frontend":
        raise
    from api import (
        get_api_timeout_seconds,
        get_max_upload_bytes,
        request_exception_message,
    )

load_dotenv()

st.set_page_config(
    page_title="DocuMind AI",
    page_icon="D",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.session_state.setdefault("light_theme", False)
light_theme = st.session_state["light_theme"]

if light_theme:
    page_bg, sidebar_bg = "#f7f8fa", "#ffffff"
    surface, raised, text, muted, line, accent = (
        "#ffffff",
        "#f1f3f5",
        "#1b2430",
        "#697586",
        "#e4e7ec",
        "#087f72",
    )
else:
    page_bg, sidebar_bg = "#111315", "#0c0e10"
    surface, raised, text, muted, line, accent = (
        "#191c1f",
        "#222629",
        "#eceff1",
        "#9aa3aa",
        "#30363a",
        "#71d7c6",
    )

st.markdown(
    f"""
    <style>
    :root {{
        --page: {page_bg}; --sidebar: {sidebar_bg}; --surface: {surface};
        --raised: {raised}; --text: {text}; --muted: {muted};
        --line: {line}; --accent: {accent};
    }}
    .stApp {{ background: var(--page); color: var(--text); }}
    [data-testid="stSidebar"] {{
        background: var(--sidebar); border-right: 1px solid var(--line);
    }}
    [data-testid="stSidebar"] > div:first-child {{ padding-top: 1.1rem; }}
    .block-container {{ max-width: 1120px; padding-top: 2rem; }}
    h1, h2, h3, p, label {{ color: var(--text); }}
    .brand {{
        font-size: 1.12rem; font-weight: 700; letter-spacing: -.025em;
        color: var(--text); margin: .2rem 0 0;
    }}
    .tagline {{ color: var(--muted); font-size: .79rem; margin: .15rem 0 1.2rem; }}
    .eyebrow {{
        color: var(--accent); text-transform: uppercase; letter-spacing: .14em;
        font-weight: 700; font-size: .7rem;
    }}
    .welcome {{ text-align: center; padding: 4.1rem 1rem 2rem; }}
    .welcome h1 {{ font-size: clamp(2rem, 5vw, 3rem); letter-spacing: -.05em; }}
    .welcome p {{ color: var(--muted); }}
    div[data-testid="stChatMessage"] {{
        background: transparent; border: 0; padding: .8rem 0;
    }}
    [data-testid="stChatInput"] {{
        border: 1px solid var(--line); border-radius: 18px;
        background: var(--surface);
    }}
    [data-testid="stChatInput"] textarea {{ color: var(--text); }}
    div.stButton > button {{
        border: 1px solid var(--line); border-radius: 10px;
        background: var(--surface); color: var(--text); transition: .15s ease;
    }}
    div.stButton > button:hover {{
        border-color: var(--accent); color: var(--accent);
    }}
    div.stButton > button[kind="primary"] {{
        background: var(--accent); border-color: var(--accent);
        color: #10201e; font-weight: 700;
    }}
    div[data-testid="stMetric"] {{
        background: var(--surface); border: 1px solid var(--line);
        border-radius: 14px; padding: .9rem 1rem;
    }}
    .source-card {{
        background: var(--surface); border-left: 2px solid var(--accent);
        padding: .55rem .8rem; margin: .4rem 0; border-radius: 0 8px 8px 0;
        color: var(--muted); font-size: .9rem;
    }}
    .mode-note {{
        color: var(--muted); font-size: .82rem; padding: .35rem 0 .65rem;
    }}
    @media (max-width: 700px) {{
        .block-container {{ padding: 1rem .85rem 2rem; }}
        .welcome {{ padding: 2rem .4rem 1rem; }}
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


def _request(
    base_url: str,
    method: str,
    path: str,
    *,
    quiet: bool = False,
    **kwargs: object,
) -> requests.Response | None:
    try:
        timeout = kwargs.pop("timeout", (10, get_api_timeout_seconds()))
        response = requests.request(
            method,
            f"{base_url}{path}",
            timeout=timeout,
            **kwargs,
        )
    except (requests.RequestException, ValueError) as exc:
        if not quiet:
            if isinstance(exc, requests.RequestException):
                st.error(request_exception_message(path, exc))
            else:
                st.error(f"Invalid DOCUMIND_API_TIMEOUT_SECONDS: {exc}")
        return None
    if response.ok:
        return response
    if not quiet:
        try:
            body = response.json()
            detail = body.get("detail", "The request could not be completed.")
            if isinstance(detail, dict):
                detail = detail.get("message", "The request could not be completed.")
            if response.status_code >= 500:
                detail = "The backend could not complete this request. Please retry."
            elif not isinstance(detail, str):
                detail = (
                    "The request was not accepted. Check the message or file "
                    "and try again."
                )
            st.error(str(detail))
        except ValueError:
            st.error("The backend could not complete this request. Please retry.")
    return None


def _conversation_mode(conversation: dict[str, object] | None) -> str:
    return str(conversation.get("mode", "normal")) if conversation else "normal"


def _copy_button(content: str) -> None:
    encoded = base64.b64encode(content.encode("utf-8")).decode("ascii")
    markup = f"""
        <button id="copy" style="border:0;background:transparent;color:#9aa3aa;
        cursor:pointer;font:12px sans-serif;padding:4px 0">Copy response</button>
        <script>
        const text = atob("{encoded}");
        document.getElementById("copy").addEventListener("click", async () => {{
          try {{
            await navigator.clipboard.writeText(text);
            document.getElementById("copy").textContent = "Copied";
          }} catch (_) {{
            const field = document.createElement("textarea");
            field.value = text; document.body.appendChild(field); field.select();
            document.execCommand("copy"); field.remove();
            document.getElementById("copy").textContent = "Copied";
          }}
        }});
        </script>
        """
    if hasattr(st, "iframe"):
        encoded_markup = base64.b64encode(markup.encode("utf-8")).decode("ascii")
        st.iframe(
            f"data:text/html;base64,{encoded_markup}",
            width=150,
            height=30,
        )
    else:
        components.html(markup, height=28, scrolling=False)


def _render_sources(sources: list[dict[str, object]]) -> None:
    for source in sources:
        with st.expander(
            f"{source['source_id']} · {source['filename']} · "
            f"page {source['page_number']}"
        ):
            st.write(source["excerpt"])


def _load_conversation(base_url: str, conversation_id: str) -> dict[str, object] | None:
    response = _request(
        base_url, "GET", f"/conversations/{conversation_id}", quiet=True
    )
    if response is None:
        return None
    return response.json()


def _load_documents(base_url: str) -> list[dict[str, object]] | None:
    response = _request(base_url, "GET", "/documents", quiet=True)
    if response is None:
        return None
    return response.json()


def _sidebar(base_url: str) -> str:
    st.sidebar.markdown('<div class="brand">◈ DocuMind AI</div>', unsafe_allow_html=True)
    st.sidebar.markdown(
        '<div class="tagline">Your Documents. Your Intelligence.</div>',
        unsafe_allow_html=True,
    )
    if st.sidebar.button("＋  New chat", use_container_width=True, type="primary"):
        st.session_state.active_conversation_id = None
        st.session_state.page = "Chat"
        st.session_state.new_chat_mode = "normal"
        st.rerun()

    st.sidebar.markdown("#### Conversations")
    search = st.sidebar.text_input(
        "Search conversations",
        placeholder="Search by title…",
        label_visibility="collapsed",
    )
    path = "/conversations"
    response = _request(
        base_url, "GET", path, params={"search": search} if search else {}, quiet=True
    )
    if response is None:
        st.sidebar.caption("Conversation history is unavailable while the backend is offline.")
    conversations = response.json() if response is not None else []
    active_id = st.session_state.get("active_conversation_id")
    for item in conversations:
        conversation_id = str(item["conversation_id"])
        label = str(item["title"]) or "New chat"
        if st.sidebar.button(
            label[:42],
            key=f"open-{conversation_id}",
            use_container_width=True,
            type="secondary" if conversation_id != active_id else "primary",
        ):
            st.session_state.active_conversation_id = conversation_id
            st.session_state.page = "Chat"
            st.rerun()
        with st.sidebar.expander("Conversation options", expanded=False):
            title = st.text_input(
                "Rename conversation",
                value=str(item["title"]),
                key=f"title-{conversation_id}",
                max_chars=100,
            )
            if st.button("Save name", key=f"rename-{conversation_id}"):
                updated = _request(
                    base_url,
                    "PATCH",
                    f"/conversations/{conversation_id}",
                    json={"title": title.strip()},
                )
                if updated is not None:
                    st.rerun()
            confirm = st.checkbox(
                "Confirm delete", key=f"confirm-delete-{conversation_id}"
            )
            if st.button(
                "Delete conversation",
                key=f"delete-{conversation_id}",
                disabled=not confirm,
            ):
                deleted = _request(
                    base_url, "DELETE", f"/conversations/{conversation_id}"
                )
                if deleted is not None:
                    if active_id == conversation_id:
                        st.session_state.active_conversation_id = None
                    st.rerun()

    st.sidebar.divider()
    for page, icon in (
        ("Chat", "⌂"),
        ("Document Library", "▤"),
        ("Settings", "⚙"),
        ("About DocuMind AI", "ⓘ"),
    ):
        if st.sidebar.button(
            f"{icon}  {page}", key=f"nav-{page}", use_container_width=True
        ):
            st.session_state.page = page
            st.rerun()
    if st.sidebar.button(
        "▤  Start document chat", key="nav-doc-chat", use_container_width=True
    ):
        st.session_state.active_conversation_id = None
        st.session_state.page = "Chat"
        st.session_state.new_chat_mode = "documents"
        st.rerun()

    st.sidebar.divider()
    st.session_state.light_theme = st.sidebar.toggle(
        "Light appearance", value=st.session_state.light_theme
    )
    if st.session_state.light_theme != light_theme:
        st.rerun()
    st.sidebar.caption("Backend URL")
    st.sidebar.text_input(
        "Backend URL",
        value=os.getenv("DOCUMIND_API_URL", ""),
        key="backend_url",
        label_visibility="collapsed",
        help="Set DOCUMIND_API_URL to your FastAPI service, including its scheme.",
    )
    return str(st.session_state.backend_url).strip().rstrip("/")


def _chat_page(base_url: str) -> None:
    conversation_id = st.session_state.get("active_conversation_id")
    conversation = (
        _load_conversation(base_url, str(conversation_id))
        if conversation_id
        else None
    )
    if conversation_id and conversation is None:
        st.session_state.active_conversation_id = None
        st.warning("That conversation could not be loaded. Start a new chat.")
        return

    if st.session_state.get("_mode_for") != conversation_id:
        st.session_state.chat_mode = (
            _conversation_mode(conversation)
            if conversation
            else st.session_state.get("new_chat_mode", "normal")
        )
        st.session_state.selected_document_ids = (
            conversation.get("document_ids", []) if conversation else []
        )
        st.session_state._mode_for = conversation_id
    if conversation is None:
        st.session_state.chat_mode = st.session_state.get(
            "new_chat_mode", st.session_state.get("chat_mode", "normal")
        )

    st.markdown('<div class="eyebrow">DocuMind AI</div>', unsafe_allow_html=True)
    st.markdown("## What would you like to know today?")
    mode = st.selectbox(
        "Conversation mode",
        ["normal", "documents"],
        format_func=lambda value: (
            "Normal chat" if value == "normal" else "Document chat"
        ),
        key="chat_mode",
        help="Normal chat uses the configured language model without document retrieval.",
    )
    st.markdown(
        '<div class="mode-note">General knowledge and conversation context</div>'
        if mode == "normal"
        else '<div class="mode-note">Answers are grounded in your indexed documents; citations are shown below each response.</div>',
        unsafe_allow_html=True,
    )
    if conversation and mode != conversation["mode"]:
        updated = _request(
            base_url,
            "PATCH",
            f"/conversations/{conversation_id}",
            json={"mode": mode},
        )
        if updated is not None:
            st.rerun()
        return

    documents: list[dict[str, object]] | None = None
    if mode == "documents":
        documents = _load_documents(base_url)
        if documents is None:
            st.warning("The document library is currently unavailable.")
            documents = []
        indexed = [item for item in documents if item["status"] == "indexed"]
        selected_ids = st.multiselect(
            "Search within",
            options=[str(item["document_id"]) for item in indexed],
            default=[
                item
                for item in st.session_state.selected_document_ids
                if item in {str(document["document_id"]) for document in indexed}
            ],
            format_func=lambda document_id: next(
                str(item["filename"])
                for item in indexed
                if str(item["document_id"]) == document_id
            ),
            placeholder="All indexed documents",
            key="selected_document_ids",
        )
        if conversation and selected_ids != conversation["document_ids"]:
            updated = _request(
                base_url,
                "PATCH",
                f"/conversations/{conversation_id}",
                json={"document_ids": selected_ids},
            )
            if updated is not None:
                st.rerun()
            return
        if not indexed:
            st.info("Upload and index a PDF or TXT file to start document chat.")

    if conversation:
        for message in conversation["messages"]:
            role = str(message["role"])
            with st.chat_message(role):
                st.markdown(str(message["content"]))
                sources = message.get("sources", [])
                message_mode = message.get("mode", conversation["mode"])
                if message_mode == "documents" and sources:
                    _render_sources(sources)
                    st.caption("Based on your uploaded documents.")
                elif message_mode == "documents":
                    st.caption(
                        "Document chat · the indexed documents did not provide "
                        "sufficient evidence for this answer."
                    )
                elif role == "assistant":
                    st.caption(
                        "General model response · not grounded in your uploaded documents."
                    )
                if role == "assistant":
                    _copy_button(str(message["content"]))

    with st.expander("＋  Upload a document to this workspace", expanded=False):
        maximum_bytes = get_max_upload_bytes()
        uploaded_file = st.file_uploader(
            "Add a PDF or UTF-8 TXT file",
            type=["pdf", "txt"],
            max_upload_size=math.ceil(maximum_bytes / (1024 * 1024)),
            key="chat-upload",
            help="The file is validated, extracted, embedded, and indexed before it is available in document chat.",
        )
        if uploaded_file is not None:
            st.caption(
                f"{uploaded_file.name} · {uploaded_file.size / 1024:.1f} KB "
                f"of {math.ceil(maximum_bytes / (1024 * 1024))} MB maximum"
            )
            if st.button("Upload and index", type="primary", key="chat-upload-submit"):
                if uploaded_file.size > maximum_bytes:
                    st.error("This file exceeds the configured upload size limit.")
                else:
                    with st.spinner("Extracting pages and building the search index…"):
                        response = _request(
                            base_url,
                            "POST",
                            "/documents/upload",
                            files={
                                "file": (
                                    uploaded_file.name,
                                    uploaded_file.getvalue(),
                                    uploaded_file.type or "application/octet-stream",
                                )
                            },
                            timeout=(10, 600),
                        )
                    if response is not None:
                        st.success(f"Indexed {response.json()['filename']}.")
                        st.rerun()

    prompt = st.chat_input(
        "Message DocuMind AI",
        max_chars=2000,
    )
    if prompt:
        if conversation is None:
            created = _request(
                base_url,
                "POST",
                "/conversations",
                json={
                    "mode": mode,
                    "document_ids": st.session_state.get(
                        "selected_document_ids", []
                    ),
                },
            )
            if created is None:
                return
            conversation_id = created.json()["conversation_id"]
            st.session_state.active_conversation_id = conversation_id
        with st.spinner(
            "Thinking…" if mode == "normal" else "Searching your documents…"
        ):
            response = _request(
                base_url,
                "POST",
                f"/conversations/{conversation_id}/messages",
                json={"content": prompt},
                timeout=(10, 600),
            )
        if response is not None:
            st.session_state.pop("failed_prompt", None)
            st.session_state.pop("failed_conversation_id", None)
            st.rerun()
        else:
            st.session_state.failed_prompt = prompt
            st.session_state.failed_conversation_id = conversation_id
            st.session_state.failed_message_count = (
                len(conversation["messages"]) if conversation else 0
            )

    failed_prompt = st.session_state.get("failed_prompt")
    failed_conversation_id = st.session_state.get("failed_conversation_id")
    if failed_prompt and failed_conversation_id == conversation_id:
        if st.button("Retry the last message", key="retry-failed-message"):
            latest = _load_conversation(base_url, str(failed_conversation_id))
            if (
                latest
                and len(latest["messages"])
                > st.session_state.get("failed_message_count", 0)
                and len(latest["messages"]) >= 2
            ):
                recent = latest["messages"][-2:]
                if (
                    recent[0]["role"] == "user"
                    and recent[0]["content"] == failed_prompt
                    and recent[1]["role"] == "assistant"
                ):
                    st.session_state.pop("failed_prompt", None)
                    st.session_state.pop("failed_conversation_id", None)
                    st.rerun()
            with st.spinner("Retrying your message…"):
                response = _request(
                    base_url,
                    "POST",
                    f"/conversations/{failed_conversation_id}/messages",
                    json={"content": failed_prompt},
                    timeout=(10, 600),
                )
            if response is not None:
                st.session_state.pop("failed_prompt", None)
                st.session_state.pop("failed_conversation_id", None)
                st.rerun()

    if (
        conversation
        and conversation["messages"]
        and conversation["messages"][-1]["role"] == "assistant"
    ):
        if st.button("↻  Regenerate response", key="regenerate-response"):
            with st.spinner("Regenerating response…"):
                response = _request(
                    base_url,
                    "POST",
                    f"/conversations/{conversation_id}/messages",
                    json={"regenerate": True},
                    timeout=(10, 600),
                )
            if response is not None:
                st.rerun()


def _library_page(base_url: str) -> None:
    st.markdown('<div class="eyebrow">Workspace</div>', unsafe_allow_html=True)
    st.title("Document library")
    st.caption("Manage uploaded files and their searchable indexes.")
    maximum_bytes = get_max_upload_bytes()
    uploaded_file = st.file_uploader(
        "Upload a PDF or UTF-8 TXT file",
        type=["pdf", "txt"],
        max_upload_size=math.ceil(maximum_bytes / (1024 * 1024)),
        key="library-upload",
        help=f"Maximum file size: {math.ceil(maximum_bytes / (1024 * 1024))} MB",
    )
    if uploaded_file is not None:
        if uploaded_file.size > maximum_bytes:
            st.error("This file exceeds the configured upload size limit.")
        elif st.button("Upload and index", type="primary"):
            with st.spinner("Extracting text, embedding, and indexing…"):
                response = _request(
                    base_url,
                    "POST",
                    "/documents/upload",
                    files={
                        "file": (
                            uploaded_file.name,
                            uploaded_file.getvalue(),
                            uploaded_file.type or "application/octet-stream",
                        )
                    },
                    timeout=(10, 600),
                )
            if response is not None:
                st.success(f"Indexed {response.json()['filename']}.")
                st.rerun()

    response = _request(base_url, "GET", "/documents")
    if response is None:
        return
    documents = response.json()
    total, indexed, pages = st.columns(3)
    total.metric("Documents", len(documents))
    indexed.metric("Indexed", sum(item["status"] == "indexed" for item in documents))
    pages.metric("Pages processed", sum(int(item["page_count"]) for item in documents))
    st.divider()
    if not documents:
        st.info("Your library is empty. Upload a PDF or TXT file to get started.")
    for item in documents:
        document_id = str(item["document_id"])
        with st.container(border=True):
            details, actions = st.columns([4, 1.6])
            with details:
                st.markdown(f"**{item['filename']}**")
                st.caption(
                    f"{item['page_count']} pages · "
                    f"{int(item['file_size_bytes']) / 1024:.1f} KB · "
                    f"Status: {item['status']}"
                )
            with actions:
                if item["status"] != "indexed" and st.button(
                    "Retry indexing", key=f"reindex-{document_id}"
                ):
                    with st.spinner("Retrying indexing…"):
                        retried = _request(
                            base_url,
                            "POST",
                            f"/documents/{document_id}/index",
                            timeout=(10, 600),
                        )
                    if retried is not None:
                        st.rerun()
                confirm = st.checkbox(
                    "Confirm deletion", key=f"confirm-document-{document_id}"
                )
                if st.button(
                    "Delete document",
                    key=f"delete-document-{document_id}",
                    disabled=not confirm,
                ):
                    deleted = _request(
                        base_url, "DELETE", f"/documents/{document_id}"
                    )
                    if deleted is not None:
                        st.rerun()


def _settings_page(base_url: str) -> None:
    st.markdown('<div class="eyebrow">Configuration</div>', unsafe_allow_html=True)
    st.title("Settings")
    health = _request(base_url, "GET", "/health", quiet=True)
    info = _request(base_url, "GET", "/model-info", quiet=True)
    documents = _load_documents(base_url)
    if health is None:
        st.error("Backend unavailable. Check the configured URL and retry.")
    else:
        st.success(f"Backend connected · {health.json()['application']}")
        st.caption(f"API version {health.json()['version']}")
    if info is not None:
        model = info.json()
        st.subheader("Model provider")
        st.write(
            "Remote endpoint" if model["llm_provider"] == "endpoint" else "Local model"
        )
        st.caption(f"Generation · {model['llm_model']}")
        st.caption(f"Embeddings · {model['embedding_model']}")
        st.caption(
            f"Device: {model['device']} · "
            f"Generation: {'loaded' if model['model_loaded'] else 'on demand'} · "
            f"Embeddings: "
            f"{'loaded' if model['embedding_model_loaded'] else 'on demand'}"
        )
        st.caption(
            f"Embedding dimensions: {model['embedding_dimension'] or 'not loaded'}"
        )
    if documents is not None:
        st.subheader("Document indexing")
        st.write(
            f"{sum(item['status'] == 'indexed' for item in documents)} of "
            f"{len(documents)} documents indexed"
        )
    st.subheader("Appearance")
    st.caption("Use the Light appearance switch in the sidebar to change themes.")
    st.subheader("Application")
    st.write("DocuMind AI · Your Documents. Your Intelligence.")
    st.caption(
        "Conversation history and document metadata are stored in the backend "
        "SQLite database."
    )


def _about_page() -> None:
    st.markdown('<div class="eyebrow">About</div>', unsafe_allow_html=True)
    st.title("DocuMind AI")
    st.subheader("Your Documents. Your Intelligence.")
    st.write(
        "A conversational AI workspace for general questions and source-grounded "
        "answers from your own documents."
    )
    st.markdown(
        """
        - **Normal chat** uses the configured Qwen model and conversation context.
        - **Document chat** retrieves indexed PDF/TXT passages and shows page citations.
        - **Private document pipeline** uses MiniLM embeddings, ChromaDB, and SQLite.
        """
    )


try:
    get_api_timeout_seconds()
    get_max_upload_bytes()
except ValueError as exc:
    st.error(f"Invalid frontend configuration: {exc}")
    st.stop()

base_url = _sidebar(
    str(
        st.session_state.get(
            "backend_url",
            os.getenv("DOCUMIND_API_URL", ""),
        )
    ).strip().rstrip("/")
)
st.session_state.setdefault("page", "Chat")
st.session_state.setdefault("active_conversation_id", None)
st.session_state.setdefault("new_chat_mode", "normal")

if not base_url:
    st.markdown(
        '<div class="eyebrow">Your Documents. Your Intelligence.</div>',
        unsafe_allow_html=True,
    )
    st.title("Welcome to DocuMind AI")
    st.info(
        "Configure the FastAPI backend URL in the sidebar or set "
        "`DOCUMIND_API_URL` in the Streamlit deployment environment."
    )
    st.stop()

page = st.session_state.page
if page == "Chat":
    _chat_page(base_url)
elif page == "Document Library":
    _library_page(base_url)
elif page == "Settings":
    _settings_page(base_url)
else:
    _about_page()
