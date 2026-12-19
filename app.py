import hashlib
import faiss
import numpy as np
import streamlit as st
from groq import Groq
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer

# ---------------------------------------------------------------------------
# Page & App Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="PDF Q&A Assistant (RAG)",
    page_icon="📄",
    layout="wide",
)

MODEL_NAME = "openai/gpt-oss-20b"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
TOP_K = 4
NO_ANSWER_MSG = "I could not find this information in the uploaded document."

st.title("📄 PDF Q&A Assistant (RAG)")
st.caption(
    "Upload a PDF in the sidebar and ask questions grounded strictly in its pages."
)


# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------
def get_groq_api_key(sidebar_key: str) -> str:
    """Prefer Streamlit Secrets, then fall back to the sidebar password input."""
    try:
        secret_key = st.secrets.get("GROQ_API_KEY", "")
        if isinstance(secret_key, str) and secret_key.strip():
            return secret_key.strip()
    except Exception:
        # st.secrets raises if no secrets file exists locally
        pass
    return sidebar_key.strip()


def extract_chunks_from_pdf(file_bytes: bytes) -> list[str]:
    """Read PDF page-by-page, skip empty/scanned pages, and chunk with overlap."""
    from io import BytesIO

    reader = PdfReader(BytesIO(file_bytes))
    chunks: list[str] = []
    step = CHUNK_SIZE - CHUNK_OVERLAP

    for page_num, page in enumerate(reader.pages, start=1):
        try:
            raw_text = page.extract_text() or ""
        except Exception:
            # Skip malformed/unreadable pages without crashing
            continue

        cleaned_text = " ".join(raw_text.split()).strip()
        if not cleaned_text:
            continue

        start = 0
        text_len = len(cleaned_text)
        while start < text_len:
            piece = cleaned_text[start : start + CHUNK_SIZE].strip()
            if piece:
                chunks.append(f"[Page {page_num}] {piece}")
            if start + CHUNK_SIZE >= text_len:
                break
            start += step

    return chunks


@st.cache_resource(show_spinner=False)
def build_faiss_index(file_hash: str, file_name: str, file_bytes: bytes):
    """Build and cache a TF-IDF vectorizer + FAISS cosine-similarity index."""
    _ = (file_hash, file_name)  # Included in cache key for per-file invalidation
    chunks = extract_chunks_from_pdf(file_bytes)
    if not chunks:
        return None, None, []

    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(chunks).toarray().astype("float32")

    # Normalize vectors so Inner Product (IndexFlatIP) equals cosine similarity
    faiss.normalize_L2(tfidf_matrix)

    dimension = tfidf_matrix.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(tfidf_matrix)

    return vectorizer, index, chunks


def retrieve_top_chunks(
    query: str,
    vectorizer: TfidfVectorizer,
    index: faiss.IndexFlatIP,
    chunks: list[str],
    top_k: int = TOP_K,
) -> list[tuple[int, float, str]]:
    """Return top-k (chunk_index, similarity_score, chunk_text) matches."""
    query_vec = vectorizer.transform([query]).toarray().astype("float32")
    faiss.normalize_L2(query_vec)

    k = min(top_k, len(chunks))
    scores, indices = index.search(query_vec, k)

    results: list[tuple[int, float, str]] = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        results.append((int(idx), float(score), chunks[int(idx)]))
    return results


def ask_groq_grounded(
    api_key: str,
    question: str,
    retrieved_chunks: list[tuple[int, float, str]],
) -> str:
    """Generate a strictly grounded answer with page citations using Groq."""
    client = Groq(api_key=api_key)

    context_block = "\n\n---\n\n".join(text for _, _, text in retrieved_chunks)

    system_prompt = (
        "You are a strict document Q&A assistant. Answer ONLY using the provided "
        "PDF context chunks. Every factual claim must include page citations "
        "matching the chunk prefixes (for example: [Page 2]). Do not use outside "
        "knowledge, assumptions, or extrapolation. If the answer is not explicitly "
        f'supported by the context, respond with exact text: "{NO_ANSWER_MSG}"'
    )

    user_prompt = (
        f"Context chunks:\n{context_block}\n\n"
        f"Question: {question}\n\n"
        "Provide a concise, accurate answer grounded strictly in the context above."
    )

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.1,
    )
    return (response.choices[0].message.content or "").strip()


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Configuration")

    has_secret_key = False
    try:
        has_secret_key = bool(str(st.secrets.get("GROQ_API_KEY", "")).strip())
    except Exception:
        has_secret_key = False

    if has_secret_key:
        st.success("Using `GROQ_API_KEY` from Streamlit Secrets.")
        sidebar_api_key = ""
    else:
        sidebar_api_key = st.text_input(
            "Groq API Key",
            type="password",
            placeholder="gsk_...",
            help="Set GROQ_API_KEY in Streamlit Secrets or enter it here.",
        )

    uploaded_pdf = st.file_uploader(
        "Upload a PDF document",
        type=["pdf"],
        help="Text-based PDFs work best; empty/scanned pages are skipped.",
    )

    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

api_key = get_groq_api_key(sidebar_api_key)

# ---------------------------------------------------------------------------
# Session State & Document Indexing
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "active_doc_hash" not in st.session_state:
    st.session_state.active_doc_hash = None

vectorizer = None
faiss_index = None
chunks: list[str] = []

if uploaded_pdf is not None:
    file_bytes = uploaded_pdf.getvalue()
    file_hash = hashlib.sha256(file_bytes).hexdigest()

    # Reset chat if the user uploads a different PDF
    if st.session_state.active_doc_hash != file_hash:
        st.session_state.active_doc_hash = file_hash
        st.session_state.messages = []

    with st.spinner("Processing PDF and building FAISS index..."):
        vectorizer, faiss_index, chunks = build_faiss_index(
            file_hash, uploaded_pdf.name, file_bytes
        )

    if not chunks:
        st.warning(
            "No extractable text was found in this PDF (it may be scanned images "
            "or empty). Please try another text-based PDF."
        )
    else:
        st.info(
            f"Indexed **{uploaded_pdf.name}** into **{len(chunks)}** chunks "
            f"({CHUNK_SIZE} chars, {CHUNK_OVERLAP} overlap)."
        )
else:
    st.info("Upload a PDF file from the sidebar to start asking questions.")

# ---------------------------------------------------------------------------
# Render Existing Chat History
# ---------------------------------------------------------------------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("chunks"):
            with st.expander("Retrieved PDF Chunks"):
                for rank, (chunk_idx, score, chunk_text) in enumerate(
                    msg["chunks"], start=1
                ):
                    st.markdown(
                        f"**Match {rank}** · Chunk #{chunk_idx} · Score: `{score:.3f}`"
                    )
                    st.write(chunk_text)
                    if rank < len(msg["chunks"]):
                        st.divider()

# ---------------------------------------------------------------------------
# Chat Input & RAG Execution
# ---------------------------------------------------------------------------
question = st.chat_input("Ask a question about your PDF...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if not api_key:
            error_msg = (
                "Please provide a Groq API key in `st.secrets[\"GROQ_API_KEY\"]` "
                "or in the sidebar."
            )
            st.error(error_msg)
            st.session_state.messages.append(
                {"role": "assistant", "content": error_msg}
            )
        elif uploaded_pdf is None or not chunks or faiss_index is None or vectorizer is None:
            warn_msg = "Please upload a PDF with extractable text before asking questions."
            st.warning(warn_msg)
            st.session_state.messages.append(
                {"role": "assistant", "content": warn_msg}
            )
        else:
            with st.spinner("Searching PDF and generating grounded answer..."):
                top_chunks = retrieve_top_chunks(
                    question, vectorizer, faiss_index, chunks, top_k=TOP_K
                )
                try:
                    answer = ask_groq_grounded(api_key, question, top_chunks)
                except Exception as exc:
                    answer = f"Error calling Groq API: {exc}"

            st.markdown(answer)

            with st.expander("Retrieved PDF Chunks"):
                for rank, (chunk_idx, score, chunk_text) in enumerate(
                    top_chunks, start=1
                ):
                    st.markdown(
                        f"**Match {rank}** · Chunk #{chunk_idx} · Score: `{score:.3f}`"
                    )
                    st.write(chunk_text)
                    if rank < len(top_chunks):
                        st.divider()

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "chunks": top_chunks,
                }
            )