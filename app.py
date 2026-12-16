import tempfile
from pathlib import Path

import faiss
import streamlit as st

from src.document_processing.pdf_loader import load_pdf
from src.chunking.text_chunker import chunk_documents
from src.embeddings.embedder import embed_chunks
from src.generation.generator import generate_answer
from src.retrieval.retriever import retrieve


def build_index(files):
    """Read the uploaded PDFs and turn them into a searchable index."""
    chunks = []

    for file in files:
        # load_pdf needs a file path, so save the upload to a temporary file
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "upload.pdf"
            path.write_bytes(file.getvalue())
            pages = load_pdf(str(path))

        for page in pages:
            page["metadata"]["source"] = file.name  # keep the real name

        chunks.extend(chunk_documents(pages))

    if not chunks:
        return None, []

    embeddings = embed_chunks(chunks)
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    return index, chunks


st.set_page_config(page_title="DocChat", layout="centered")

st.title("DocChat")
st.caption("Upload your PDFs and ask questions. Answers come with their sources.")

with st.sidebar:
    st.header("Your documents")
    files = st.file_uploader(
        "Upload your PDFs", type="pdf", accept_multiple_files=True
    )

if not files:
    st.info("Upload at least one PDF in the sidebar to start.")
    one, two, three = st.columns(3)
    one.markdown("**1. Upload**\n\nAdd your PDFs on the left.")
    two.markdown("**2. Ask**\n\nWrite a precise question.")
    three.markdown("**3. Check**\n\nOpen the sources.")
    st.stop()

# rebuild only when the uploaded files change
file_ids = [file.file_id for file in files]

if st.session_state.get("file_ids") != file_ids:
    with st.spinner("Reading your documents..."):
        st.session_state.index, st.session_state.chunks = build_index(files)
    st.session_state.file_ids = file_ids
    st.session_state.messages = []

if st.session_state.index is None:
    st.error("No text found. Scanned PDFs (images) are not supported.")
    st.stop()

with st.sidebar:
    left, right = st.columns(2)
    left.metric("Files", len(files))
    right.metric("Chunks", len(st.session_state.chunks))

    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []


# plain icons instead of the default chat faces
AVATARS = {"user": ":material/person:", "assistant": ":material/description:"}


def show_sources(results):
    with st.expander("Sources"):
        for chunk, score in results:
            meta = chunk["metadata"]
            st.markdown(f"**{meta['source']}** · page {meta['page']}")
            st.text(chunk["text"])


# show the conversation so far
for message in st.session_state.messages:
    with st.chat_message(message["role"], avatar=AVATARS[message["role"]]):
        st.markdown(message["content"])
        if message.get("sources"):
            show_sources(message["sources"])

question = st.chat_input("Ask about your documents")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user", avatar=AVATARS["user"]):
        st.markdown(question)

    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        results = []
        try:
            results = retrieve(question, st.session_state.index, st.session_state.chunks)
            with st.spinner("Thinking..."):
                answer = generate_answer(question, results)
        except Exception as error:
            answer = f"Something went wrong: {error}"

        st.markdown(answer)
        show_sources(results)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": results}
    )
