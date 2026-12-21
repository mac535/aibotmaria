import streamlit as st

from config import CHUNK_OVERLAP, CHUNK_SIZE, GROQ_API_KEY, TOP_K
from ingest import process_file
from llm import stream_rag_answer
from vectordb import add_documents, clear_collection, get_collection, query_documents

st.set_page_config(page_title="RAG Chatbot", page_icon="💬")
st.title("RAG Chatbot")

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Documents")
    if not GROQ_API_KEY or GROQ_API_KEY == "your_groq_api_key_here":
        st.error("Missing `GROQ_API_KEY`. Add it to your `.env` file.")

    uploaded_files = st.file_uploader(
        "Upload documents (.pdf, .txt, .md)",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )

    if st.button("Index Documents", use_container_width=True, disabled=not uploaded_files):
        total_chunks = 0
        try:
            with st.spinner("Chunking and embedding..."):
                for uploaded in uploaded_files:
                    chunks = process_file(
                        uploaded.name,
                        uploaded.getvalue(),
                        chunk_size=CHUNK_SIZE,
                        overlap=CHUNK_OVERLAP,
                    )
                    total_chunks += add_documents(chunks)
            st.success(f"Indexed {total_chunks} chunk(s) from {len(uploaded_files)} file(s).")
        except Exception as exc:
            st.error(f"Error: {exc}")

    st.metric("Indexed Chunks", get_collection().count())

    if st.button("Clear DB", use_container_width=True):
        clear_collection()
        st.session_state.messages = []
        st.rerun()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources"):
                for src in msg["sources"]:
                    st.markdown(f"**{src['source']}** (chunk {src['chunk_index']}): {src['text']}")

if prompt := st.chat_input("Ask a question about your documents..."):
    prior_history = list(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            contexts = query_documents(prompt, n_results=TOP_K)
            answer = st.write_stream(
                stream_rag_answer(
                    question=prompt,
                    contexts=contexts,
                    history=prior_history,
                )
            )
            if contexts:
                with st.expander("Sources"):
                    for src in contexts:
                        st.markdown(f"**{src['source']}** (chunk {src['chunk_index']}): {src['text']}")
            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "sources": contexts}
            )
        except Exception as exc:
            st.error(f"Error: {exc}")
