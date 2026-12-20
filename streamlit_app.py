import os
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
st.set_page_config(page_title="DocQuery AI", page_icon="📄", layout="centered")
st.title("📄 DocQuery AI")
st.caption("Upload a PDF and ask questions using retrieval-augmented generation.")

with st.sidebar:
    st.subheader("Service status")
    try:
        health = requests.get(f"{API_URL}/health", timeout=10)
        health.raise_for_status()
        st.success(f"API online · {health.json().get('indexed_chunks', 0)} indexed chunks")
    except requests.RequestException:
        st.error("API unavailable. Check API_URL and backend deployment.")
    st.caption("Only upload documents you have permission to use.")

uploaded = st.file_uploader("Upload a PDF document", type=["pdf"])
if uploaded and st.button("Index PDF", type="primary"):
    with st.spinner("Extracting text and creating embeddings..."):
        try:
            result = requests.post(
                f"{API_URL}/documents",
                files={"file": (uploaded.name, uploaded.getvalue(), "application/pdf")},
                timeout=300
            )
            result.raise_for_status()
            st.success(f"Indexed {result.json()['chunks_added']} text chunks from {uploaded.name}.")
        except requests.RequestException as exc:
            detail = getattr(getattr(exc, "response", None), "text", str(exc))
            st.error(f"Upload failed: {detail}")

st.divider()
st.subheader("Ask your documents")
question = st.text_area("Enter a question", placeholder="What are the key points in this document?")
if st.button("Ask", disabled=not question.strip()):
    with st.spinner("Searching documents and generating an answer..."):
        try:
            result = requests.post(f"{API_URL}/ask", json={"question": question}, timeout=180)
            result.raise_for_status()
            data = result.json()
            st.markdown("### Answer")
            st.write(data["answer"])
            st.markdown("### Retrieved sources")
            for source in data.get("sources", []):
                st.write(f"- {source['filename']} · similarity: {source['similarity']}")
        except requests.RequestException as exc:
            detail = getattr(getattr(exc, "response", None), "text", str(exc))
            st.error(f"Question failed: {detail}")
