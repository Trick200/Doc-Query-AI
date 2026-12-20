import os
import json
import uuid
from typing import List

import faiss
import numpy as np
import fitz
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer
from sqlalchemy import create_engine, text
from openai import OpenAI

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./docquery.db")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL") or None
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "900"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
TOP_K = int(os.getenv("TOP_K", "4"))
MAX_FILE_MB = int(os.getenv("MAX_FILE_MB", "15"))

connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, pool_pre_ping=True, connect_args=connect_args)

app = FastAPI(title="DocQuery AI", version="1.0.0")
embedder = SentenceTransformer(EMBEDDING_MODEL)
client = OpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL) if OPENAI_API_KEY else None

# In-memory FAISS index is rebuilt from database rows when the service starts.
faiss_index = None
indexed_rows = []

def init_db():
    with engine.begin() as conn:
        conn.execute(text("""
        CREATE TABLE IF NOT EXISTS document_chunks (
            id VARCHAR(64) PRIMARY KEY,
            filename VARCHAR(255) NOT NULL,
            chunk_text TEXT NOT NULL,
            embedding TEXT NOT NULL
        )
        """))

def split_text(value: str) -> List[str]:
    value = " ".join(value.split())
    if not value:
        return []
    chunks, start = [], 0
    while start < len(value):
        end = min(start + CHUNK_SIZE, len(value))
        chunks.append(value[start:end])
        if end == len(value):
            break
        start = max(end - CHUNK_OVERLAP, start + 1)
    return chunks

def build_index():
    global faiss_index, indexed_rows
    with engine.begin() as conn:
        rows = conn.execute(text(
            "SELECT id, filename, chunk_text, embedding FROM document_chunks"
        )).mappings().all()
    indexed_rows = [dict(row) for row in rows]
    if not indexed_rows:
        faiss_index = None
        return
    vectors = np.asarray(
        [json.loads(row["embedding"]) for row in indexed_rows], dtype="float32"
    )
    faiss.normalize_L2(vectors)
    faiss_index = faiss.IndexFlatIP(vectors.shape[1])
    faiss_index.add(vectors)

@app.on_event("startup")
def startup():
    init_db()
    build_index()

@app.get("/health")
def health():
    return {"status": "ok", "indexed_chunks": len(indexed_rows)}

@app.post("/documents")
async def upload_document(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Please upload a PDF file.")
    raw = await file.read()
    if len(raw) > MAX_FILE_MB * 1024 * 1024:
        raise HTTPException(413, f"File is larger than {MAX_FILE_MB} MB.")
    try:
        pdf = fitz.open(stream=raw, filetype="pdf")
        extracted = "\n".join(page.get_text() for page in pdf)
        pdf.close()
    except Exception as exc:
        raise HTTPException(400, "Could not read this PDF.") from exc

    chunks = split_text(extracted)
    if not chunks:
        raise HTTPException(400, "No readable text found. Scanned PDFs need OCR.")
    vectors = embedder.encode(chunks, convert_to_numpy=True, normalize_embeddings=True)
    filename = os.path.basename(file.filename)[:250]
    with engine.begin() as conn:
        for chunk, vector in zip(chunks, vectors):
            conn.execute(text("""
                INSERT INTO document_chunks (id, filename, chunk_text, embedding)
                VALUES (:id, :filename, :chunk_text, :embedding)
            """), {
                "id": str(uuid.uuid4()),
                "filename": filename,
                "chunk_text": chunk,
                "embedding": json.dumps(vector.tolist())
            })
    build_index()
    return {"message": "PDF indexed successfully", "filename": filename, "chunks_added": len(chunks)}

class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1500)

@app.post("/ask")
def ask(request: AskRequest):
    if faiss_index is None or not indexed_rows:
        raise HTTPException(400, "Upload a PDF before asking a question.")
    if client is None:
        raise HTTPException(503, "LLM is not configured. Set OPENAI_API_KEY in the environment.")
    query_vector = embedder.encode(
        [request.question], convert_to_numpy=True, normalize_embeddings=True
    ).astype("float32")
    scores, positions = faiss_index.search(query_vector, min(TOP_K, len(indexed_rows)))
    context_parts, sources = [], []
    for score, position in zip(scores[0], positions[0]):
        if position < 0:
            continue
        row = indexed_rows[int(position)]
        context_parts.append(row["chunk_text"])
        sources.append({"filename": row["filename"], "similarity": round(float(score), 3)})
    context = "\n\n---\n\n".join(context_parts)
    response = client.chat.completions.create(
        model=LLM_MODEL,
        temperature=0.2,
        messages=[
            {"role": "system", "content":
             "Answer using only the supplied document context. If the answer is not in the context, say you could not find it in the uploaded documents. Do not invent facts."},
            {"role": "user", "content": f"DOCUMENT CONTEXT:\n{context}\n\nQUESTION:\n{request.question}"}
        ]
    )
    answer = response.choices[0].message.content or "No answer returned."
    return {"answer": answer, "sources": sources}
