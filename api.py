"""
DocIntel AI - Unified RAG FastAPI Backend
=========================================
REST API wrapping DocIntelRAG with unified storage (docintel_db)
for external integrations (Hermes, WhatsApp, Slackbots, n8n, microservices).
Supports both local Ollama and cloud Gemini inference dynamically.
"""

import os
import socket
from typing import List, Optional, Any, Dict
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn
from dotenv import load_dotenv

load_dotenv(override=True)

from core.rag_engine import (
    DocIntelRAG,
    load_history,
    delete_history_entry,
    delete_history_entries,
    clear_all_history,
    get_system_config,
    set_system_config,
)

app = FastAPI(
    title="DocIntel AI - Unified RAG API",
    description="Unified RAG REST API supporting local Ollama and Gemini Cloud on a single persistent database.",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Unified engine instance
rag = DocIntelRAG(
    provider="ollama",
    collection_name="docintel_db",
)


class AskRequest(BaseModel):
    question: str = Field(..., description="User query about the indexed documents")
    provider: Optional[str] = Field(default=None, description="'ollama' for local AI or 'gemini' for cloud (defaults to UI active backend)")
    model: Optional[str] = Field(default=None, description="Model override (e.g. gemma4:12b, gemini-3.5-flash, or gemma-4-26b-a4b-it)")
    filter_filename: Optional[str] = Field(default=None, description="Restrict search to specific document")
    top_k: int = Field(default=3, ge=1, le=10, description="Number of context chunks to retrieve")


class SourceItem(BaseModel):
    filename: str
    page: int
    chunk_index: int
    similarity_score: float
    text: str


class AskResponse(BaseModel):
    answer: str
    provider: str
    model: str
    sources: List[SourceItem]


class IngestRequest(BaseModel):
    file_path: str = Field(..., description="Local absolute or relative path to PDF file")
    chunk_size: Optional[int] = Field(default=800, ge=200, le=2000)
    overlap: Optional[int] = Field(default=150, ge=0, le=400)


class IngestResponse(BaseModel):
    status: str
    filename: str
    chunks_indexed: int
    collection: str
    total_chunks_in_db: int


class DeleteDocumentResponse(BaseModel):
    status: str
    filename: str
    chunks_deleted: int
    remaining_chunks: int


@app.get("/")
def root():
    stats = rag.get_stats()
    return {
        "status": "online",
        "service": "DocIntel AI Unified RAG API",
        "collection": rag.collection_name,
        "default_provider": rag.provider,
        "embedding_model": rag.embedding_model,
        "generation_model": rag.generation_model,
        "stats": stats,
        "docs_url": "/docs",
    }


def _is_ollama_reachable(host: str = "127.0.0.1", port: int = 11434, timeout: float = 0.5) -> bool:
    """Returns True if local Ollama server is reachable on localhost:11434."""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest):
    if not payload.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    cfg = get_system_config()
    if payload.provider is not None:
        target_provider = payload.provider.lower()
    else:
        target_provider = "ollama" if _is_ollama_reachable() else "gemini"
    
    # Switch provider dynamically if needed
    if target_provider == "gemini":
        gemini_key = os.environ.get("GEMINI_API_KEY", "")
        if not gemini_key:
            raise HTTPException(
                status_code=400,
                detail="Gemini requested but GEMINI_API_KEY is not set in environment/.env.",
            )
        active_rag = DocIntelRAG(
            api_key=gemini_key,
            provider="gemini",
            collection_name=rag.collection_name,
            generation_model=payload.model or cfg.get("cloud_model", "gemini-3.5-flash"),
        )
    else:
        active_rag = DocIntelRAG(
            provider="ollama",
            collection_name=rag.collection_name,
            generation_model=payload.model or cfg.get("local_model", "gemma4:12b"),
        )

    try:
        result = active_rag.generate_grounded_answer(
            query=payload.question.strip(),
            n_results=payload.top_k,
            filter_filename=payload.filter_filename,
            save_to_history=True,
        )
        sources = [
            SourceItem(
                filename=c.filename,
                page=c.page,
                chunk_index=c.chunk_index,
                similarity_score=c.similarity_score,
                text=c.text,
            )
            for c in result.get("retrieved_chunks", [])
        ]
        return AskResponse(
            answer=result.get("answer", "No answer generated."),
            provider=active_rag.provider,
            model=active_rag.generation_model,
            sources=sources,
        )
    except Exception as ex:
        raise HTTPException(status_code=500, detail=str(ex))


@app.post("/ingest", response_model=IngestResponse)
def ingest(payload: IngestRequest):
    resolved_path = os.path.abspath(payload.file_path)
    if not os.path.isfile(resolved_path):
        raise HTTPException(
            status_code=404,
            detail=f"File not found at path: {payload.file_path} (resolved: {resolved_path})",
        )

    if not resolved_path.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported for ingestion.")

    try:
        with open(resolved_path, "rb") as f:
            num_chunks = rag.index_document(
                file=f,
                filename=os.path.basename(resolved_path),
                chunk_size=payload.chunk_size,
                overlap=payload.overlap,
            )
        stats = rag.get_stats()
        return IngestResponse(
            status="success",
            filename=os.path.basename(resolved_path),
            chunks_indexed=num_chunks,
            collection=rag.collection_name,
            total_chunks_in_db=stats["total_chunks"],
        )
    except Exception as ex:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {ex}")


@app.get("/documents")
def list_documents():
    """Returns structured list of all documents stored in the unified database."""
    return {
        "documents": rag.list_documents(),
        "total_documents": len(rag.list_documents()),
        "collection": rag.collection_name,
    }


@app.delete("/documents/{filename}", response_model=DeleteDocumentResponse)
def delete_document(filename: str):
    """Deletes a specific document from the unified database."""
    deleted_count = rag.delete_document(filename)
    if deleted_count == 0:
        raise HTTPException(
            status_code=404,
            detail=f"Document '{filename}' not found or had 0 chunks in database.",
        )
    stats = rag.get_stats()
    return DeleteDocumentResponse(
        status="success",
        filename=filename,
        chunks_deleted=deleted_count,
        remaining_chunks=stats["total_chunks"],
    )


@app.get("/history")
def get_query_history():
    """Returns the persistent Q&A query history."""
    history = load_history()
    return {
        "history": history,
        "total_entries": len(history),
    }


@app.delete("/history/{entry_id}")
def delete_history(entry_id: str):
    """Deletes a single history record by ID."""
    success = delete_history_entry(entry_id)
    if not success:
        raise HTTPException(status_code=404, detail=f"History entry '{entry_id}' not found.")
    return {"status": "success", "deleted_id": entry_id}


@app.delete("/history")
def clear_history():
    """Wipes all Q&A history."""
    clear_all_history()
    return {"status": "success", "message": "All history cleared."}


if __name__ == "__main__":
    uvicorn.run("api:app", host="127.0.0.1", port=8000, reload=False)
