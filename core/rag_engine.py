"""
DocIntel RAG Engine
===================
Portfolio-grade Retrieval-Augmented Generation implementation showcasing:
- PDF Ingestion & Text Extraction via pypdf
- Overlapping Sliding Window Chunking with configurable trade-offs
- Vector Embeddings via Google GenAI SDK (gemini-embedding-001)
- Persistent Vector Storage & Cosine Similarity via ChromaDB
- Strict Context-Grounded Prompting with Hallucination Safeguards
- Generation via Gemini 3.8 Flash with Exact Page Citations
"""

from __future__ import annotations

import os
import math
import time
import json
import uuid
from datetime import datetime
from dataclasses import dataclass, asdict
from typing import Any, BinaryIO, List, Dict, Optional, Tuple, Union
from pypdf import PdfReader
import chromadb
from chromadb.config import Settings
from google import genai
from google.genai import types


@dataclass
class ChunkInfo:
    """Metadata and content for an individual text chunk."""
    text: str
    page: int
    filename: str
    chunk_index: int
    char_count: int

    def to_metadata(self) -> Dict[str, Any]:
        return {
            "page": self.page,
            "filename": self.filename,
            "chunk_index": self.chunk_index,
            "char_count": self.char_count,
        }


@dataclass
class RetrievalResult:
    """Represents a retrieved chunk with similarity metrics."""
    text: str
    page: int
    filename: str
    chunk_index: int
    distance: float
    similarity_score: float  # Computed as max(0.0, 1.0 - distance) for cosine distance

    @property
    def citation(self) -> str:
        return f"{self.filename}, Page {self.page} (Chunk {self.chunk_index + 1})"


def extract_text_from_pdf(file: Union[str, BinaryIO]) -> List[Tuple[int, str]]:
    """
    Extracts text page by page from a PDF file path or file-like object.
    
    Returns:
        List of tuples: (page_number (1-indexed), normalized_text)
    """
    pdf_reader = PdfReader(file)
    pages_data: List[Tuple[int, str]] = []
    
    for page_idx, page in enumerate(pdf_reader.pages):
        raw_text = page.extract_text() or ""
        # Clean up repeated whitespaces, tabs, and uniform newlines
        clean_text = " ".join(raw_text.split())
        pages_data.append((page_idx + 1, clean_text))
        
    return pages_data


def chunk_text(
    pages_data: List[Tuple[int, str]],
    filename: str,
    chunk_size: int = 800,
    overlap: int = 150,
    min_chunk_length: int = 50,
) -> List[ChunkInfo]:
    """
    Splits page-extracted text into overlapping chunks while preserving page metadata.
    
    Chunking Trade-offs:
    - Larger chunks (e.g. 1500 chars): Capture broader paragraph context, but dilute vector
      focus and increase prompt token cost.
    - Smaller chunks (e.g. 400 chars): Provide precise vector matching, but can fragment sentences
      and lose critical surrounding context.
    - Overlap (e.g. 150 chars): Bridges conceptual boundaries between adjacent windows so phrases
      split across boundaries are not lost.
    """
    if chunk_size <= overlap:
        raise ValueError(f"chunk_size ({chunk_size}) must be strictly greater than overlap ({overlap})")

    chunks: List[ChunkInfo] = []
    global_chunk_idx = 0

    for page_num, text in pages_data:
        if not text.strip():
            continue
            
        start = 0
        text_len = len(text)
        
        while start < text_len:
            end = start + chunk_size
            chunk_str = text[start:end].strip()
            
            # Filter out trivially short or noisy fragments
            if len(chunk_str) >= min_chunk_length:
                chunks.append(
                    ChunkInfo(
                        text=chunk_str,
                        page=page_num,
                        filename=filename,
                        chunk_index=global_chunk_idx,
                        char_count=len(chunk_str),
                    )
                )
                global_chunk_idx += 1
                
            # Advance sliding window by step size (chunk_size - overlap)
            start += (chunk_size - overlap)

    return chunks


def extract_and_chunk(
    file: Any,
    filename: Optional[str] = None,
    chunk_size: int = 800,
    overlap: int = 150,
) -> List[Dict[str, Any]]:
    """
    Unified extraction and chunking pipeline matching standard guide interface.
    Returns list of dicts with 'text' and 'metadata'.
    """
    resolved_name = filename or getattr(file, "name", "uploaded_document.pdf")
    pages = extract_text_from_pdf(file)
    chunk_objs = chunk_text(pages, resolved_name, chunk_size=chunk_size, overlap=overlap)
    return [{"text": c.text, "metadata": c.to_metadata()} for c in chunk_objs]


HISTORY_FILE = "./chat_history.json"
CONFIG_FILE = "./rag_config.json"


def get_system_config() -> Dict[str, Any]:
    """Loads system active configuration (selected backend & model)."""
    default = {
        "provider": "ollama",
        "cloud_model": "gemini-3.5-flash",
        "local_model": "gemma4:12b",
    }
    if not os.path.exists(CONFIG_FILE):
        return default
    try:
        with open(CONFIG_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            default.update(data)
            return default
    except Exception:
        return default


def set_system_config(
    provider: Optional[str] = None,
    cloud_model: Optional[str] = None,
    local_model: Optional[str] = None,
) -> Dict[str, Any]:
    """Updates system active configuration so UI refreshes and API stay in sync."""
    cfg = get_system_config()
    if provider:
        cfg["provider"] = provider.lower()
    if cloud_model:
        cfg["cloud_model"] = cloud_model
    if local_model:
        cfg["local_model"] = local_model
    try:
        with open(CONFIG_FILE, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)
    except Exception as e:
        print(f"Error saving system config: {e}")
    return cfg


def load_history() -> List[Dict[str, Any]]:
    """Loads query history from persistent JSON storage."""
    if not os.path.exists(HISTORY_FILE):
        return []
    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []

get_history = load_history


def save_history(history: List[Dict[str, Any]]) -> None:
    """Saves query history to persistent JSON storage."""
    try:
        with open(HISTORY_FILE, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2, ensure_ascii=False)
    except Exception as e:
        print(f"Error saving chat history: {e}")


def add_history_entry(
    question: str,
    answer: str,
    provider: str,
    model: str,
    sources: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Records a completed Q&A turn into persistent history."""
    entry = {
        "id": str(uuid.uuid4())[:8],
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "question": question,
        "answer": answer,
        "provider": provider,
        "model": model,
        "sources": sources,
    }
    history = load_history()
    history.insert(0, entry)
    if len(history) > 100:
        history = history[:100]
    save_history(history)
    return entry


def delete_history_entry(entry_id: str) -> bool:
    """Deletes a single history item by id."""
    history = load_history()
    filtered = [h for h in history if h.get("id") != entry_id]
    save_history(filtered)
    return len(filtered) < len(history)


def delete_history_entries(entry_ids: List[str]) -> int:
    """Deletes multiple history items by their IDs."""
    history = load_history()
    to_delete = set(entry_ids)
    filtered = [h for h in history if h.get("id") not in to_delete]
    save_history(filtered)
    return len(history) - len(filtered)


def clear_all_history() -> None:
    """Wipes all Q&A history."""
    save_history([])


class DocIntelRAG:
    """
    Enterprise Hybrid RAG orchestration class supporting:
    - Unified Vector Storage: Single ChromaDB collection (docintel_db) for both Local & Cloud
    - Unified Free Embeddings: nomic-embed-text (768d) runs locally via Ollama with $0 cost
    - Dynamic Answering: Query the exact same database using Gemini Cloud OR Local Ollama
    - Document Management: Per-document inspection, chunk tracking, and deletion
    - Persistent History: Audit log of all questions, answers, models, and citations
    """

    DEFAULT_COLLECTION = "docintel_db"
    DEFAULT_EMBEDDING_MODEL = "nomic-embed-text"
    DEFAULT_LOCAL_GENERATION = "gemma4:12b"
    DEFAULT_CLOUD_GENERATION = "gemini-3.8-flash"

    def __init__(
        self,
        api_key: Optional[str] = None,
        provider: str = "ollama",
        db_path: str = "./chroma_db",
        collection_name: str = DEFAULT_COLLECTION,
        generation_model: Optional[str] = None,
        embedding_model: Optional[str] = None,
    ):
        self.provider = provider.lower()
        self.db_path = db_path
        self.collection_name = collection_name or self.DEFAULT_COLLECTION
        self.embedding_model = embedding_model or self.DEFAULT_EMBEDDING_MODEL

        # Initialize Ollama client for unified local embeddings & local generation
        try:
            import ollama
            self.ollama = ollama
        except ImportError:
            self.ollama = None

        if self.provider == "gemini":
            env_key = api_key or os.environ.get("GEMINI_API_KEY", "")
            if not env_key:
                raise ValueError("A valid Gemini API key is required when using the Gemini provider.")
            self.api_key = env_key
            self.generation_model = generation_model or self.DEFAULT_CLOUD_GENERATION
            self.client = genai.Client(api_key=self.api_key)
        elif self.provider == "ollama":
            self.api_key = None
            self.generation_model = generation_model or self.DEFAULT_LOCAL_GENERATION
            if self.ollama is None:
                raise ImportError("Please install the ollama package: pip install ollama")
        else:
            raise ValueError(f"Unknown provider '{provider}'. Must be 'gemini' or 'ollama'.")

        # Initialize ChromaDB persistent storage with cosine similarity metric
        self.chroma_client = chromadb.PersistentClient(
            path=self.db_path,
            settings=Settings(anonymized_telemetry=False)
        )
        self.collection = self.chroma_client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )

    @staticmethod
    def _l2_normalize(vec: List[float]) -> List[float]:
        """L2-normalizes a vector so cosine similarity works cleanly at 768 dims."""
        norm = math.sqrt(sum(x * x for x in vec))
        return [x / norm for x in vec] if norm > 0 else vec

    def _embed_with_gemini(self, text: str, task_type: str = "RETRIEVAL_DOCUMENT") -> List[float]:
        """Generates a 768d L2-normalized embedding via Google GenAI gemini-embedding-001."""
        client = getattr(self, "client", None)
        if client is None:
            env_key = os.environ.get("GEMINI_API_KEY", "").strip()
            if not env_key:
                raise RuntimeError("No embedding provider available (Ollama is not running and no Gemini API key).")
            client = genai.Client(api_key=env_key)
        response = client.models.embed_content(
            model="gemini-embedding-001",
            contents=text,
            config=types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=768,
            ),
        )
        return self._l2_normalize(list(response.embeddings[0].values))

    def get_embedding(self, text: str, task_type: str = "RETRIEVAL_DOCUMENT") -> List[float]:
        """
        Generates 768d vector embeddings.
        Uses Google GenAI (gemini-embedding-001, 768d L2-normalized) when provider == 'gemini'
        or if Ollama is unreachable; otherwise uses local Ollama nomic-embed-text.
        """
        if self.provider == "gemini":
            return self._embed_with_gemini(text, task_type=task_type)

        if self.ollama is not None:
            try:
                prefix = "search_document: " if task_type == "RETRIEVAL_DOCUMENT" else "search_query: "
                response = self.ollama.embed(
                    model=self.embedding_model,
                    input=f"{prefix}{text}",
                )
                return response["embeddings"][0]
            except Exception:
                # Ollama unreachable; fall back to Gemini 768d embeddings if key is available
                return self._embed_with_gemini(text, task_type=task_type)

        return self._embed_with_gemini(text, task_type=task_type)

    def batch_get_embeddings(
        self, texts: List[str], task_type: str = "RETRIEVAL_DOCUMENT"
    ) -> List[List[float]]:
        """
        Embeds a batch of texts sequentially or via batching.
        """
        return [self.get_embedding(t, task_type=task_type) for t in texts]

    def index_document(
        self,
        file: Any,
        filename: Optional[str] = None,
        chunk_size: int = 800,
        overlap: int = 150,
        batch_size: int = 25,
    ) -> int:
        """
        Ingests a PDF, chunks text, generates embeddings, and upserts into unified ChromaDB collection.
        Returns total number of chunks indexed.
        """
        resolved_name = filename or getattr(file, "name", "uploaded_document.pdf")
        pages = extract_text_from_pdf(file)
        chunks = chunk_text(pages, resolved_name, chunk_size=chunk_size, overlap=overlap)

        if not chunks:
            return 0

        # Upsert in batches to respect memory
        total_chunks = len(chunks)
        for i in range(0, total_chunks, batch_size):
            batch = chunks[i : i + batch_size]
            ids = [f"{resolved_name}_chunk_{c.chunk_index}" for c in batch]
            texts = [c.text for c in batch]
            metadatas = [c.to_metadata() for c in batch]
            vectors = [self.get_embedding(t, task_type="RETRIEVAL_DOCUMENT") for t in texts]

            self.collection.upsert(
                ids=ids,
                embeddings=vectors,
                documents=texts,
                metadatas=metadatas,
            )

        return total_chunks

    def retrieve(
        self,
        query: str,
        n_results: int = 3,
        filter_filename: Optional[str] = None,
    ) -> List[RetrievalResult]:
        """
        Retrieves top-K most similar chunks from ChromaDB using cosine distance.
        Supports optional metadata filtering by filename.
        """
        if self.collection.count() == 0:
            return []

        # Embed query
        query_vector = self.get_embedding(query, task_type="RETRIEVAL_QUERY")

        query_kwargs: Dict[str, Any] = {
            "query_embeddings": [query_vector],
            "n_results": min(n_results, self.collection.count()),
            "include": ["documents", "metadatas", "distances"],
        }
        if filter_filename and filter_filename != "All Documents":
            query_kwargs["where"] = {"filename": filter_filename}

        results = self.collection.query(**query_kwargs)

        retrieved: List[RetrievalResult] = []
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0] if "distances" in results else [0.0] * len(docs)

        for doc, meta, dist in zip(docs, metas, distances):
            similarity = max(0.0, min(1.0, 1.0 - dist))
            retrieved.append(
                RetrievalResult(
                    text=doc,
                    page=int(meta.get("page", 1)),
                    filename=str(meta.get("filename", "unknown")),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    distance=float(dist),
                    similarity_score=round(similarity, 4),
                )
            )

        return retrieved

    def _generate_with_resilience(self, prompt: str) -> str:
        """
        Executes generation using local Ollama or Google GenAI with fallback.
        """
        if self.provider == "ollama":
            response = self.ollama.chat(
                model=self.generation_model,
                messages=[{"role": "user", "content": prompt}],
            )
            return response["message"]["content"]

        candidate_models = [self.generation_model, "gemini-3.5-flash", "gemma-4-26b-a4b-it"]
        candidate_models = list(dict.fromkeys(candidate_models))

        last_exception = None
        for model_name in candidate_models:
            try:
                response = self.client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                )
                if response and response.text:
                    self.active_generation_model = model_name
                    return response.text
            except Exception as ex:
                last_exception = ex
                err_str = str(ex).lower()
                # If daily quota limit hit or 503 high demand/unavailable, failover immediately to next model
                if any(x in err_str for x in ["per day", "limit: 20", "daily", "503", "unavailable", "high demand"]):
                    continue
                # For any other transient error, retry once
                try:
                    time.sleep(0.5)
                    response = self.client.models.generate_content(
                        model=model_name,
                        contents=prompt,
                    )
                    if response and response.text:
                        self.active_generation_model = model_name
                        return response.text
                except Exception as inner_ex:
                    last_exception = inner_ex
                    continue

        if last_exception:
            raise last_exception
        return "Unable to generate an answer."

    def query(
        self,
        question: str,
        top_k: int = 3,
        filter_filename: Optional[str] = None,
        save_to_history: bool = True,
    ) -> Dict[str, Any]:
        """Convenience alias for generate_grounded_answer."""
        return self.generate_grounded_answer(
            query=question,
            n_results=top_k,
            filter_filename=filter_filename,
            save_to_history=save_to_history,
        )

    def generate_grounded_answer(
        self,
        query: str,
        n_results: int = 3,
        filter_filename: Optional[str] = None,
        save_to_history: bool = True,
    ) -> Dict[str, Any]:
        """
        Executes complete RAG cycle:
        1. Retrieve top-K chunks from unified DB
        2. Construct strict anti-hallucination grounding prompt
        3. Call active generation model (Gemini or Ollama)
        4. Record turn into persistent Q&A history
        5. Return answer + source citations + raw context
        """
        retrieved_chunks = self.retrieve(query, n_results=n_results, filter_filename=filter_filename)

        if not retrieved_chunks:
            return {
                "answer": "No documents found in knowledge base. Please upload and index a PDF document first.",
                "retrieved_chunks": [],
                "prompt": "",
            }

        # Build grounded context blocks with explicit source metadata
        context_blocks = [
            f"[Source: {c.filename}, Page {c.page} (Chunk {c.chunk_index + 1})]:\n{c.text}"
            for c in retrieved_chunks
        ]
        context_str = "\n\n".join(context_blocks)

        prompt = f"""You are a strict technical assistant answering questions based ONLY on the provided context.
If the information is not present in the context, explicitly say: 'I cannot find that information in the provided document.'

CONTEXT:
{context_str}

QUESTION:
{query}

ANSWER (Include exact page citations in your response):"""

        answer_text = self._generate_with_resilience(prompt)

        sources_summary = [
            {
                "filename": c.filename,
                "page": c.page,
                "chunk_index": c.chunk_index,
                "similarity_score": c.similarity_score,
                "text": c.text[:200] + "..." if len(c.text) > 200 else c.text,
            }
            for c in retrieved_chunks
        ]

        if save_to_history:
            add_history_entry(
                question=query,
                answer=answer_text,
                provider=self.provider,
                model=self.generation_model,
                sources=sources_summary,
            )

        return {
            "answer": answer_text,
            "retrieved_chunks": retrieved_chunks,
            "prompt": prompt,
        }

    def list_documents(self) -> List[Dict[str, Any]]:
        """
        Returns structured list of all documents indexed in the collection.
        """
        if self.collection.count() == 0:
            return []
        data = self.collection.get(include=["metadatas"])
        doc_map: Dict[str, Dict[str, Any]] = {}
        for meta in data.get("metadatas", []):
            if not meta:
                continue
            fname = meta.get("filename", "unknown")
            page = meta.get("page", 1)
            chars = meta.get("char_count", 0)
            if fname not in doc_map:
                doc_map[fname] = {
                    "filename": fname,
                    "total_chunks": 0,
                    "pages": set(),
                    "total_chars": 0,
                }
            doc_map[fname]["total_chunks"] += 1
            doc_map[fname]["pages"].add(page)
            doc_map[fname]["total_chars"] += chars

        summary = []
        for fname, info in doc_map.items():
            summary.append({
                "filename": fname,
                "total_chunks": info["total_chunks"],
                "page_count": len(info["pages"]),
                "pages_list": sorted(list(info["pages"])),
                "total_chars": info["total_chars"],
            })
        return sorted(summary, key=lambda x: x["filename"])

    def delete_document(self, filename: str) -> int:
        """
        Deletes all chunks associated with a specific filename from ChromaDB.
        Returns total number of chunks removed.
        """
        if self.collection.count() == 0:
            return 0
        data = self.collection.get(where={"filename": filename})
        ids_to_delete = data.get("ids", [])
        if ids_to_delete:
            self.collection.delete(ids=ids_to_delete)
        return len(ids_to_delete)

    def get_stats(self) -> Dict[str, Any]:
        """Returns diagnostic statistics about the ChromaDB collection."""
        count = self.collection.count()
        filenames = set()
        if count > 0:
            all_meta = self.collection.get(include=["metadatas"])
            for m in all_meta.get("metadatas", []):
                if m and "filename" in m:
                    filenames.add(m["filename"])
        return {
            "total_chunks": count,
            "total_documents": len(filenames),
            "documents": sorted(list(filenames)),
            "collection_name": self.collection_name,
            "db_path": self.db_path,
        }

    def list_all_chunks(self) -> List[Dict[str, Any]]:
        """Returns all indexed chunks with metadata for explorer view."""
        if self.collection.count() == 0:
            return []
        data = self.collection.get(include=["documents", "metadatas"])
        records = []
        for doc, meta in zip(data.get("documents", []), data.get("metadatas", [])):
            records.append({
                "filename": meta.get("filename", "unknown"),
                "page": meta.get("page", 1),
                "chunk_index": meta.get("chunk_index", 0),
                "char_count": len(doc),
                "preview": doc[:120] + "..." if len(doc) > 120 else doc,
                "full_text": doc,
            })
        return sorted(records, key=lambda x: (x["filename"], x["page"], x["chunk_index"]))

    def reset_database(self) -> None:
        """Deletes and recreates the ChromaDB collection to reset state."""
        self.chroma_client.delete_collection(name=self.collection_name)
        self.collection = self.chroma_client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )
