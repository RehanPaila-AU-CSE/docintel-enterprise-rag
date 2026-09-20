"""
DocIntel RAG Engine
===================
Portfolio-grade Retrieval-Augmented Generation implementation showcasing:
- PDF Ingestion & Text Extraction via pypdf
- Overlapping Sliding Window Chunking with configurable trade-offs
- Vector Embeddings via Google GenAI SDK (text-embedding-004)
- Persistent Vector Storage & Cosine Similarity via ChromaDB
- Strict Context-Grounded Prompting with Hallucination Safeguards
- Generation via Gemini 2.5 Flash with Exact Page Citations
"""

from __future__ import annotations

import os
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


class DocIntelRAG:
    """
    Enterprise RAG orchestration class integrating Google GenAI SDK and ChromaDB.
    """

    DEFAULT_COLLECTION = "pdf_knowledge_base"
    EMBEDDING_MODEL = "text-embedding-004"
    GENERATION_MODEL = "gemini-2.5-flash"

    def __init__(
        self,
        api_key: str,
        db_path: str = "./chroma_db",
        collection_name: str = DEFAULT_COLLECTION,
    ):
        if not api_key:
            raise ValueError("A valid Gemini API key is required to initialize DocIntelRAG.")
            
        self.api_key = api_key
        self.db_path = db_path
        self.collection_name = collection_name
        
        # Initialize Google GenAI client
        self.client = genai.Client(api_key=self.api_key)
        
        # Initialize ChromaDB persistent storage with cosine similarity metric
        self.chroma_client = chromadb.PersistentClient(
            path=self.db_path,
            settings=Settings(anonymized_telemetry=False)
        )
        self.collection = self.chroma_client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )

    def get_embedding(self, text: str, task_type: str = "RETRIEVAL_DOCUMENT") -> List[float]:
        """
        Generates vector embeddings using the official Google GenAI SDK.
        
        Note on task_type:
        - RETRIEVAL_DOCUMENT optimizes embeddings for stored document passages.
        - RETRIEVAL_QUERY optimizes embeddings for asymmetric user questions.
        """
        response = self.client.models.embed_content(
            model=self.EMBEDDING_MODEL,
            contents=text,
            config=types.EmbedContentConfig(task_type=task_type),
        )
        return response.embeddings[0].values

    def batch_get_embeddings(
        self, texts: List[str], task_type: str = "RETRIEVAL_DOCUMENT"
    ) -> List[List[float]]:
        """
        Embeds a batch of texts sequentially or via API batching.
        """
        embeddings: List[List[float]] = []
        for t in texts:
            embeddings.append(self.get_embedding(t, task_type=task_type))
        return embeddings

    def index_document(
        self,
        file: Any,
        filename: Optional[str] = None,
        chunk_size: int = 800,
        overlap: int = 150,
        batch_size: int = 25,
    ) -> int:
        """
        Ingests a PDF, chunks text, generates embeddings, and upserts into ChromaDB.
        Returns total number of chunks indexed.
        """
        resolved_name = filename or getattr(file, "name", "uploaded_document.pdf")
        pages = extract_text_from_pdf(file)
        chunks = chunk_text(pages, resolved_name, chunk_size=chunk_size, overlap=overlap)
        
        if not chunks:
            return 0

        # Upsert in manageable batches to respect rate limits and memory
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

    def retrieve(self, query: str, n_results: int = 3) -> List[RetrievalResult]:
        """
        Retrieves top-K most similar chunks from ChromaDB using cosine distance.
        """
        if self.collection.count() == 0:
            return []

        # Embed user query with asymmetric RETRIEVAL_QUERY task type
        query_vector = self.get_embedding(query, task_type="RETRIEVAL_QUERY")
        
        results = self.collection.query(
            query_embeddings=[query_vector],
            n_results=min(n_results, self.collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        retrieved: List[RetrievalResult] = []
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0] if "distances" in results else [0.0] * len(docs)

        for doc, meta, dist in zip(docs, metas, distances):
            # For cosine distance (range 0 to 2), similarity is approximately 1.0 - distance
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

    def generate_grounded_answer(
        self,
        query: str,
        n_results: int = 3,
    ) -> Dict[str, Any]:
        """
        Executes complete RAG cycle:
        1. Retrieve top-K chunks
        2. Construct strict anti-hallucination grounding prompt
        3. Call Gemini 2.5 Flash
        4. Return answer + source citations + raw context
        """
        retrieved_chunks = self.retrieve(query, n_results=n_results)
        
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

        # Production grounding prompt to enforce strict fidelity to context
        prompt = f"""You are a strict technical assistant answering questions based ONLY on the provided context.
If the information is not present in the context, explicitly say: 'I cannot find that information in the provided document.'

CONTEXT:
{context_str}

QUESTION:
{query}

ANSWER (Include exact page citations in your response):"""

        response = self.client.models.generate_content(
            model=self.GENERATION_MODEL,
            contents=prompt,
        )

        return {
            "answer": response.text or "Unable to generate an answer.",
            "retrieved_chunks": retrieved_chunks,
            "prompt": prompt,
        }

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
