from __future__ import annotations

import os
import hashlib
import pickle
from typing import List, Dict, Any, Tuple, Optional, Callable

import numpy as np
import faiss
import fitz  # PyMuPDF

from .chunking import chunk_document


def _ensure_dir(path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    denom = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12
    return mat / denom


def _uid_for_chunk(source: str, page: Optional[int], chunk_text: str) -> str:
    h = hashlib.sha1()
    h.update(source.encode("utf-8", errors="ignore"))
    h.update(b"||")
    h.update(str(page if page is not None else "").encode("utf-8"))
    h.update(b"||")
    h.update(chunk_text.encode("utf-8", errors="ignore"))
    return h.hexdigest()


def load_doc_store(doc_store_path: str) -> List[Dict[str, Any]]:
    if os.path.exists(doc_store_path):
        with open(doc_store_path, "rb") as f:
            return pickle.load(f)
    return []


def save_doc_store(doc_store: List[Dict[str, Any]], doc_store_path: str) -> None:
    _ensure_dir(doc_store_path)
    with open(doc_store_path, "wb") as f:
        pickle.dump(doc_store, f)


def load_or_create_index(index_path: str, dim: int) -> faiss.Index:
    if os.path.exists(index_path):
        return faiss.read_index(index_path)
    # Use Inner Product over normalized embeddings => cosine similarity
    return faiss.IndexFlatIP(dim)


def save_index(index: faiss.Index, index_path: str) -> None:
    _ensure_dir(index_path)
    faiss.write_index(index, index_path)


def index_text_documents(
    docs: List[Dict[str, Any]],
    *,
    embedder,
    index_path: str,
    doc_store_path: str,
    batch_size: int = 64,
) -> Tuple[int, int]:
    """
    Index arbitrary documents:
      docs = [{ "text": str, "metadata": dict }, ...]
    Returns: (added_chunks, skipped_chunks)
    """
    if not docs:
        return 0, 0

    doc_store = load_doc_store(doc_store_path)

    # Build existing uid set to avoid duplicates
    existing_uids = set()
    for d in doc_store:
        uid = d.get("metadata", {}).get("uid")
        if uid:
            existing_uids.add(uid)

    # Determine embedding dimension
    test_vec = embedder.encode(["test"], show_progress_bar=False)
    dim = int(test_vec.shape[1])

    index = load_or_create_index(index_path, dim)

    texts_to_add: List[str] = []
    metas_to_add: List[Dict[str, Any]] = []
    skipped = 0

    for doc in docs:
        text = (doc.get("text") or "").strip()
        if not text:
            continue

        md = dict(doc.get("metadata") or {})
        source = str(md.get("source") or md.get("path") or "unknown_source")
        page = md.get("page", None)
        uid = md.get("uid") or _uid_for_chunk(source, page, text)
        if uid in existing_uids:
            skipped += 1
            continue

        md["uid"] = uid
        md.setdefault("doc_type", "unknown")
        md.setdefault("source", source)
        md.setdefault("page", page)

        texts_to_add.append(text)
        metas_to_add.append(md)

    added = 0
    for i in range(0, len(texts_to_add), batch_size):
        batch_texts = texts_to_add[i : i + batch_size]
        emb = embedder.encode(batch_texts, show_progress_bar=False)
        emb = np.asarray(emb, dtype=np.float32)
        emb = _l2_normalize(emb)
        index.add(emb)

        for j, t in enumerate(batch_texts):
            doc_store.append({"text": t, "metadata": metas_to_add[i + j]})
        added += len(batch_texts)

    save_index(index, index_path)
    save_doc_store(doc_store, doc_store_path)

    return added, skipped


def _extract_pdf_metadata(pdf_doc: fitz.Document) -> Dict[str, Any]:
    md = pdf_doc.metadata or {}
    title = md.get("title") or None
    author = md.get("author") or None
    creation = md.get("creationDate") or md.get("modDate") or ""
    year = None
    if isinstance(creation, str):
        digits = "".join([c for c in creation if c.isdigit()])
        if len(digits) >= 4:
            year = digits[:4]
    return {"title": title, "author": author, "year": year}


def index_pdf_folder(
    pdf_folder: str,
    *,
    embedder,
    index_path: str,
    doc_store_path: str,
    chunk_size: int,
    chunk_overlap: int,
    doc_type: str = "document",
) -> Tuple[int, int]:
    """
    Keeps your original manual folder indexing (still works).
    """
    if not os.path.isdir(pdf_folder):
        raise FileNotFoundError(f"Folder not found: {pdf_folder}")

    pdf_paths = [
        os.path.join(pdf_folder, p)
        for p in os.listdir(pdf_folder)
        if p.lower().endswith(".pdf")
    ]
    pdf_paths.sort()

    return index_pdf_files(
        pdf_paths,
        embedder=embedder,
        index_path=index_path,
        doc_store_path=doc_store_path,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        doc_type_resolver=lambda _p: doc_type,
    )


def index_pdf_files(
    pdf_paths: List[str],
    *,
    embedder,
    index_path: str,
    doc_store_path: str,
    chunk_size: int,
    chunk_overlap: int,
    doc_type_resolver: Optional[Callable[[str], str]] = None,
) -> Tuple[int, int]:
    """
    Index specific PDF files, with optional per-file doc_type resolution.
    This enables automatic indexing of mixed PDF types in one pass.
    """
    pdf_paths = [p for p in pdf_paths if os.path.isfile(p) and p.lower().endswith(".pdf")]
    if not pdf_paths:
        return 0, 0

    docs: List[Dict[str, Any]] = []

    for path in sorted(pdf_paths):
        try:
            doc = fitz.open(path)
        except Exception:
            continue

        base_md = _extract_pdf_metadata(doc)
        inferred_type = doc_type_resolver(path) if doc_type_resolver else "document"

        for page_idx in range(doc.page_count):
            page = doc.load_page(page_idx)
            text = (page.get_text("text") or "").strip()
            if not text:
                continue

            chunks = chunk_document(text, chunk_size, chunk_overlap)
            for ci, chunk in enumerate(chunks):
                md = {
                    "doc_type": inferred_type,
                    "source": path,
                    "path": path,
                    "page": page_idx + 1,
                    "chunk_id": ci,
                    **base_md,
                }
                docs.append({"text": chunk, "metadata": md})

        doc.close()

    return index_text_documents(
        docs,
        embedder=embedder,
        index_path=index_path,
        doc_store_path=doc_store_path,
    )
