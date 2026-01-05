from __future__ import annotations

import os
import pickle
from typing import List, Dict, Any, Optional

import numpy as np
import faiss

def _l2_normalize(vecs: np.ndarray) -> np.ndarray:
    denom = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
    return vecs / denom

def load_doc_store(doc_store_path: str) -> List[Dict[str, Any]]:
    with open(doc_store_path, "rb") as f:
        return pickle.load(f)

def load_index(index_path: str) -> faiss.Index:
    return faiss.read_index(index_path)

def _parse_iso(s: Optional[str]):
    if not s:
        return None
    try:
        return np.datetime64(s)
    except Exception:
        return None

def _passes_filters(md: Dict[str, Any], filters: Dict[str, Any]) -> bool:
    if not filters:
        return True

    doc_types = filters.get("doc_types")
    if doc_types:
        if md.get("doc_type") not in set(doc_types):
            return False

    symbol = filters.get("symbol")
    if symbol:
        if (md.get("symbol") or "").upper() != symbol.upper():
            return False

    lp = filters.get("lp")
    if lp:
        if (md.get("lp") or "").lower() != lp.lower():
            return False

    venue = filters.get("venue")
    if venue:
        if (md.get("venue") or "").lower() != venue.lower():
            return False

    tmin = _parse_iso(filters.get("time_start"))
    tmax = _parse_iso(filters.get("time_end"))
    if tmin is not None or tmax is not None:
        ms = _parse_iso(md.get("time_start"))
        me = _parse_iso(md.get("time_end"))
        if ms is None or me is None:
            return False
        if tmin is not None and me < tmin:
            return False
        if tmax is not None and ms > tmax:
            return False

    return True

def _try_get_reranker(model_name: str):
    try:
        from sentence_transformers import CrossEncoder
        return CrossEncoder(model_name)
    except Exception:
        return None

def retrieve_chunks(
    query: str,
    *,
    embedder,
    index_path: str,
    doc_store_path: str,
    top_k: int = 8,
    candidate_k: int = 60,
    filters: Optional[Dict[str, Any]] = None,
    rerank: bool = False,
    rerank_model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
) -> List[Dict[str, Any]]:
    """
    Dense retrieval (FAISS) + optional reranking.
    Returns a list of {text, metadata, score, source_id}.
    """
    if not os.path.exists(index_path) or not os.path.exists(doc_store_path):
        return []

    index = load_index(index_path)
    store = load_doc_store(doc_store_path)

    q = embedder.encode([query], show_progress_bar=False)
    q = np.asarray(q, dtype=np.float32)
    q = _l2_normalize(q)

    D, I = index.search(q, min(candidate_k, len(store)))
    cand = []
    for score, idx in zip(D[0].tolist(), I[0].tolist()):
        if idx < 0 or idx >= len(store):
            continue
        item = store[idx]
        md = item.get("metadata", {}) or {}
        if filters and not _passes_filters(md, filters):
            continue
        cand.append({
            "text": item.get("text", ""),
            "metadata": md,
            "score": float(score),
            "store_index": int(idx),
        })

    if not cand:
        return []

    if rerank:
        reranker = _try_get_reranker(rerank_model_name)
        if reranker is not None:
            pairs = [(query, c["text"]) for c in cand]
            scores = reranker.predict(pairs)
            for c, s in zip(cand, scores):
                c["rerank_score"] = float(s)
            cand.sort(key=lambda x: x.get("rerank_score", -1e9), reverse=True)
        else:
            cand.sort(key=lambda x: x["score"], reverse=True)
    else:
        cand.sort(key=lambda x: x["score"], reverse=True)

    out = []
    for i, c in enumerate(cand[:top_k], start=1):
        md = dict(c["metadata"])
        md.setdefault("source", md.get("path") or "unknown_source")
        source_id = f"S{i}"
        out.append({
            "source_id": source_id,
            "text": c["text"],
            "metadata": md,
            "score": c.get("rerank_score", c["score"]),
        })
    return out

def build_context(chunks: List[Dict[str, Any]], max_chars: int = 14000) -> str:
    """
    Builds a context string with explicit source IDs so the model can cite evidence.
    """
    parts = []
    total = 0
    for c in chunks:
        md = c["metadata"]
        header_bits = [c["source_id"], f"type={md.get('doc_type')}"]
        if md.get("symbol"):
            header_bits.append(f"symbol={md.get('symbol')}")
        if md.get("time_start") and md.get("time_end"):
            header_bits.append(f"time={md.get('time_start')}..{md.get('time_end')}")
        if md.get("page"):
            header_bits.append(f"page={md.get('page')}")
        if md.get("lp"):
            header_bits.append(f"lp={md.get('lp')}")
        if md.get("venue"):
            header_bits.append(f"venue={md.get('venue')}")
        if md.get("source"):
            header_bits.append(f"source={md.get('source')}")
        header = " | ".join(header_bits)

        block = f"[{header}]\n{c['text'].strip()}\n"
        if total + len(block) > max_chars:
            break
        parts.append(block)
        total += len(block)

    return "\n\n".join(parts)
