import os
import glob
import hashlib
import time

import streamlit as st

from config import (
    EMBED_MODEL_NAME,
    RERANK_MODEL_NAME,
    ENABLE_RERANKER_BY_DEFAULT,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    INDEX_PATH,
    DOC_STORE_PATH,
    DATA_DIR,
    PDF_DIR,
    CSV_DIR,
    INDEX_DIR,
    DEFAULT_EVENT_WINDOW,
    DEFAULT_TIME_COL,
    DEFAULT_SYMBOL_COL,
    DEFAULT_SPREAD_COL,
    DEFAULT_SLIPPAGE_COL,
    DEFAULT_LATENCY_COL,
    DEFAULT_REJECT_COL,
    DEFAULT_LP_COL,
    DEFAULT_VENUE_COL,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    OLLAMA_TEMPERATURE,
    OLLAMA_MAX_TOKENS,
)

from indexing.embedder import get_embedder
from indexing.indexer import index_pdf_files, index_text_documents, load_doc_store
from indexing.event_generator import generate_event_documents_from_csv
from retrieval.retriever import retrieve_chunks, build_context
from model.local_api import generate_ollama

st.set_page_config(page_title="FX Execution Intelligence Copilot", layout="wide")

st.title("FX Execution Intelligence Copilot")
st.caption("Auto-indexes PDFs + CSV execution logs on startup. Ask questions and get evidence-cited answers.")


def _corpus_signature(pdf_paths, csv_paths) -> str:
    """
    Hashes filenames + size + mtime so we only re-index when files change.
    """
    h = hashlib.sha1()
    for p in sorted(pdf_paths + csv_paths):
        try:
            stat = os.stat(p)
            h.update(p.encode("utf-8", errors="ignore"))
            h.update(str(stat.st_size).encode("utf-8"))
            h.update(str(int(stat.st_mtime)).encode("utf-8"))
        except Exception:
            continue
    return h.hexdigest()


def _infer_pdf_doc_type(path: str) -> str:
    """
    Best-effort classification from filename (no UI needed).
    """
    name = os.path.basename(path).lower()
    if name.startswith("incident_") or "incident" in name:
        return "incident_report"
    if name.startswith("sop_") or "runbook" in name:
        return "runbook"
    if name.startswith("release_") or "release" in name:
        return "release_note"
    if name.startswith("weekly_") or name.startswith("monthly_") or name.startswith("quarterly_") or "execution_report" in name:
        return "execution_report"
    if name.startswith("policy_") or "policy" in name:
        return "policy"
    return "other"


def ensure_index(embedder):
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(PDF_DIR, exist_ok=True)
    os.makedirs(CSV_DIR, exist_ok=True)
    os.makedirs(INDEX_DIR, exist_ok=True)

    pdf_paths = glob.glob(os.path.join(PDF_DIR, "*.pdf"))
    csv_paths = glob.glob(os.path.join(CSV_DIR, "*.csv"))

    sig = _corpus_signature(pdf_paths, csv_paths)
    last_sig = st.session_state.get("corpus_sig")

    # If nothing changed and index exists, skip.
    if last_sig == sig and os.path.exists(INDEX_PATH) and os.path.exists(DOC_STORE_PATH):
        return

    with st.status("Building / updating knowledge base...", expanded=False) as status:
        status.write(f"Found {len(pdf_paths)} PDFs and {len(csv_paths)} CSVs.")
        total_added = 0
        total_skipped = 0

        # 1) PDFs → chunks
        if pdf_paths:
            status.write("Indexing PDFs...")
            added, skipped = index_pdf_files(
                pdf_paths,
                embedder=embedder,
                index_path=INDEX_PATH,
                doc_store_path=DOC_STORE_PATH,
                chunk_size=CHUNK_SIZE,
                chunk_overlap=CHUNK_OVERLAP,
                doc_type_resolver=_infer_pdf_doc_type,
            )
            total_added += added
            total_skipped += skipped
            status.write(f"PDF indexing done. Added: {added}, skipped (dupes): {skipped}.")
        else:
            status.write("No PDFs found in data/pdfs/ (skipping PDF indexing).")

        # 2) CSVs → event-window docs
        if csv_paths:
            status.write("Indexing CSV event windows...")
            docs_all = []
            for csv_path in sorted(csv_paths):
                try:
                    docs = generate_event_documents_from_csv(
                        csv_path,
                        window=DEFAULT_EVENT_WINDOW,
                        time_col=DEFAULT_TIME_COL,
                        symbol_col=DEFAULT_SYMBOL_COL,
                        spread_col=DEFAULT_SPREAD_COL,
                        slippage_col=DEFAULT_SLIPPAGE_COL,
                        latency_col=DEFAULT_LATENCY_COL,
                        reject_col=DEFAULT_REJECT_COL,
                        lp_col=DEFAULT_LP_COL,
                        venue_col=DEFAULT_VENUE_COL,
                        source_name=os.path.basename(csv_path),
                    )
                    docs_all.extend(docs)
                except Exception as e:
                    status.write(f"Skipped CSV {os.path.basename(csv_path)} (error: {e})")

            if docs_all:
                added, skipped = index_text_documents(
                    docs_all,
                    embedder=embedder,
                    index_path=INDEX_PATH,
                    doc_store_path=DOC_STORE_PATH,
                )
                total_added += added
                total_skipped += skipped
                status.write(f"CSV event indexing done. Added: {added}, skipped (dupes): {skipped}.")
            else:
                status.write("No event documents generated from CSVs (skipping CSV indexing).")
        else:
            status.write("No CSVs found in data/csvs/ (skipping CSV indexing).")

        st.session_state["corpus_sig"] = sig
        status.update(label=f"Knowledge base ready (added {total_added}, skipped {total_skipped}).", state="complete")


# ---- Initialize embedder + index automatically ----
embedder = get_embedder(EMBED_MODEL_NAME)
ensure_index(embedder)

# Small health line
try:
    store = load_doc_store(DOC_STORE_PATH) if os.path.exists(DOC_STORE_PATH) else []
    st.caption(f"Indexed chunks: {len(store)} | PDFs: {len(glob.glob(os.path.join(PDF_DIR,'*.pdf')))} | CSVs: {len(glob.glob(os.path.join(CSV_DIR,'*.csv')))}")
except Exception:
    pass

st.markdown("---")

# ---- Minimal UI ----
query = st.text_area(
    "Ask a question",
    placeholder="e.g., Why did execution degrade for XAUUSD around rollover? Find similar events and recommend checks (must be supported by sources).",
    height=120,
)

c1, c2, c3 = st.columns([1, 1, 1])
with c1:
    rerank = st.checkbox("Use reranker", value=ENABLE_RERANKER_BY_DEFAULT)
with c2:
    top_k = st.slider("Top K sources", min_value=3, max_value=15, value=8)
with c3:
    candidate_k = st.slider("Candidate pool", min_value=20, max_value=200, value=60, step=10)

ask = st.button("Ask", type="primary")

if ask:
    if not query.strip():
        st.warning("Type a question first.")
    elif not (os.path.exists(INDEX_PATH) and os.path.exists(DOC_STORE_PATH)):
        st.error("Index not found. Ensure data/pdfs and/or data/csvs contain files, then refresh.")
    else:
        chunks = retrieve_chunks(
            query.strip(),
            embedder=embedder,
            index_path=INDEX_PATH,
            doc_store_path=DOC_STORE_PATH,
            top_k=top_k,
            candidate_k=candidate_k,
            filters=None,  # no filters in simplified UI
            rerank=rerank,
            rerank_model_name=RERANK_MODEL_NAME,
        )

        if not chunks:
            st.error("No sources found. (Is your data folder empty?)")
        else:
            context = build_context(chunks)

            prompt = f"""You are an FX execution-quality assistant for a brokerage.
Your job: answer the user's question using ONLY the provided sources.

Rules:
- Use ONLY the evidence in the Sources section.
- If the sources do not contain enough evidence, reply exactly with: INSUFFICIENT EVIDENCE
- Do NOT guess, do NOT use external knowledge.
- When you make a claim, cite the relevant sources using their IDs like [S1], [S2].
- Prefer concise, operational explanations: what happened, likely causes supported by evidence, and what to check next (only if supported).

User question:
{query.strip()}

Sources:
{context}

Now write:
1) A short diagnosis (with citations)
2) Similar historical events found in sources (with citations)
3) Checks / next steps (only if supported by sources; otherwise omit)
"""

            answer = generate_ollama(
                prompt=prompt,
                model=OLLAMA_MODEL,
                base_url=OLLAMA_BASE_URL,
                temperature=OLLAMA_TEMPERATURE,
                max_tokens=OLLAMA_MAX_TOKENS,
            )

            st.subheader("Answer")
            st.write(answer)

            # Optional, collapsed: still useful for debugging/citations
            with st.expander("Sources (debug)", expanded=False):
                for c in chunks:
                    md = c["metadata"]
                    header = f"{c['source_id']} | {md.get('doc_type')} | {md.get('source')}"
                    st.markdown(f"**{header}**")
                    st.caption(f"Score: {c['score']:.4f}")
                    st.code(c["text"])
