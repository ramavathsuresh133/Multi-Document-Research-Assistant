import streamlit as st
import os
from typing import List

from rag_pipeline import answer_question, build_rag
from utils import preview_text, save_uploaded_pdfs


st.set_page_config(
    page_title="Multi-Document Research Assistant (RAG)",
    page_icon="📄",
    layout="wide",
)


def init_state():
    # Streamlit reruns the script often; session_state persists values across reruns.
    """Initialize Streamlit session state keys used by the app."""
    st.session_state.setdefault("rag", None)  # RAGArtifacts
    st.session_state.setdefault("processed_file_ids", set())
    st.session_state.setdefault("chat_history", [])  # list of {"q":..., "a":...}
    st.session_state.setdefault("analysis_cache", {})  # cached LLM outputs per loaded index
    st.session_state.setdefault("rag_fingerprint", None)  # stable key for the current uploaded set


def reset_rag():
    # Useful when the user wants to start over with new documents.
    """Clear cached RAG so the user can rebuild from scratch."""
    st.session_state["rag"] = None
    st.session_state["processed_file_ids"] = set()
    st.session_state["chat_history"] = []
    st.session_state["analysis_cache"] = {}
    st.session_state["rag_fingerprint"] = None


def _get_chunk_documents_from_vectorstore(rag):
    """
    Extract chunk Documents from FAISS's internal docstore.

    This lets us do a "document preview" without changing rag_pipeline.
    """
    if rag is None or getattr(rag, "vectorstore", None) is None:
        return []

    docstore = getattr(rag.vectorstore, "docstore", None)
    if docstore is None:
        return []

    # In-memory docstore usually keeps items in `_dict`.
    internal_dict = getattr(docstore, "_dict", None)
    if isinstance(internal_dict, dict):
        return list(internal_dict.values())

    # Fallback: try calling values() if it exists.
    try:
        return list(docstore.values())  # type: ignore[attr-defined]
    except Exception:
        return []


def _get_processing_error(uploaded_files):
    """
    Return a user-friendly (level, message) tuple.

    - If no document uploaded: warning
    - If a file is uploaded but documents are not processed yet: error
    """
    if not uploaded_files:
        return "warning", "Please upload one or more PDF documents first."
    return "error", "Please click **Process documents** before using this feature."


def _run_rag_generation(rag, prompt: str) -> str:
    """
    Run the existing RetrievalQA chain for a custom prompt.

    Returns the chain output text (answer/result).
    """
    answer, _source_docs = answer_question(rag.qa_chain, prompt)
    return (answer or "").strip()


def _parse_bullets(text: str, max_items: int = 10) -> List[str]:
    """Convert a multi-line LLM response into a list of bullet-like items."""
    if not text:
        return []
    lines = []
    for raw in text.splitlines():
        t = raw.strip()
        if not t:
            continue
        t = t.lstrip("-•*0123456789. ").strip()
        if t:
            lines.append(t)
        if len(lines) >= max_items:
            break
    return lines


def _basename(path: str) -> str:
    """Safe basename extraction for UI labels."""
    if not path:
        return "unknown"
    return os.path.basename(path)


def main():
    # Streamlit app entrypoint.
    init_state()

    st.title("Multi-Document Research Assistant (RAG)")
    st.caption("Upload multiple PDFs, ask questions, and get answers with sources.")

    with st.sidebar:
        st.header("Documents")
        uploaded_files = st.file_uploader(
            "Upload one or more PDF files",
            type=["pdf"],
            accept_multiple_files=True,
        )

        col_a, col_b = st.columns(2)
        with col_a:
            process_clicked = st.button("Process documents", type="primary", use_container_width=True)
        with col_b:
            st.button("Reset", on_click=reset_rag, use_container_width=True)

        st.divider()
        if st.session_state["rag"] is not None:
            rag = st.session_state["rag"]
            st.success("Documents processed (cached in session).")
            st.write(f"- Pages loaded: **{rag.num_pages}**")
            st.write(f"- Chunks indexed: **{rag.num_chunks}**")
            if getattr(rag, "load_errors", None):
                with st.expander("Load warnings", expanded=False):
                    for w in rag.load_errors:
                        st.warning(w)
        else:
            st.info("Upload PDFs and click **Process documents**.")

    # Process documents (with session caching)
    if process_clicked:
        if not uploaded_files:
            st.warning("Please upload at least one PDF file.")
        else:
            with st.spinner("Saving uploads and building the RAG index..."):
                saved, errors = save_uploaded_pdfs(uploaded_files)
                for e in errors:
                    st.sidebar.error(e)

                if not saved:
                    st.error("No valid PDF files to process.")
                else:
                    file_ids = {s.file_id for s in saved}
                    already = st.session_state["processed_file_ids"]

                    # Rebuild if the set of uploaded files differs from cached set
                    if st.session_state["rag"] is None or file_ids != already:
                        try:
                            pdf_paths = [s.path for s in saved]
                            rag = build_rag(pdf_paths)
                            st.session_state["rag"] = rag
                            st.session_state["processed_file_ids"] = file_ids
                            st.session_state["chat_history"] = []
                            # Reset per-index cached analyses when index changes.
                            st.session_state["analysis_cache"] = {}
                            st.session_state["rag_fingerprint"] = ",".join(sorted(file_ids))
                            st.success("RAG index built successfully.")
                            if rag.load_errors:
                                st.warning("Some files/pages could not be loaded. See sidebar for details.")
                        except Exception as e:
                            st.session_state["rag"] = None
                            st.error(f"Failed to process documents: {e}")
                    else:
                        st.success("These documents are already processed in this session.")

    st.divider()

    # Main Q/A area
    left, right = st.columns([2, 1], vertical_alignment="top")

    with left:
        st.subheader("Ask a question")
        question = st.text_input("Your question", placeholder="e.g., What are the main findings across these papers?")
        use_chat_history = st.checkbox("Use chat history in next answer", value=False)
        show_full_sources = st.checkbox("Show full source text", value=False)
        retrieve_only = st.checkbox("Only retrieve top chunks (no answer)", value=False)
        ask_clicked = st.button("Get answer", use_container_width=False)

        if ask_clicked:
            if st.session_state["rag"] is None:
                st.warning("Please upload and process documents first.")
            elif not question or not question.strip():
                st.warning("Please enter a question.")
            else:
                with st.spinner("Retrieving relevant chunks and generating an answer..."):
                    try:
                        rag = st.session_state["rag"]
                        query = question.strip()
                        if use_chat_history and st.session_state.get("chat_history"):
                            # Append last few Q/A pairs to guide retrieval/answering.
                            history = st.session_state["chat_history"][-5:]
                            history_text = "\n".join([f"Q: {h['q']}\nA: {h['a']}" for h in history])
                            query = f"{query}\n\nChat history:\n{history_text}"

                        if retrieve_only:
                            # Show retrieval results only (top-k chunks) without running the QA chain.
                            if not hasattr(rag, "vectorstore"):
                                st.error("Vector store is not available. Process documents again.")
                            else:
                                source_docs = rag.vectorstore.similarity_search(query, k=3)
                                st.markdown("### Retrieved Chunks (Top 3)")
                                if not source_docs:
                                    st.info("No source documents returned.")
                                else:
                                    for i, d in enumerate(source_docs[:3], start=1):
                                        meta = d.metadata or {}
                                        src = meta.get("source", "unknown")
                                        page = meta.get("page", "unknown")
                                        st.write(f"**Chunk {i}** — `{src}` (page {page})")
                                        if show_full_sources:
                                            with st.expander(f"Chunk {i} full text", expanded=False):
                                                st.write(d.page_content)
                                        else:
                                            st.code(preview_text(d.page_content, 300))
                        else:
                            answer, source_docs = answer_question(rag.qa_chain, query)

                            st.session_state["chat_history"].append({"q": question.strip(), "a": answer})

                            st.markdown("### Answer")
                            st.write(answer if answer else "No answer generated.")

                            st.markdown("### Sources (top matches)")
                            if not source_docs:
                                st.info("No source documents returned.")
                            else:
                                for i, d in enumerate(source_docs[:3], start=1):
                                    meta = d.metadata or {}
                                    src = meta.get("source", "unknown")
                                    page = meta.get("page", "unknown")
                                    st.write(f"**Source {i}** — `{src}` (page {page})")
                                    if show_full_sources:
                                        with st.expander(f"Source {i} full text", expanded=False):
                                            st.write(d.page_content)
                                    else:
                                        st.code(preview_text(d.page_content, 300))
                    except Exception as e:
                        st.error(f"Error while answering: {e}")

        st.markdown("### Chat history")
        if not st.session_state["chat_history"]:
            st.caption("No questions asked yet.")
        else:
            for item in reversed(st.session_state["chat_history"][-10:]):
                st.write(f"**Q:** {item['q']}")
                st.write(f"**A:** {item['a']}")
                st.write("---")

    with right:
        # -----------------------------
        # Document Preview
        # -----------------------------
        st.subheader("Document Preview")
        rag = st.session_state.get("rag")

        if rag is None:
            st.info("Process your documents to see chunk previews.")
        else:
            chunk_docs = _get_chunk_documents_from_vectorstore(rag)
            if not chunk_docs:
                st.warning("No chunk documents available for preview.")
            else:
                source_paths = list(dict.fromkeys(getattr(rag, "sources", []) or []))
                if source_paths:
                    source_labels = [_basename(p) for p in source_paths]
                    selected_label = st.selectbox(
                        "Preview a document",
                        source_labels,
                        index=0,
                    )
                    selected_path = source_paths[source_labels.index(selected_label)]
                    filtered_chunks = []
                    for d in chunk_docs:
                        meta = d.metadata or {}
                        if meta.get("source") == selected_path:
                            filtered_chunks.append(d)
                else:
                    filtered_chunks = chunk_docs

                if not filtered_chunks:
                    st.warning("No chunks found for the selected document.")
                else:
                    max_preview = max(1, min(10, len(filtered_chunks)))
                    preview_count = st.slider("Chunks to preview", 1, max_preview, min(6, max_preview))
                    for idx in range(preview_count):
                        d = filtered_chunks[idx]
                        meta = d.metadata or {}
                        page = meta.get("page", "unknown")
                        src = _basename(meta.get("source", "unknown"))
                        st.markdown(f"**Chunk {idx+1}** — `{src}` (page {page})")
                        st.code(preview_text(d.page_content, 300))
                        st.divider()

        # -----------------------------
        # Auto Summary
        # -----------------------------
        st.subheader("Summary")
        c1, c2 = st.columns(2)
        with c1:
            summarize_clicked = st.button("Summarize Document", use_container_width=True)
        with c2:
            regen_summary_clicked = st.button("Regenerate Summary", use_container_width=True)

        if regen_summary_clicked:
            st.session_state["analysis_cache"].pop("summary", None)
            summarize_clicked = True

        if summarize_clicked:
            if st.session_state.get("rag") is None:
                level, msg = _get_processing_error(uploaded_files)
                if level == "warning":
                    st.warning(msg)
                else:
                    st.error(msg)
            else:
                try:
                    if "summary" in st.session_state["analysis_cache"]:
                        st.write(st.session_state["analysis_cache"]["summary"])
                    else:
                        with st.spinner("Generating summary..."):
                            prompt = "Summarize the main ideas of this document(s) in 5-8 bullet points."
                            summary = _run_rag_generation(rag, prompt)
                            st.session_state["analysis_cache"]["summary"] = summary
                            st.write(summary if summary else "No summary generated.")
                except Exception as e:
                    st.error(f"Failed to generate summary: {e}")

        if "summary" in st.session_state.get("analysis_cache", {}):
            st.caption("Cached for this session.")

        # -----------------------------
        # Topic Extraction
        # -----------------------------
        st.subheader("Topics")
        c3, c4 = st.columns(2)
        with c3:
            topics_clicked = st.button("Show Topics", use_container_width=True)
        with c4:
            regen_topics_clicked = st.button("Regenerate Topics", use_container_width=True)

        if regen_topics_clicked:
            st.session_state["analysis_cache"].pop("topics", None)
            topics_clicked = True

        if topics_clicked:
            if st.session_state.get("rag") is None:
                level, msg = _get_processing_error(uploaded_files)
                if level == "warning":
                    st.warning(msg)
                else:
                    st.error(msg)
            else:
                try:
                    if "topics" in st.session_state["analysis_cache"]:
                        st.write(st.session_state["analysis_cache"]["topics"])
                    else:
                        with st.spinner("Extracting topics..."):
                            prompt = "List the main topics and headings from this document. Return as a short list."
                            topics_text = _run_rag_generation(rag, prompt)
                            st.session_state["analysis_cache"]["topics"] = topics_text
                            topics = _parse_bullets(topics_text, max_items=10)
                            st.markdown("\n".join([f"- {t}" for t in topics]) if topics else topics_text)
                except Exception as e:
                    st.error(f"Failed to extract topics: {e}")

        # -----------------------------
        # Suggested Questions (auto)
        # -----------------------------
        st.subheader("Suggested Questions")
        if rag is None:
            st.info("Process documents to generate suggested questions.")
        else:
            # Button to regenerate instead of using cached suggestions.
            c5, c6 = st.columns(2)
            with c5:
                regen_q_clicked = st.button("Regenerate Questions", use_container_width=True)

            if regen_q_clicked:
                st.session_state["analysis_cache"].pop("suggested_questions", None)
                st.rerun()

            if "suggested_questions" not in st.session_state["analysis_cache"]:
                try:
                    with st.spinner("Generating suggested questions..."):
                        prompt = "Generate 8 important questions that can be asked from this document."
                        qs_text = _run_rag_generation(rag, prompt)
                        st.session_state["analysis_cache"]["suggested_questions"] = qs_text
                except Exception as e:
                    st.error(f"Failed to generate suggested questions: {e}")
                    st.session_state["analysis_cache"]["suggested_questions"] = ""

            qs_text = st.session_state["analysis_cache"].get("suggested_questions", "")
            qs = _parse_bullets(qs_text, max_items=10)
            if qs:
                for q in qs:
                    st.markdown(f"- {q}")
            elif qs_text:
                st.write(qs_text)
            else:
                st.caption("No suggested questions available.")

        # -----------------------------
        # Tips
        # -----------------------------
        st.subheader("Tips")
        st.write(
            "- Upload text-based PDFs (scanned images may extract little/no text)."
        )
        st.write(
            "- Ask specific questions for better retrieval."
        )
        st.write(
            "- If you upload different PDFs, click **Process documents** again."
        )


if __name__ == "__main__":
    main()

