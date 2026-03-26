from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

from langchain_classic.chains import RetrievalQA
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import HuggingFacePipeline
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers import pipeline


@dataclass
class RAGArtifacts:
    """Holds built RAG components so the app can reuse them."""

    vectorstore: FAISS
    qa_chain: RetrievalQA
    num_chunks: int
    num_pages: int
    sources: List[str]
    load_errors: List[str]


def _load_pdfs(pdf_paths: List[str]):
    # Loads PDFs into per-page LangChain Documents so we can preserve page metadata.
    """
    Load PDFs into LangChain Documents using PyPDFLoader.

    Raises:
      ValueError if no valid pages could be loaded.
    """
    all_docs = []
    sources = []
    errors: List[str] = []

    for path in pdf_paths:
        try:
            loader = PyPDFLoader(path)
            docs = loader.load()
            if not docs:
                errors.append(f"No pages extracted from: {path}")
                continue
            all_docs.extend(docs)
            sources.append(path)
        except Exception as e:
            errors.append(f"Failed to load {path}: {e}")

    if not all_docs:
        raise ValueError("No text could be extracted from the uploaded PDFs.")

    return all_docs, sources, errors


def _split_documents(docs):
    # Splits long pages into smaller overlapping chunks for better semantic retrieval.
    """
    Split documents into overlapping chunks for better retrieval.

    Requirements:
      chunk_size=500, chunk_overlap=100
    """
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    return splitter.split_documents(docs)


def _build_embeddings():
    # Embeddings convert text chunks into vectors FAISS can search.
    """Create HuggingFace embeddings model for FAISS indexing."""
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


def _build_llm():
    # The local generation model that turns retrieved context into a final answer.
    """
    Create a local HuggingFace text2text model for answering questions.

    Uses:
      google/flan-t5-base
    """
    # NOTE: Different `transformers` versions support different pipeline task names.
    # Your environment doesn't support `text2text-generation`, so we fall back to `text-generation`.
    model_name = "google/flan-t5-base"
    last_err = None
    gen = None

    for task in ("text2text-generation", "text-generation"):
        try:
            gen = pipeline(
                task=task,
                model=model_name,
                max_new_tokens=256,
                do_sample=False,
            )
            break
        except Exception as e:
            last_err = e

    if gen is None:
        raise RuntimeError(f"Failed to create HF pipeline for {model_name}: {last_err}")
    return HuggingFacePipeline(pipeline=gen)


def build_rag(pdf_paths: List[str]) -> RAGArtifacts:
    # Main entrypoint: creates the vector index + retrieval QA chain.
    """
    Build the full RAG stack:
      PDFs -> Documents -> Chunks -> Embeddings -> FAISS -> RetrievalQA
    """
    docs, sources, load_errors = _load_pdfs(pdf_paths)
    chunks = _split_documents(docs)

    if not chunks:
        raise ValueError("No chunks were created. Are the PDFs empty or scanned images?")

    embeddings = _build_embeddings()
    vectorstore = FAISS.from_documents(chunks, embeddings)

    llm = _build_llm()
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
    )

    # count pages by counting original docs (PyPDFLoader yields per-page docs)
    return RAGArtifacts(
        vectorstore=vectorstore,
        qa_chain=qa_chain,
        num_chunks=len(chunks),
        num_pages=len(docs),
        sources=sources,
        load_errors=load_errors,
    )


def answer_question(qa_chain: RetrievalQA, question: str) -> Tuple[str, List]:
    # Helper to call the QA chain and return (answer, sources).
    """
    Ask the RetrievalQA chain.

    Returns:
      (answer, source_documents)
    """
    result = qa_chain({"query": question})
    answer = result.get("result", "")
    source_docs = result.get("source_documents", []) or []
    return answer, source_docs

