import hashlib
import os
from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple


@dataclass(frozen=True)
class SavedPDF:
    """Represents an uploaded PDF saved to disk."""

    file_id: str  # stable hash of file bytes
    original_name: str
    path: str
    size_bytes: int


def bytes_sha256(data: bytes) -> str:
    # Used to cache/reuse the same uploaded document within a session.
    """Return a hex sha256 hash for stable caching."""
    return hashlib.sha256(data).hexdigest()


def ensure_dir(path: str) -> None:
    # Keeps file saving simple and safe.
    """Create a directory if it does not exist."""
    os.makedirs(path, exist_ok=True)


def is_probably_pdf(filename: str) -> bool:
    # Quick guardrail (real validation happens when loading the PDF).
    """Basic filename-based PDF check (does not guarantee validity)."""
    return filename.lower().endswith(".pdf")


def save_uploaded_pdfs(
    uploaded_files: Iterable,  # Streamlit UploadedFile objects
    output_dir: str = "uploaded_pdfs",
) -> Tuple[List[SavedPDF], List[str]]:
    # Turns in-memory uploads into stable on-disk PDFs we can load with PyPDFLoader.
    """
    Save Streamlit uploaded PDF files to disk.

    Returns:
      (saved_pdfs, errors)
    """
    ensure_dir(output_dir)

    saved: List[SavedPDF] = []
    errors: List[str] = []

    for uf in uploaded_files or []:
        try:
            original_name = getattr(uf, "name", "uploaded.pdf")

            if not is_probably_pdf(original_name):
                errors.append(f"Skipped non-PDF file: {original_name}")
                continue

            data = uf.getvalue()
            if not data or len(data) == 0:
                errors.append(f"Empty file: {original_name}")
                continue

            file_id = bytes_sha256(data)
            out_path = os.path.join(output_dir, f"{file_id}.pdf")

            # Avoid rewriting if the same file was already saved.
            if not os.path.exists(out_path):
                with open(out_path, "wb") as f:
                    f.write(data)

            saved.append(
                SavedPDF(
                    file_id=file_id,
                    original_name=original_name,
                    path=out_path,
                    size_bytes=len(data),
                )
            )
        except Exception as e:
            errors.append(f"Failed to read/save {getattr(uf, 'name', 'file')}: {e}")

    return saved, errors


def preview_text(text: str, max_chars: int = 300) -> str:
    # Helps display source chunks in the UI without overwhelming the page.
    """Return a safe preview string for UI display."""
    if not text:
        return ""
    t = " ".join(text.split())
    return t[:max_chars] + ("..." if len(t) > max_chars else "")

