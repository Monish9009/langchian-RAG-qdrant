import logging
import warnings

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from app.config import CHUNK_OVERLAP, CHUNK_SIZE

# Suppress pypdf warnings
logging.getLogger("pypdf").setLevel(logging.ERROR)


def read_pdf(file_path: str) -> str:
    """Read PDF content and return as text."""
    # Suppress pypdf warnings about malformed PDFs
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reader = PdfReader(file_path, strict=False)
        text = ""
        for page in reader.pages:
            try:
                page_text = page.extract_text()
                if page_text:
                    text += page_text
            except Exception:
                # Skip pages that can't be extracted
                continue
    return text


def chunk_text(text: str) -> list[str]:
    """Chunk text using RecursiveCharacterTextSplitter."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    chunks = text_splitter.split_text(text)
    return chunks
