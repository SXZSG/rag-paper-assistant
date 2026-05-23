"""Simple page-aware text chunking."""

from dataclasses import dataclass
import re

from src.pdf_loader import PageText


@dataclass(frozen=True)
class TextChunk:
    """A searchable chunk with page metadata."""

    chunk_id: str
    text: str
    page_number: int
    chunk_index: int


def clean_text(text: str) -> str:
    """Normalize common PDF extraction artifacts without heavy preprocessing."""
    text = text.replace("\x00", " ")
    text = re.sub(r"-\s*\n\s*", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_pages(
    pages: list[PageText],
    chunk_size: int = 900,
    overlap: int = 150,
) -> list[TextChunk]:
    """Split page texts into overlapping character chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if overlap < 0:
        raise ValueError("overlap must be greater than or equal to 0")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks: list[TextChunk] = []
    global_chunk_index = 0

    for page in pages:
        text = clean_text(page.text)
        if not text:
            continue

        start = 0
        local_chunk_index = 0
        text_length = len(text)

        while start < text_length:
            end = min(start + chunk_size, text_length)

            # Prefer ending near a whitespace boundary when possible.
            if end < text_length:
                candidate = text[start:end]
                boundary = candidate.rfind(" ")
                if boundary > int(chunk_size * 0.6):
                    end = start + boundary

            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append(
                    TextChunk(
                        chunk_id=f"page-{page.page_number}-chunk-{local_chunk_index}",
                        text=chunk_text,
                        page_number=page.page_number,
                        chunk_index=global_chunk_index,
                    )
                )
                global_chunk_index += 1
                local_chunk_index += 1

            if end >= text_length:
                break

            start = max(end - overlap, start + 1)

    return chunks

