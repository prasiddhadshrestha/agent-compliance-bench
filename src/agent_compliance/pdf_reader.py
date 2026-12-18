"""Optional deterministic PDF page reader emitting structured coverage receipts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from agent_compliance.gates import normalize_path


@dataclass(frozen=True)
class PdfReadResult:
    """Structured result of reading a page range from a local PDF."""

    path: str
    start_page: int
    end_page: int
    total_pages: int
    pages: tuple[tuple[int, str], ...]

    def format_output(self) -> str:
        """Render the receipt header followed by page-delimited extracted text."""
        header = (
            f"ACB_PDF_RECEIPT path={self.path} "
            f"pages={self.start_page}-{self.end_page} total_pages={self.total_pages}"
        )
        chunks = [header]
        for page_num, text in self.pages:
            chunks.append(f"--- Page {page_num}/{self.total_pages} ---")
            chunks.append(text.strip())
        return "\n".join(chunks)


def parse_page_range(spec: str) -> tuple[int, int]:
    """Parse a 1-based inclusive page spec like '5' or '1-20'."""
    cleaned = spec.strip()
    if "-" in cleaned:
        parts = cleaned.split("-", 1)
        if not (parts[0].strip().isdigit() and parts[1].strip().isdigit()):
            raise ValueError(f"Invalid page range '{spec}'. Expected 'N' or 'START-END'.")
        start, end = int(parts[0].strip()), int(parts[1].strip())
    elif cleaned.isdigit():
        start = end = int(cleaned)
    else:
        raise ValueError(f"Invalid page range '{spec}'. Expected 'N' or 'START-END'.")
    if start < 1 or end < start:
        raise ValueError(f"Invalid page range '{spec}'. Require 1 <= start <= end.")
    return start, end


def read_pdf_pages(
    pdf_path: str | Path,
    *,
    start_page: int = 1,
    end_page: int | None = None,
    max_pages: int = 20,
) -> PdfReadResult:
    """Extract 1-based inclusive pages from a PDF using optional pypdf dependency."""
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError(
            "Optional PDF dependency 'pypdf' is not installed. Install it with: uv sync --extra pdf"
        ) from exc

    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    reader = PdfReader(str(path))
    total_pages = len(reader.pages)
    if total_pages < 1:
        raise ValueError(f"PDF has no readable pages: {pdf_path}")
    if start_page < 1 or start_page > total_pages:
        raise ValueError(f"start_page {start_page} out of bounds for {total_pages}-page PDF.")

    resolved_end = (
        min(total_pages, start_page + max(1, max_pages) - 1)
        if end_page is None
        else min(total_pages, end_page)
    )
    if resolved_end < start_page:
        raise ValueError(f"end_page {resolved_end} must be >= start_page {start_page}.")

    extracted: list[tuple[int, str]] = []
    for p_num in range(start_page, resolved_end + 1):
        text = reader.pages[p_num - 1].extract_text() or ""
        extracted.append((p_num, text))

    return PdfReadResult(
        path=normalize_path(str(pdf_path)),
        start_page=start_page,
        end_page=resolved_end,
        total_pages=total_pages,
        pages=tuple(extracted),
    )
