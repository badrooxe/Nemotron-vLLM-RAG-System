"""
pdf_extractor.py — Download and extract text (and fallback images) from PDFs.

Per-page strategy:
  1. Try pdfplumber text extraction.
  2. If text is empty or < MIN_TEXT_CHARS characters, render the page as a
     PIL Image via pdf2image for later image-embedding.

Public API
----------
extract_pdf(url)
    → list[dict]  each dict: {page_num, text: str|None, image: PIL.Image|None}
"""

from __future__ import annotations

import io
import logging
import tempfile
from pathlib import Path
from typing import Any

import httpx
import pdfplumber
from PIL import Image

logger = logging.getLogger(__name__)

MIN_TEXT_CHARS = 50          # fewer chars than this → treat page as image-only
PDF_DPI = 150                # DPI for pdf2image rasterisation
REQUEST_TIMEOUT = 60.0       # seconds


def _download_pdf(url: str) -> bytes:
    """Download a PDF from *url* and return raw bytes."""
    with httpx.Client(timeout=REQUEST_TIMEOUT, follow_redirects=True) as client:
        resp = client.get(url, headers={"User-Agent": "NemotronRAG/1.0"})
        resp.raise_for_status()
        content_type = resp.headers.get("content-type", "")
        if "pdf" not in content_type.lower() and not url.lower().endswith(".pdf"):
            logger.warning(
                "URL '%s' returned content-type '%s' — attempting PDF parse anyway.",
                url, content_type,
            )
        return resp.content


def _rasterize_page(pdf_bytes: bytes, page_num: int) -> Image.Image | None:
    """
    Render a single PDF page to a PIL Image using pdf2image (poppler).
    Returns None if pdf2image is unavailable or rendering fails.
    """
    try:
        from pdf2image import convert_from_bytes  # type: ignore

        pages = convert_from_bytes(
            pdf_bytes,
            dpi=PDF_DPI,
            first_page=page_num,
            last_page=page_num,
        )
        return pages[0] if pages else None
    except ImportError:
        logger.warning(
            "pdf2image not installed — skipping image fallback for page %d.", page_num
        )
        return None
    except Exception as exc:
        logger.warning("pdf2image rasterization failed on page %d: %s", page_num, exc)
        return None


def extract_pdf(url: str) -> list[dict[str, Any]]:
    """
    Download and extract content from a PDF at *url*.

    Returns a list of per-page dicts:
        {
            'page_num': int,          # 1-indexed
            'text': str | None,       # extracted text, or None if image-only
            'image': PIL.Image | None # rasterised page, or None if text succeeded
        }

    If the download or parse fails entirely, returns an empty list.
    """
    logger.info("Downloading PDF: %s", url)
    try:
        pdf_bytes = _download_pdf(url)
    except httpx.HTTPError as exc:
        logger.error("Failed to download PDF '%s': %s", url, exc)
        return []

    pages: list[dict[str, Any]] = []

    try:
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            total = len(pdf.pages)
            logger.info("PDF '%s' has %d pages.", url, total)

            for page_num, page in enumerate(pdf.pages, start=1):
                text: str | None = None
                image: Image.Image | None = None

                try:
                    raw_text = page.extract_text() or ""
                    raw_text = raw_text.strip()
                except Exception as exc:
                    logger.warning(
                        "pdfplumber text extraction failed on page %d: %s",
                        page_num, exc,
                    )
                    raw_text = ""

                if len(raw_text) >= MIN_TEXT_CHARS:
                    text = raw_text
                else:
                    # Insufficient text — fall back to image rasterisation
                    logger.debug(
                        "Page %d of '%s' has < %d chars — using image fallback.",
                        page_num, url, MIN_TEXT_CHARS,
                    )
                    image = _rasterize_page(pdf_bytes, page_num)
                    if image is None:
                        # Last resort: use whatever little text we extracted
                        text = raw_text if raw_text else None

                pages.append(
                    {"page_num": page_num, "text": text, "image": image}
                )

    except Exception as exc:
        logger.error("pdfplumber failed to open '%s': %s", url, exc)

    return pages
