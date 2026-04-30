"""
crawler.py — Async web crawler using Crawl4AI.

Crawls a URL and returns:
  - markdown text of the main content
  - list of PDF URLs found on the page

Public API
----------
crawl(url, label)
    → {"text": str, "pdf_urls": list[str], "source_url": str, "source_title": str}
"""

from __future__ import annotations

import logging
import re
from urllib.parse import urljoin, urlparse

logger = logging.getLogger(__name__)

_PDF_PATTERN = re.compile(r"\.pdf(\?[^\"' ]*)?$", re.IGNORECASE)


def _extract_pdf_urls(base_url: str, links: list[str]) -> list[str]:
    """Filter *links* to PDF URLs, absolutising relative ones."""
    pdf_urls = []
    for link in links:
        if not link:
            continue
        if not link.startswith(("http://", "https://")):
            link = urljoin(base_url, link)
        if _PDF_PATTERN.search(urlparse(link).path):
            pdf_urls.append(link)
    return list(dict.fromkeys(pdf_urls))  # deduplicate, preserve order


async def crawl(
    url: str,
    label: str = "",
    timeout: int = 30,
) -> dict:
    """
    Async-crawl *url* with Crawl4AI and return structured content.

    Returns dict:
        {
            "source_url":   str,
            "source_title": str,
            "text":         str,   # markdown text of main content
            "pdf_urls":     list[str],
        }

    Falls back to an empty text result on error (logged at WARNING).
    """
    from crawl4ai import AsyncWebCrawler, BrowserConfig, CrawlerRunConfig  # type: ignore

    source_title = label or url
    result_text = ""
    pdf_urls: list[str] = []

    browser_cfg = BrowserConfig(headless=True, verbose=False)
    run_cfg = CrawlerRunConfig(
        page_timeout=timeout * 1000,   # milliseconds
        wait_for_images=False,
        remove_overlay_elements=True,
        excluded_tags=["nav", "footer", "header", "aside", "script", "style"],
        word_count_threshold=10,       # skip very short content blocks
    )

    try:
        async with AsyncWebCrawler(config=browser_cfg) as crawler:
            result = await crawler.arun(url=url, config=run_cfg)

            if result.success:
                result_text = result.markdown or ""
                source_title = result.metadata.get("title", "") or label or url

                # Collect PDF links from the crawled page
                all_links: list[str] = []
                if result.links:
                    if isinstance(result.links, dict):
                        # Crawl4AI returns {"internal": [...], "external": [...]}
                        for link_group in result.links.values():
                            if isinstance(link_group, list):
                                for item in link_group:
                                    href = (
                                        item.get("href", "")
                                        if isinstance(item, dict)
                                        else str(item)
                                    )
                                    all_links.append(href)
                    elif isinstance(result.links, list):
                        all_links = [
                            (i.get("href", "") if isinstance(i, dict) else str(i))
                            for i in result.links
                        ]

                pdf_urls = _extract_pdf_urls(url, all_links)
                logger.info(
                    "Crawled '%s': %d chars, %d PDF links found.",
                    url, len(result_text), len(pdf_urls),
                )
            else:
                logger.warning(
                    "Crawl4AI reported failure for '%s': %s",
                    url, result.error_message,
                )

    except Exception as exc:
        logger.error("Crawler exception for '%s': %s", url, exc)

    return {
        "source_url": url,
        "source_title": source_title,
        "text": result_text,
        "pdf_urls": pdf_urls,
    }
