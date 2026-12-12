"""The page text a model reads, from a snapshot's raw HTML: one deterministic conversion for every registry, so page
format never tells a train registry from an eval one, and anyone can rebuild the text from the published HTML.

Markdown keeps the structure registries carry (headings, tables, definition lists); link targets, images, scripts,
navigation and footers are dropped. Pages a site renders client-side arrive here already rendered by the fetcher."""

import re

from bs4 import BeautifulSoup
from markdownify import MarkdownConverter

# Never part of a record: code, chrome around the content, and controls.
_DROPPED_TAGS = (
    "script",
    "style",
    "noscript",
    "template",
    "svg",
    "canvas",
    "iframe",
    "nav",
    "footer",
    "form",
    "button",
)
_BLANK_RUNS = re.compile(r"\n{3,}")
_TRAILING_SPACE = re.compile(r"[ \t]+\n")


class _RecordConverter(MarkdownConverter):
    """Definition lists become ``term: value`` lines, the shape registries most often use for a record's fields."""

    def convert_dt(self, el, text, parent_tags):
        return f"\n{text.strip().rstrip(':').strip()}: "

    def convert_dd(self, el, text, parent_tags):
        return f"{text.strip()}\n"


def render_page(html: str) -> str:
    """Markdown of ``html``'s ``<main>`` element, or of its ``<body>`` when it has none, with link text kept and link
    targets dropped."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(_DROPPED_TAGS):
        tag.decompose()
    root = soup.find("main") or soup.body or soup
    text = _RecordConverter(heading_style="ATX", strip=["a", "img"], bullets="-").convert_soup(root)
    text = _TRAILING_SPACE.sub("\n", text)
    return _BLANK_RUNS.sub("\n\n", text).strip()
