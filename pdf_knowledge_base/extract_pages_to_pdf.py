"""
Extract text content from sapphire.co pages and save each as a separate PDF.
No HTML is included in the output.
"""

import os
import re
import time
from collections import deque
from urllib.parse import urljoin, urlparse, unquote

import requests
from bs4 import BeautifulSoup, NavigableString
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

BASE_URL = "https://sapphire.co"
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
SESSION = requests.Session()
SESSION.headers.update(
    {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        )
    }
)

SKIP_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp", ".ico",
    ".pdf", ".css", ".js", ".woff", ".woff2", ".ttf", ".eot",
    ".mp4", ".webm", ".zip",
}

SKIP_PATH_PATTERNS = [
    re.compile(r"/blog_filter_wise/"),
    re.compile(r"/home/apply_job"),
    re.compile(r"\?"),
]


def normalize_url(url: str) -> str | None:
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https"):
        return None
    if parsed.netloc not in ("sapphire.co", "www.sapphire.co"):
        return None

    path = unquote(parsed.path or "/")
    path = re.sub(r"/+", "/", path)
    if path != "/" and path.endswith("/"):
        path = path.rstrip("/")

    ext = os.path.splitext(path)[1].lower()
    if ext in SKIP_EXTENSIONS:
        return None

    normalized = f"https://sapphire.co{path}"
    for pattern in SKIP_PATH_PATTERNS:
        if pattern.search(normalized):
            return None
    return normalized


def url_to_filename(url: str) -> str:
    parsed = urlparse(url)
    path = parsed.path.strip("/")
    if not path:
        return "Home"
    name = path.replace("/", " - ")
    name = re.sub(r'[<>:"/\\|?*]', "-", name)
    name = re.sub(r"\s+", " ", name).strip()
    if len(name) > 120:
        name = name[:120]
    return name or "page"


def remove_noise(soup: BeautifulSoup) -> None:
    for tag in soup.find_all(
        ["script", "style", "noscript", "iframe", "svg", "form", "input", "button", "select", "textarea"]
    ):
        tag.decompose()

    for tag in soup.find_all(["nav", "header", "footer"]):
        tag.decompose()

    for tag in soup.find_all(class_=re.compile(r"(nav|menu|footer|header|breadcrumb|sidebar|widget)", re.I)):
        tag.decompose()


def extract_text_blocks(soup: BeautifulSoup) -> list[str]:
    remove_noise(soup)

    main = (
        soup.find("main")
        or soup.find("article")
        or soup.find(id=re.compile(r"content|main", re.I))
        or soup.find(class_=re.compile(r"page-content|main-content|content-area", re.I))
        or soup.body
    )
    if not main:
        return []

    blocks: list[str] = []
    seen: set[str] = set()

    def add_block(text: str) -> None:
        text = re.sub(r"\s+", " ", text).strip()
        if len(text) < 2:
            return
        key = text.lower()
        if key in seen:
            return
        seen.add(key)
        blocks.append(text)

    for el in main.find_all(["h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "td", "th", "blockquote"]):
        text = el.get_text(" ", strip=True)
        add_block(text)

    if not blocks:
        add_block(main.get_text("\n", strip=True))

    return blocks


def fetch_page(url: str) -> tuple[str, list[str]] | None:
    try:
        resp = SESSION.get(url, timeout=45)
        resp.raise_for_status()
    except requests.RequestException as exc:
        print(f"  SKIP (fetch error): {url} -> {exc}")
        return None

    soup = BeautifulSoup(resp.text, "lxml")
    title_tag = soup.find("title")
    title = title_tag.get_text(strip=True) if title_tag else url
    title = re.sub(r"\s+", " ", title)

    blocks = extract_text_blocks(soup)
    if not blocks:
        print(f"  SKIP (no content): {url}")
        return None

    return title, blocks


def discover_urls() -> list[str]:
    start = normalize_url(BASE_URL)
    queue: deque[str] = deque([start])
    visited: set[str] = set()
    discovered: set[str] = set()

    while queue:
        url = queue.popleft()
        if url in visited:
            continue
        visited.add(url)

        try:
            resp = SESSION.get(url, timeout=45)
            resp.raise_for_status()
        except requests.RequestException as exc:
            print(f"Crawl error: {url} -> {exc}")
            continue

        discovered.add(url)
        soup = BeautifulSoup(resp.text, "lxml")

        for anchor in soup.find_all("a", href=True):
            child = normalize_url(urljoin(url, anchor["href"]))
            if child and child not in visited:
                queue.append(child)

        print(f"Discovered ({len(discovered)}): {url}")
        time.sleep(0.3)

    return sorted(discovered)


def escape_xml(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def create_pdf(filepath: str, title: str, url: str, blocks: list[str]) -> None:
    doc = SimpleDocTemplate(
        filepath,
        pagesize=letter,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "PageTitle",
        parent=styles["Heading1"],
        fontSize=18,
        spaceAfter=12,
    )
    heading_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontSize=13,
        spaceBefore=10,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontSize=10,
        leading=14,
        spaceAfter=6,
    )
    meta_style = ParagraphStyle(
        "Meta",
        parent=styles["Normal"],
        fontSize=9,
        textColor="#555555",
        spaceAfter=12,
    )

    story = []
    story.append(Paragraph(escape_xml(title), title_style))
    story.append(Paragraph(escape_xml(f"Source: {url}"), meta_style))
    story.append(Spacer(1, 0.1 * inch))

    for block in blocks:
        if len(block) < 80 and block.isupper():
            story.append(Paragraph(escape_xml(block), heading_style))
        elif re.match(r"^[A-Z][^.!?]{0,80}$", block) and len(block.split()) <= 10:
            story.append(Paragraph(escape_xml(block), heading_style))
        else:
            story.append(Paragraph(escape_xml(block), body_style))

    doc.build(story)


def main() -> None:
    print("Discovering pages on sapphire.co ...")
    urls = discover_urls()
    print(f"\nFound {len(urls)} unique pages.\n")

    created = 0
    skipped = 0
    used_names: dict[str, int] = {}

    for url in urls:
        print(f"Processing: {url}")
        result = fetch_page(url)
        if not result:
            skipped += 1
            continue

        title, blocks = result
        base_name = url_to_filename(url)
        if base_name in used_names:
            used_names[base_name] += 1
            filename = f"{base_name} ({used_names[base_name]}).pdf"
        else:
            used_names[base_name] = 0
            filename = f"{base_name}.pdf"

        filepath = os.path.join(OUTPUT_DIR, filename)
        create_pdf(filepath, title, url, blocks)
        print(f"  -> {filename}")
        created += 1
        time.sleep(0.2)

    print(f"\nDone. Created {created} PDFs, skipped {skipped} pages.")
    print(f"Output folder: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
