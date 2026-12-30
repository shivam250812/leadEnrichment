"""Turn raw HTML into compact markdown, and harvest facts that cleaning would lose."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from bs4 import BeautifulSoup, Tag
from markdownify import markdownify

from .links import canonical

_NOISE = ["script", "style", "svg", "noscript", "nav", "footer", "iframe", "form", "template",
          "img", "picture", "video", "canvas", "button", "link", "meta"]
_EMAIL = re.compile(r"\b[a-z0-9][a-z0-9._%+-]*@(?:[a-z0-9-]+\.)+[a-z]{2,}\b", re.I)
_EMAIL_JUNK = re.compile(
    r"\.(png|jpe?g|svg|gif|webp|js|css)$|@(example|acme|domain|yourdomain|yourcompany|email|test)\.(com|org|net)$", re.I
)
LINKEDIN = re.compile(r"https?://(?:[a-z]{2,3}\.)?linkedin\.com/(?:in|company)/[^\s\"'<>)\]?#]+", re.I)


@dataclass
class CleanPage:
    url: str
    title: str
    markdown: str
    links: list[str] = field(default_factory=list)
    emails: list[str] = field(default_factory=list)
    raw_chars: int = 0


def decode_cfemail(encoded: str) -> str:
    """Decode the obfuscation Cloudflare applies to emails in served HTML."""
    data = bytes.fromhex(encoded)
    return bytes(b ^ data[0] for b in data[1:]).decode("utf-8", "ignore")


def find_emails(text: str) -> list[str]:
    found = (match.lower() for match in _EMAIL.findall(text))
    return list(dict.fromkeys(e for e in found if not _EMAIL_JUNK.search(e)))


def _reveal_emails(soup: BeautifulSoup) -> None:
    for tag in soup.select("[data-cfemail]"):
        try:
            tag.replace_with(decode_cfemail(str(tag["data-cfemail"])))
        except ValueError:
            continue


def _simplify_anchor(anchor: Tag) -> None:
    """Keep the URL only for LinkedIn links; elsewhere the text is all the LLM needs."""
    match = LINKEDIN.match(str(anchor.get("href", "")))
    text = anchor.get_text(" ", strip=True) or str(anchor.get("aria-label", ""))
    anchor.replace_with(f" {text} ({match.group(0)}) " if match else f" {text} ")


def clean_html(html: str, url: str, max_chars: int = 12_000) -> CleanPage:
    soup = BeautifulSoup(html, "html.parser")
    title = soup.title.get_text(strip=True) if soup.title else ""
    description = soup.find("meta", attrs={"name": "description"})
    summary = str(description.get("content", "")) if isinstance(description, Tag) else ""

    # Harvest before stripping: footers and icon links are where contact details live.
    _reveal_emails(soup)
    hrefs = [str(a["href"]) for a in soup.find_all("a", href=True)]
    mailtos = " ".join(h[7:] for h in hrefs if h.lower().startswith("mailto:"))
    links = list(dict.fromkeys(
        canonical(h, url) for h in hrefs if not h.lower().startswith(("mailto:", "tel:", "javascript:", "#"))
    ))

    for tag in soup(["script", "style", "svg", "noscript", "template"]):
        tag.decompose()
    emails = find_emails(f"{mailtos} {soup.get_text(' ')}")
    for tag in soup(_NOISE):
        tag.decompose()
    for anchor in soup.find_all("a"):
        _simplify_anchor(anchor)

    body = markdownify(str(soup.body or soup), heading_style="ATX")
    # Marketing sites repeat blocks for mobile/desktop and carousels: keep the first copy.
    lines = dict.fromkeys(re.sub(r"\s+", " ", line).strip() for line in body.splitlines())
    markdown = "\n".join(line for line in [summary, *lines] if re.search(r"\w", line))
    if len(markdown) > max_chars:
        markdown = markdown[:max_chars].rsplit("\n", 1)[0] + "\n[page truncated]"
    return CleanPage(url, title, markdown, links, emails, len(html))
