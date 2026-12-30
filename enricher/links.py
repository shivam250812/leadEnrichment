"""URL rules: what belongs to a site, and which links are worth visiting."""
from __future__ import annotations

import re
from urllib.parse import urljoin, urlsplit, urlunsplit

# Checked in order: a link gets the first category whose pattern matches its path.
CATEGORIES: list[tuple[str, re.Pattern[str]]] = [
    ("team", re.compile(r"/(our-|meet-the-)?(team|leadership|people|founders|management|executives)\b")),
    ("contact", re.compile(r"/(contact(-us|-sales)?|talk-to-sales)\b")),
    ("about", re.compile(r"/(about[\w-]*|our-story|who-we-are)(/|$)|/company$")),
    ("privacy", re.compile(r"/(privacy[\w-]*|imprint|impressum)(/|$)")),  # often the only page with an email
    ("pricing", re.compile(r"/(pricing|plans)\b")),
    ("support", re.compile(r"/support(/|$)")),
    ("customers", re.compile(r"/(customers|case-studies|solutions)\b")),
]
_SKIP = re.compile(
    r"/(blog|docs|changelog|login|signin|signup|sign-in|sign-up|events?|templates|careers|jobs)(/|$)"
    r"|\.(pdf|zip|png|jpe?g|svg|gif|webp|mp4|xml|dmg|exe)$"
)
# Never useful to the agent, even when it is exploring on its own.
_DEAD_END = re.compile(
    r"/(login|signin|signup|sign-in|sign-up|templates|cdn-cgi)(/|$)|\.(pdf|zip|png|jpe?g|svg|gif|webp|mp4|xml|dmg|exe)$"
)
# Pages outside CATEGORIES that often name founders and executives.
_NEWS = re.compile(r"founder|ceo|series-[a-h]\b|funding|rais(es|ed|ing)|news|\bpress\b|author|careers|blog$")
FALLBACK_PATHS: dict[str, str] = {
    "about": "/about", "team": "/team", "contact": "/contact", "pricing": "/pricing",
}


def normalize_domain(value: str) -> str:
    """Turn 'https://www.Example.com/x' into 'example.com'. Raises ValueError if it isn't a domain."""
    value = value.strip().lower()
    host = urlsplit(value if "://" in value else f"https://{value}").hostname or ""
    host = host.removeprefix("www.")
    if not re.fullmatch(r"([a-z0-9]([a-z0-9-]*[a-z0-9])?\.)+[a-z][a-z0-9-]*[a-z0-9]", host):
        raise ValueError(f"not a valid domain: {value!r}")
    return host


def is_same_site(url: str, domain: str) -> bool:
    parts = urlsplit(url)
    host = parts.hostname or ""
    return parts.scheme in ("http", "https") and (host == domain or host.endswith(f".{domain}"))


def canonical(url: str, base: str = "") -> str:
    """Absolute URL without query, fragment or trailing slash, so duplicates collapse."""
    parts = urlsplit(urljoin(base, url))
    return urlunsplit((parts.scheme, parts.netloc.lower(), parts.path.rstrip("/"), "", ""))


def categorize(url: str) -> str | None:
    path = urlsplit(url).path.lower()
    if _SKIP.search(path):
        return None
    return next((name for name, pattern in CATEGORIES if pattern.search(path)), None)


def rank_links(urls: list[str], domain: str) -> list[str]:
    """Relevant same-site links, best first: one per category, then the runners-up."""
    buckets: dict[str, list[str]] = {name: [] for name, _ in CATEGORIES}
    for url in dict.fromkeys(urls):
        category = categorize(url) if is_same_site(url, domain) else None
        if category:
            buckets[category].append(url)
    for bucket in buckets.values():
        bucket.sort(key=lambda u: (urlsplit(u).path.count("/"), len(u)))  # shallow pages first
    depth = max(map(len, buckets.values()))
    return [bucket[i] for i in range(depth) for bucket in buckets.values() if i < len(bucket)]


def explorable_links(urls: list[str], domain: str) -> list[str]:
    """Every same-site link the agent may choose from: likely sources of names first, then the rest."""
    ranked = rank_links(urls, domain)
    others = [u for u in dict.fromkeys(urls)
              if is_same_site(u, domain) and u not in ranked and not _DEAD_END.search(urlsplit(u).path.lower())]
    news = [u for u in others if _NEWS.search(urlsplit(u).path.lower())]
    return [*news, *ranked, *(u for u in others if u not in news)]


def fallback_links(found: list[str], homepage: str) -> list[str]:
    """Common paths to probe for the categories the homepage did not link to."""
    present = {categorize(url) for url in found}
    return [canonical(path, homepage) for name, path in FALLBACK_PATHS.items() if name not in present]
