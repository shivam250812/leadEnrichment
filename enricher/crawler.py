"""Crawl one company site: homepage first, then its most relevant subpages."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

from .browser import FetchError, PageFetcher
from .cleaner import CleanPage, clean_html
from .config import Settings
from .links import canonical, explorable_links, fallback_links, is_same_site, rank_links

log = logging.getLogger(__name__)


@dataclass
class SiteCrawl:
    domain: str
    pages: list[CleanPage] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    visited: set[str] = field(default_factory=set)

    @property
    def emails(self) -> list[str]:
        return list(dict.fromkeys(email for page in self.pages for email in page.emails))

    @property
    def unvisited_links(self) -> list[str]:
        links = [link for page in self.pages for link in page.links]
        return [url for url in explorable_links(links, self.domain) if url not in self.visited]

    def links_only_on(self, page: CleanPage) -> list[str]:
        """Links no other page has, which leaves out the menu and footer repeated across the site."""
        seen = {link for other in self.pages if other is not page for link in other.links}
        return [url for url in explorable_links(page.links, self.domain) if url not in self.visited | seen]


class SiteCrawler:
    def __init__(self, fetcher: PageFetcher, settings: Settings) -> None:
        self._fetcher = fetcher
        self._settings = settings

    async def add_page(self, crawl: SiteCrawl, url: str) -> CleanPage | None:
        """Fetch, clean and store a page. Returns None if it duplicates one already held."""
        crawl.visited.add(canonical(url))
        raw = await self._fetcher.fetch(url)
        final_url = canonical(raw.url)
        if not is_same_site(final_url, crawl.domain) and crawl.pages:
            raise FetchError(f"redirected off-site to {final_url}")
        if any(page.url == final_url for page in crawl.pages):
            return None
        crawl.visited.add(final_url)
        page = clean_html(raw.html, final_url, self._settings.max_chars_per_page)
        if not page.markdown:
            raise FetchError("page has no readable text")
        crawl.pages.append(page)
        log.info("[%s] read %s (%d -> %d chars)", crawl.domain, final_url, page.raw_chars, len(page.markdown))
        return page

    async def crawl(self, domain: str) -> SiteCrawl:
        """Raises FetchError only if the homepage is unreachable at every address."""
        crawl = SiteCrawl(domain)
        homepage = await self._open_homepage(crawl)
        found = rank_links(homepage.links, domain)
        guesses = fallback_links(found, homepage.url)
        for url in [*found, *guesses]:
            if len(crawl.pages) >= self._settings.max_pages:
                break
            if url in crawl.visited:
                continue
            try:
                await self.add_page(crawl, url)
            except FetchError as exc:
                if url not in guesses:  # a missing guessed path is expected, not a problem
                    crawl.warnings.append(f"{url}: {exc}")
        return crawl

    async def _open_homepage(self, crawl: SiteCrawl) -> CleanPage:
        errors: list[str] = []
        for url in (f"https://{crawl.domain}", f"https://www.{crawl.domain}", f"http://{crawl.domain}"):
            try:
                page = await self.add_page(crawl, url)
                if page:
                    return page
            except FetchError as exc:
                errors.append(f"{url}: {exc}")
        raise FetchError("; ".join(errors))
