"""Headless-browser fetching with retries, block detection and a plain-HTTP fallback."""
from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass
from types import TracebackType
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser

import httpx
from playwright.async_api import Browser, Playwright, Route, async_playwright
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import TimeoutError as PlaywrightTimeout

from .config import Settings

log = logging.getLogger(__name__)

_BLOCKED_ASSETS = {"image", "media", "font"}
_CHALLENGE = re.compile(
    r"<title>[^<]*(just a moment|attention required|access denied|are you a robot|verify you are human)", re.I
)
_RETRYABLE = {408, 425, 429, 500, 502, 503, 504}


class FetchError(Exception):
    """A page could not be used. `retryable` says whether trying again may help."""

    def __init__(self, message: str, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable


@dataclass
class RawPage:
    url: str  # after redirects
    html: str


def check_response(status: int, html: str) -> None:
    """Raise FetchError for error pages and bot challenges."""
    if _CHALLENGE.search(html[:5000]):
        raise FetchError(f"bot challenge (HTTP {status})")
    if status in (401, 403):
        raise FetchError(f"access denied (HTTP {status})")
    if status >= 400:
        raise FetchError(f"HTTP {status}", retryable=status in _RETRYABLE)


class PageFetcher:
    """Shares one Chromium instance across all domains. Use as an async context manager."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._playwright: Playwright | None = None
        self._browser: Browser | None = None
        self._robots: dict[str, RobotFileParser] = {}
        self._robots_lock = asyncio.Lock()

    async def __aenter__(self) -> "PageFetcher":
        self._playwright = await async_playwright().start()
        try:
            self._browser = await self._playwright.chromium.launch(headless=True)
        except PlaywrightError:
            await self._playwright.stop()
            raise
        return self

    async def __aexit__(self, exc_type: type[BaseException] | None, exc: BaseException | None,
                        tb: TracebackType | None) -> None:
        if self._browser:
            await self._browser.close()
        if self._playwright:
            await self._playwright.stop()

    async def fetch(self, url: str) -> RawPage:
        """Fetch a rendered page, or raise FetchError."""
        if not await self._allowed_by_robots(url):
            raise FetchError("disallowed by robots.txt")
        error = FetchError("not attempted")
        for attempt in range(self._settings.fetch_attempts):
            if attempt:
                await asyncio.sleep(2 ** attempt)
            try:
                return await self._render(url)
            except FetchError as exc:
                error = exc
                log.debug("attempt %d failed for %s: %s", attempt + 1, url, exc)
                if not exc.retryable:
                    raise
        log.info("browser failed for %s (%s); trying plain HTTP", url, error)
        return await self._plain_http(url)

    async def _render(self, url: str) -> RawPage:
        assert self._browser, "use PageFetcher as an async context manager"
        try:
            context = await self._browser.new_context(locale="en-US")
        except PlaywrightError as exc:
            raise FetchError(f"browser unavailable: {exc.message}", retryable=True) from exc
        try:
            page = await context.new_page()
            await page.route("**/*", self._skip_heavy_assets)
            response = await page.goto(
                url, wait_until="domcontentloaded", timeout=self._settings.page_timeout_ms
            )
            await self._settle(page)
            html = await page.content()
            check_response(response.status if response else 200, html)
            return RawPage(page.url, html)
        except PlaywrightTimeout as exc:
            raise FetchError("page load timed out", retryable=True) from exc
        except PlaywrightError as exc:
            reason = exc.message.splitlines()[0]
            raise FetchError(reason, retryable="ERR_NAME_NOT_RESOLVED" not in reason) from exc
        finally:
            try:
                await context.close()
            except PlaywrightError:
                pass

    @staticmethod
    async def _settle(page) -> None:  # type: ignore[no-untyped-def]
        """Give client-side rendering and lazy sections a bounded chance to appear."""
        for action in (
            lambda: page.wait_for_load_state("networkidle", timeout=5_000),
            lambda: page.evaluate("window.scrollTo(0, document.body.scrollHeight)"),
            lambda: page.wait_for_timeout(700),
        ):
            try:
                await action()
            except PlaywrightTimeout:
                continue  # analytics often keep the network busy; the DOM is usually ready

    @staticmethod
    async def _skip_heavy_assets(route: Route) -> None:
        if route.request.resource_type in _BLOCKED_ASSETS:
            await route.abort()
        else:
            await route.continue_()

    async def _plain_http(self, url: str) -> RawPage:
        try:
            async with httpx.AsyncClient(follow_redirects=True, timeout=15) as client:
                response = await client.get(url)
        except (httpx.HTTPError, httpx.InvalidURL) as exc:
            raise FetchError(f"{type(exc).__name__}: {exc}") from exc
        check_response(response.status_code, response.text)
        return RawPage(str(response.url), response.text)

    async def _allowed_by_robots(self, url: str) -> bool:
        parts = urlsplit(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        async with self._robots_lock:  # concurrent pages of one site share a single download
            if origin not in self._robots:
                rules = RobotFileParser()
                rules.parse(await self._download_robots(origin))
                self._robots[origin] = rules
        return self._robots[origin].can_fetch("*", url)

    @staticmethod
    async def _download_robots(origin: str) -> list[str]:
        """Lines of robots.txt. Still unreadable after a retry means no stated restrictions."""
        for attempt in range(2):
            try:
                async with httpx.AsyncClient(follow_redirects=True, timeout=10) as client:
                    response = await client.get(f"{origin}/robots.txt")
                return response.text.splitlines() if response.status_code == 200 else []
            except (httpx.HTTPError, httpx.InvalidURL) as exc:
                log.debug("robots.txt attempt %d failed for %s: %s", attempt + 1, origin, exc)
        return []
