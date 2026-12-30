"""Runs every domain and guarantees one record for each, whatever goes wrong."""
from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable

from .agent import EnrichmentAgent, ExtractionError
from .browser import FetchError
from .config import Settings
from .crawler import SiteCrawl, SiteCrawler
from .links import normalize_domain
from .models import CompanyRecord, Usage

log = logging.getLogger(__name__)


async def enrich_domain(raw_domain: str, crawler: SiteCrawler, agent: EnrichmentAgent | None,
                        settings: Settings) -> CompanyRecord:
    """Enrich one domain. Never raises: failures are reported in the record."""
    started = time.monotonic()
    record = CompanyRecord(domain=raw_domain, status="failed")
    crawl: SiteCrawl | None = None
    try:
        async with asyncio.timeout(settings.domain_timeout_s):
            record.domain = normalize_domain(raw_domain)
            crawl = await crawler.crawl(record.domain)
            record.status = "partial"
            if agent:
                record.usage = Usage(model=settings.model)
                record.profile = await agent.extract(crawl, record.usage)
                record.status = "success"
    except (FetchError, ExtractionError, ValueError) as exc:
        record.error = str(exc)
    except TimeoutError:
        record.error = f"gave up after {settings.domain_timeout_s}s"
    except Exception as exc:  # last resort: one bad site must not end the run
        log.exception("[%s] unexpected error", raw_domain)
        record.error = f"unexpected {type(exc).__name__}: {exc}"

    if crawl:
        record.emails_found_by_crawler = crawl.emails
        record.pages_used = [page.url for page in crawl.pages]
        record.raw_html_chars = sum(page.raw_chars for page in crawl.pages)
        record.llm_text_chars = sum(len(page.markdown) for page in crawl.pages)
        record.warnings = crawl.warnings
    record.duration_seconds = round(time.monotonic() - started, 1)
    return record


async def run(domains: list[str], crawler: SiteCrawler, agent: EnrichmentAgent | None, settings: Settings,
              on_progress: Callable[[list[CompanyRecord]], None]) -> list[CompanyRecord]:
    """Process domains concurrently. `on_progress` gets the finished records, in input order."""
    gate = asyncio.Semaphore(settings.concurrency)
    done: dict[int, CompanyRecord] = {}

    async def worker(index: int, domain: str) -> None:
        async with gate:
            done[index] = await enrich_domain(domain, crawler, agent, settings)
        on_progress([done[i] for i in sorted(done)])

    await asyncio.gather(*(worker(i, d) for i, d in enumerate(domains)))
    return [done[i] for i in sorted(done)]
