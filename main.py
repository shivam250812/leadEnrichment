"""Command line entry point: python main.py postman.com supabase.com vapi.ai"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from playwright.async_api import Error as PlaywrightError

from enricher.agent import EnrichmentAgent
from enricher.browser import PageFetcher
from enricher.config import Settings
from enricher.crawler import SiteCrawler
from enricher.llm import create_llm, key_variable
from enricher.models import CompanyRecord
from enricher.pipeline import run

DEFAULT_DOMAINS = ["postman.com", "supabase.com", "vapi.ai"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Turn company domains into structured lead intelligence.")
    parser.add_argument("domains", nargs="*", default=DEFAULT_DOMAINS, help="default: the 3 test domains")
    parser.add_argument("-o", "--output", type=Path, default=Path("output.json"))
    parser.add_argument("--crawl-only", action="store_true", help="skip the LLM (no API key needed)")
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser.parse_args()


def save(records: list[CompanyRecord], path: Path) -> None:
    """Write via a temp file, so an interrupted run never leaves broken JSON behind."""
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps([r.model_dump() for r in records], indent=2, ensure_ascii=False) + "\n")
    temp.replace(path)


def print_summary(records: list[CompanyRecord]) -> None:
    print(f"\n{'DOMAIN':<24}{'STATUS':<10}{'PAGES':>6}{'EMAILS':>8}{'PEOPLE':>8}{'CONF':>7}{'TOKENS':>9}{'COST':>10}")
    for r in records:
        emails = len(r.profile.contact_emails if r.profile else r.emails_found_by_crawler)
        people = str(len(r.profile.leadership)) if r.profile else "-"
        confidence = f"{r.profile.confidence_score:.2f}" if r.profile else "-"
        u = r.usage
        tokens = u.input_tokens + u.cache_write_tokens + u.cache_read_tokens + u.output_tokens if u else 0
        cost = f"${u.estimated_cost_usd:.4f}" if u and u.estimated_cost_usd is not None else "-"
        print(f"{r.domain:<24}{r.status:<10}{len(r.pages_used):>6}{emails:>8}{people:>8}"
              f"{confidence:>7}{tokens:>9}{cost:>10}")
        if r.error:
            print(f"  error: {r.error}")


async def main() -> int:
    args = parse_args()
    load_dotenv(Path(__file__).with_name(".env"))
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("enricher").setLevel(logging.DEBUG if args.verbose else logging.INFO)
    settings = Settings.from_env()

    if not args.crawl_only and not os.getenv(key_variable(settings.model)):
        print(f"{key_variable(settings.model)} is not set. Add it to .env, or use --crawl-only.", file=sys.stderr)
        return 2
    try:
        async with PageFetcher(settings) as fetcher:
            crawler = SiteCrawler(fetcher, settings)
            agent = None if args.crawl_only else EnrichmentAgent(create_llm(settings), crawler, settings)
            records = await run(args.domains, crawler, agent, settings, lambda r: save(r, args.output))
    except PlaywrightError as exc:
        print(f"Could not start the browser. Run: playwright install chromium\n{exc.message}", file=sys.stderr)
        return 2
    print_summary(records)
    print(f"\nSaved to {args.output}")
    return 0 if any(r.status != "failed" for r in records) else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
