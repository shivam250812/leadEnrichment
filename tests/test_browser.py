"""Real Chromium against a local server that misbehaves in the usual ways."""
import asyncio
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest

from enricher.browser import FetchError, PageFetcher
from enricher.config import Settings

PAGES = {
    "/js": (200, "<body><script>document.body.innerHTML='<h1>'+'Ren'+'dered</h1>'</script></body>"),
    "/challenge": (403, "<title>Just a moment...</title>"),
    "/forbidden": (403, "<body>no</body>"),
    "/busy": (503, "<body>busy</body>"),
    "/private/x": (200, "<body>secret</body>"),
    "/robots.txt": (200, "User-agent: *\nDisallow: /private"),
}
hits: list[str] = []


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        hits.append(self.path)
        if self.path == "/robots.txt" and hits.count("/robots.txt") == 1:
            return  # drop the connection without answering
        if self.path == "/slow":
            time.sleep(3)
        status, body = PAGES.get(self.path, (404, "<body>missing</body>"))
        if self.path == "/flaky" and hits.count("/flaky") > 1:
            status, body = 200, "<body>recovered</body>"
        elif self.path == "/flaky":
            status = 503
        try:
            self.send_response(status)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(body.encode())
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, *args):
        pass


@pytest.fixture(scope="module")
def results():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}"

    async def go():
        async with PageFetcher(Settings(page_timeout_ms=1500)) as fetcher:
            async def one(path):
                try:
                    return (await fetcher.fetch(base + path)).html
                except FetchError as exc:
                    return exc
            paths = ["/js", "/missing", "/challenge", "/forbidden", "/busy", "/flaky", "/slow", "/private/x"]
            return dict(zip(paths, await asyncio.gather(*map(one, paths))))

    yield asyncio.run(go())
    server.shutdown()


def test_javascript_is_rendered(results):
    assert "<h1>Rendered</h1>" in results["/js"]


@pytest.mark.parametrize("path,message", [
    ("/missing", "HTTP 404"), ("/challenge", "bot challenge"), ("/forbidden", "access denied"),
    ("/busy", "HTTP 503"), ("/private/x", "robots.txt"),
])
def test_bad_pages_raise_fetch_error(results, path, message):
    assert isinstance(results[path], FetchError) and message in str(results[path])


def test_recovery(results):
    assert "recovered" in results["/flaky"]  # second attempt
    assert "missing" in str(results["/slow"]) or "404" in str(results["/slow"])  # timed out, then plain HTTP answered
    assert "/private/x" not in hits
    assert hits.count("/robots.txt") == 2  # first download was dropped, then one shared retry
    assert hits.count("/missing") == 1  # permanent errors are not retried
