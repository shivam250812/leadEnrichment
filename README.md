# Lead Enrichment Agent

Give it company domains. It browses each site, sends the cleaned text to an LLM, and writes structured
company intelligence to `output.json`: overview, target audience, public emails, leadership and a confidence score.

## Setup

Requires Python 3.11 or newer.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
playwright install chromium
cp .env.example .env        # then add an Anthropic or Gemini API key
```

| Variable | Required | Purpose |
|---|---|---|
| `ANTHROPIC_API_KEY` or `GEMINI_API_KEY` | one of them | LLM extraction |
| `TAVILY_API_KEY` | no | Lets the agent search for LinkedIn URLs the site does not list |
| `LLM_MODEL` | no | Default `claude-opus-5-6`, or `gemini-3.5-flash-lite` when only the Gemini key is set |
| `LLM_EFFORT` | no | Default `medium` |
| `MAX_PAGES` | no | Pages crawled per site before the LLM step, default 6 |

## Run

```bash
python main.py                              # postman.com, supabase.com, vapi.ai
python main.py stripe.com linear.app -o leads.json
python main.py --crawl-only                 # test the scraper without an API key
python -m pytest                            # no API key needed
```

## How it works

```
domain -> browser.py -> cleaner.py -> agent.py  -> output.json
          crawler.py    links.py      llm.py
                                      search.py
```

1. **Browse.** Headless Chromium (Playwright) renders the homepage. Its links are ranked so that each useful
   category (team, contact, about, privacy, pricing, support, customers) is visited before any is repeated.
   Common paths such as `/about` are tried when the homepage does not link to one.
2. **Clean.** Scripts, styles, SVGs, navigation, footers and repeated blocks are removed and the rest becomes
   markdown. Emails are collected first, because they often sit in footers or behind Cloudflare's obfuscation.
   On the three test sites this cuts 2 to 6 MB of HTML per site to about 25,000 to 35,000 characters.
3. **Extract.** The LLM's reply is constrained to a JSON schema generated from a Pydantic model. If leaders or
   contacts are missing, it chooses further pages with `fetch_page` (company domain only) and follows the links it
   finds there, or calls `search_web`, up to 8 calls in total.
4. **Check.** Any email, person or LinkedIn URL that does not appear in the collected text is removed and listed
   under `warnings`.

## When things go wrong

Every domain gets a record, and results are saved as each one finishes.

| Problem | What happens |
|---|---|
| Timeout, 429 or 5xx | Retried with a delay, then tried once over plain HTTP |
| 404 or missing page | Skipped; the crawl continues |
| Bot challenge or 403 | Reported, not bypassed |
| `robots.txt` disallows a page | Not fetched |
| LLM busy or rate limited | Retried with increasing delays |
| LLM error, refusal or invalid output | Status is `partial`; crawled emails and pages are kept |
| Site unreachable | Status is `failed`, with the reason in `error` |

## Output

Each record holds `domain`, `status`, `profile`, `emails_found_by_crawler`, `pages_used`, `warnings`, `error`,
`raw_html_chars` and `llm_text_chars` (the size before and after cleaning), and `usage` with token counts and
estimated cost. Prices are the paid rates set in `enricher/costs.py`; a model not listed there gets no cost.
[`output.json`](output.json) is a sample from the three test domains.

## Limitations

- `confidence_score` is the LLM's own estimate against a rubric in the prompt, not a measured accuracy.
- The source check confirms that a name appears on the site, not that the person's title is current.
- LinkedIn is never scraped. Profile URLs come only from the company's site or search results.
- The agent chooses its own path, so repeated runs can find slightly different people.
- The sample output was made without a Tavily key. The sites do not link their leaders' LinkedIn profiles, so
  `linkedin_url` is null there; set `TAVILY_API_KEY` to have the agent search for them.
