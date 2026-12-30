"""Links, cleaning and grounding: pure functions, no network."""
import pytest

from enricher.agent import remove_unsupported
from enricher.cleaner import clean_html, find_emails
from enricher.links import categorize, fallback_links, is_same_site, normalize_domain, rank_links
from enricher.models import CompanyProfile

HTML = """<html><head><title>Acme</title><meta name="description" content="We make APIs."><style>.x{}</style></head>
<body><nav><a href="/login">Login</a></nav><script>var secret=1</script><h1>Hello</h1><p>Same</p><p>Same</p>
<a href="https://www.linkedin.com/in/jane-doe/"><svg></svg></a><a href="/about?x=1#top">About</a>
<span data-cfemail="422b2c242d022321272f276c2b2d">[protected]</span>
<footer><a href="mailto:Sales@acme.io?subject=Hi">Mail</a></footer></body></html>"""


def profile(**changes) -> CompanyProfile:
    data = {"company_overview": "A. B.", "target_audience": "Devs", "contact_emails": [], "leadership": [],
            "confidence_score": 0.5}
    return CompanyProfile.model_validate(data | changes)


def test_clean_html_strips_noise_but_keeps_facts():
    page = clean_html(HTML, "https://acme.io")
    assert "We make APIs." in page.markdown and "# Hello" in page.markdown
    assert "secret" not in page.markdown and "Login" not in page.markdown
    assert page.markdown.count("Same") == 1
    assert "linkedin.com/in/jane-doe" in page.markdown
    assert page.emails == ["sales@acme.io", "info@aceme.io"]  # footer mailto, then Cloudflare-encoded
    assert "https://acme.io/about" in page.links


def test_clean_html_truncates_and_survives_empty_input():
    assert len(clean_html("<body>" + "<p>word</p>" * 1, "https://a.io").markdown) == 4
    long = "".join(f"<p>line {i}</p>" for i in range(5000))
    assert len(clean_html(long, "https://a.io", 1000).markdown) < 1050
    assert clean_html("", "https://a.io").markdown == ""


def test_find_emails_ignores_assets_and_placeholders():
    assert find_emails("logo@2x.png you@example.com hi@email.real.com") == ["hi@email.real.com"]


@pytest.mark.parametrize("raw", ["https://www.Postman.com/x", "postman.com", " POSTMAN.com "])
def test_normalize_domain(raw):
    assert normalize_domain(raw) == "postman.com"


@pytest.mark.parametrize("raw", ["", "not a domain", "localhost", "127.0.0.1", "file:///etc/passwd"])
def test_normalize_domain_rejects(raw):
    with pytest.raises(ValueError):
        normalize_domain(raw)


def test_same_site():
    assert is_same_site("https://docs.a.io/x", "a.io")
    assert not is_same_site("https://evila.io", "a.io")
    assert not is_same_site("file://a.io/etc", "a.io")


def test_link_ranking_covers_each_category_first():
    base = "https://a.io"
    ranked = rank_links([f"{base}/company/careers", f"{base}/customers/x", f"{base}/company/contact-us",
                         f"{base}/company/about-a", f"{base}/blog/about", f"{base}/privacy",
                         f"{base}/customers", "https://other.io/about"], "a.io")
    assert ranked == [f"{base}/company/contact-us", f"{base}/company/about-a", f"{base}/privacy",
                      f"{base}/customers", f"{base}/customers/x"]
    assert categorize(f"{base}/company") == "about"
    assert fallback_links(ranked, base) == [f"{base}/team", f"{base}/pricing"]


def test_remove_unsupported_drops_hallucinations():
    result = profile(
        contact_emails=["Info@a.io", "made@up.io"],
        leadership=[
            {"name": "Jane Doe", "title": "CEO", "linkedin_url": "https://linkedin.com/in/jane"},
            {"name": "John Roe", "title": "CTO", "linkedin_url": "https://linkedin.com/in/guessed"},
            {"name": "Nobody Real", "title": "CFO", "linkedin_url": None},
        ],
    )
    warnings = remove_unsupported(result, "info@a.io Jane  Doe https://uk.linkedin.com/in/jane/ John Roe")
    assert result.contact_emails == ["info@a.io"]
    assert [(p.name, p.linkedin_url) for p in result.leadership] == [
        ("Jane Doe", "https://linkedin.com/in/jane"), ("John Roe", None)]
    assert len(warnings) == 3


def test_confidence_is_clamped():
    assert profile(confidence_score=7).confidence_score == 1.0
