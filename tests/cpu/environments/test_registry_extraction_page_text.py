#!/usr/bin/env python
"""Registry page text for ``web_extraction``: fields in definition lists read as ``term: value``, and code, chrome and
link targets never reach the model. Skipped where the dataset-preparation dependencies are not installed."""

import pytest

pytest.importorskip("markdownify")

from scripts.environments.preparation.registry_extraction.page_text import render_page  # noqa: E402

PAGE = """<html><head><title>t</title><script>var x = 1;</script></head><body>
<nav><a href="/">Home</a></nav>
<main>
  <h1>ACME LIMITED</h1>
  <dl><dt>Company status</dt><dd>Active</dd><dt>Incorporated on:</dt><dd>3 May 2011</dd></dl>
  <p>See the <a href="https://example.org/filing">filing history</a>.</p>
  <img src="/logo.png" alt="logo">
  <form><input name="q"><button>Search</button></form>
</main>
<footer>Crown copyright</footer>
</body></html>"""


def test_definition_lists_read_as_term_and_value_lines():
    text = render_page(PAGE)
    assert "Company status: Active" in text
    assert "Incorporated on: 3 May 2011" in text


def test_code_chrome_and_link_targets_are_dropped():
    text = render_page(PAGE)
    for absent in ("var x", "Home", "Crown copyright", "https://example.org", "logo.png", "Search"):
        assert absent not in text
    assert "See the filing history." in text


def test_a_page_without_main_renders_its_body():
    assert render_page("<html><body><h2>Recall</h2><p>Units: 12,000</p></body></html>") == "## Recall\n\nUnits: 12,000"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
