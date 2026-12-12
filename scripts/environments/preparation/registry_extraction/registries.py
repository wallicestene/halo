"""Where each registry's record pages come from: a discoverer per source in ``sources.yaml`` that yields candidate
record URLs, with the registry's own structured values for the record when it publishes any (``gold``), and a marker
on the page text that tells a record page from a not-found page served with status 200.

Gold is a cross-check for the labels, never the label itself: an API often knows fields its page does not show."""

import csv
import io
import random
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

import httpx

_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; registry-extraction-dataset/1.0)"}

# A count with thousands separators, optionally in millions: "13,400", "2.5 million".
_FIGURE = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*(million)?", re.IGNORECASE)


@dataclass(frozen=True)
class Target:
    """``listing`` is the registry's own structured record when discovery read one (an API row), kept verbatim."""

    record_id: str
    url: str
    listing: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Registry:
    """``discover`` yields candidates in a seeded order, possibly forever (sampled identifiers); the collector stops
    at its limit. ``record_marker`` must match the rendered page text of a real record. ``fetcher`` is ``firecrawl``
    for a site that refuses scripted requests. ``gold`` maps a target's ``listing`` to schema fields."""

    discover: Callable[[httpx.Client, random.Random], Iterator[Target]]
    record_marker: re.Pattern[str]
    fetcher: str = "direct"
    gold: Callable[[dict[str, Any]], dict[str, Any]] | None = None


def _get_json(client: httpx.Client, url: str, **params: Any) -> Any:
    response = client.get(url, params=params, headers=_HEADERS, timeout=60)
    response.raise_for_status()
    return response.json()


def _discover_companies_house(client: httpx.Client, rng: random.Random) -> Iterator[Target]:
    # England and Wales numbers run to about 16.9 million; dissolved companies stay on the register for 20 years, so
    # a sampled number is often a real page. Scottish and Northern Irish numbers carry a prefix.
    while True:
        prefix = rng.choices(("", "SC", "NI"), weights=(90, 7, 3))[0]
        number = f"{rng.randint(1, 16_900_000):08d}" if not prefix else f"{prefix}{rng.randint(1, 830_000):06d}"
        url = f"https://find-and-update.company-information.service.gov.uk/company/{number}"
        yield Target(record_id=number, url=url)


def _discover_charity_commission(client: httpx.Client, rng: random.Random) -> Iterator[Target]:
    # Numbers from 1,000,000 up are the densely issued modern range; below it most numbers were never issued.
    while True:
        number = str(rng.randint(1_000_000, 1_212_000) if rng.random() < 0.7 else rng.randint(200_000, 999_999))
        url = f"https://register-of-charities.charitycommission.gov.uk/en/charity-search/-/charity-details/{number}"
        yield Target(record_id=number, url=url)


def _brreg_address(address: dict[str, Any] | None) -> str | None:
    if not address:
        return None
    lines = [*address.get("adresse", []), f"{address.get('postnummer', '')} {address.get('poststed', '')}".strip()]
    return ", ".join(line for line in lines if line) or None


def _brreg_gold(entity: dict[str, Any]) -> dict[str, Any]:
    industry = entity.get("naeringskode1") or {}
    return {
        "organisation_number": entity.get("organisasjonsnummer"),
        "name": entity.get("navn"),
        "organisation_form": (entity.get("organisasjonsform") or {}).get("beskrivelse"),
        "business_address": _brreg_address(entity.get("forretningsadresse")),
        "postal_address": _brreg_address(entity.get("postadresse")),
        # The page names the business address's municipality, or the postal address's when the business address has
        # none (there is none, or it is abroad).
        "municipality": next(
            (
                a["kommune"]
                for a in (entity.get("forretningsadresse"), entity.get("postadresse"))
                if a and a.get("kommune")
            ),
            None,
        ),
        "industry_code": industry.get("kode"),
        "industry_description": industry.get("beskrivelse"),
        "website": entity.get("hjemmeside"),
    }


def _discover_brreg(client: httpx.Client, rng: random.Random) -> Iterator[Target]:
    # The API pages at most 10,000 rows deep, so sample a random registration month, then a random page within it.
    # Sole proprietorships (ENK) are skipped: they are people.
    forms = ("AS", "ASA", "SA", "STI", "FLI", "ANS", "DA", "BA", "NUF")
    while True:
        start = date(1995, 1, 1) + timedelta(days=rng.randint(0, 11_000))
        params = {
            "organisasjonsform": rng.choice(forms),
            "fraRegistreringsdatoEnhetsregisteret": start.isoformat(),
            "tilRegistreringsdatoEnhetsregisteret": (start + timedelta(days=30)).isoformat(),
            "size": 20,
        }
        first = _get_json(client, "https://data.brreg.no/enhetsregisteret/api/enheter", **params)
        pages = min(first.get("page", {}).get("totalPages", 0), 10_000 // params["size"])
        if not pages:
            continue
        listing = _get_json(
            client, "https://data.brreg.no/enhetsregisteret/api/enheter", page=rng.randrange(pages), **params
        )
        for entity in listing.get("_embedded", {}).get("enheter", []):
            number = entity["organisasjonsnummer"]
            yield Target(
                record_id=number, url=f"https://virksomhet.brreg.no/nb/oppslag/enheter/{number}", listing=entity
            )


def _discover_canada_recalls(client: httpx.Client, rng: random.Random) -> Iterator[Target]:
    rows = _get_json(
        client, "https://recalls-rappels.canada.ca/sites/default/files/opendata-donneesouvertes/HCRSAMOpenData.json"
    )
    rows = [row for row in rows if "/en/" in row.get("URL", "")]
    rng.shuffle(rows)
    for row in rows:
        yield Target(record_id=str(row["NID"]), url=row["URL"].replace("\\/", "/"), listing=row)


def _first_figure(text: str | None) -> int | None:
    """The first count in ``text`` such as ``About 13,400 (In addition, about 5,600 were sold in Canada)``."""
    match = _FIGURE.search(text or "")
    if match is None:
        return None
    number = float(match.group(1).replace(",", ""))
    return round(number * 1_000_000 if match.group(2) else number)


def _cpsc_gold(recall: dict[str, Any]) -> dict[str, Any]:
    products = recall.get("Products") or [{}]
    return {
        "recall_number": recall.get("RecallNumber"),
        "recall_date": (recall.get("RecallDate") or "")[:10] or None,
        "product_name": products[0].get("Name"),
        "hazard": ((recall.get("Hazards") or [{}])[0]).get("Name"),
        # The summary's remedy line lists the options; Remedies holds the instructions paragraph further down.
        "remedy": [o["Option"] for o in recall.get("RemedyOptions") or [] if o.get("Option")] or None,
        "units": _first_figure(products[0].get("NumberOfUnits")),
        "manufacturers": [m["Name"] for m in recall.get("Manufacturers") or [] if m.get("Name")] or None,
    }


def _discover_cpsc(client: httpx.Client, rng: random.Random) -> Iterator[Target]:
    months = [date(year, month, 1) for year in range(2015, 2027) for month in range(1, 13)]
    rng.shuffle(months)
    for start in months:
        end = (start + timedelta(days=32)).replace(day=1) - timedelta(days=1)
        recalls = _get_json(
            client,
            "https://www.saferproducts.gov/RestWebServices/Recall",
            format="json",
            RecallDateStart=start.isoformat(),
            RecallDateEnd=end.isoformat(),
        )
        rng.shuffle(recalls)
        for recall in recalls:
            if recall.get("URL"):
                yield Target(record_id=str(recall["RecallID"]), url=recall["URL"], listing=recall)


def _discover_modern_slavery(client: httpx.Client, rng: random.Random) -> Iterator[Target]:
    response = client.get(
        "https://modern-slavery-statement-registry.service.gov.uk/download", headers=_HEADERS, timeout=120
    )
    response.raise_for_status()
    links = re.findall(r'href="([^"]+\.csv)"', response.text)
    if not links:
        raise RuntimeError("the modern slavery registry's download page lists no CSV; read the page and update this")
    data = client.get(httpx.URL(str(response.url)).join(links[-1]), headers=_HEADERS, timeout=300)
    data.raise_for_status()
    rows = list(csv.DictReader(io.StringIO(data.content.decode("utf-8-sig"))))
    rng.shuffle(rows)
    for row in rows:
        url = row.get("StatementURL") or row.get("URL") or ""
        if url:
            yield Target(record_id=url.rstrip("/").rsplit("/", 2)[-2], url=url, listing=row)


REGISTRIES: dict[str, Registry] = {
    "uk_companies_house": Registry(_discover_companies_house, re.compile(r"Company number\s+\**[A-Z0-9]{8}\b")),
    "uk_charity_commission": Registry(_discover_charity_commission, re.compile(r"Charity number: \d+")),
    "no_enhetsregisteret": Registry(
        _discover_brreg, re.compile(r"Organisasjonsnummer: \d{3} \d{3} \d{3}"), gold=_brreg_gold
    ),
    # Archived advisories use another layout (Subcategory, Starting date, Type of communication) that the schema's
    # fields do not name; only the current layout, with its Summary section, is kept.
    "ca_recalls": Registry(_discover_canada_recalls, re.compile(r"(?m)^## Summary$")),
    "cpsc_recalls": Registry(_discover_cpsc, re.compile(r"(?i)recall"), fetcher="firecrawl", gold=_cpsc_gold),
    "uk_modern_slavery": Registry(_discover_modern_slavery, re.compile(r"(?i)modern slavery statement")),
}
