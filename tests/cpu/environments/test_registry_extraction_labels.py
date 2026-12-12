#!/usr/bin/env python
"""Settling ``web_extraction`` labels from two labelers: agreement under the grader's comparison, the registry's own
value breaking a tie, and every other field left disputed for the adjudicator; and the registry value read the way
its page shows it. Skipped where the dataset-preparation dependencies are not installed."""

import pytest

pytest.importorskip("markdownify")

from halo.environments.tasks.extraction.records import build_schema  # noqa: E402
from scripts.environments.preparation.registry_extraction.label import settle_record  # noqa: E402
from scripts.environments.preparation.registry_extraction.registries import REGISTRIES  # noqa: E402

SCHEMA = build_schema(
    [
        {"name": "organisation_number", "type": "identifier", "description": "Number"},
        {"name": "incorporated_on", "type": "date", "description": "Date"},
        {"name": "activities", "type": "text", "description": "Activities"},
        {"name": "website", "type": "string", "description": "Website"},
    ]
)


def test_fields_the_labelers_agree_on_are_settled_in_any_spelling():
    a = {
        "organisation_number": "923 609 016",
        "incorporated_on": "3 May 2011",
        "activities": "Retail of food",
        "website": None,
    }
    b = {
        "organisation_number": "923609016",
        "incorporated_on": "2011-05-03",
        "activities": "Retail of food.",
        "website": "N/A",
    }
    label, how, disputed = settle_record([a, b], None, SCHEMA)
    assert disputed == []
    assert set(how.values()) == {"agree"}
    assert label["organisation_number"] == "923 609 016"


def test_the_registry_value_breaks_a_tie_only_when_one_labeler_matches_it():
    a = {"organisation_number": "923609016", "incorporated_on": "2011-05-03", "activities": "x", "website": "a.no"}
    b = {"organisation_number": "923609016", "incorporated_on": "2011-05-04", "activities": "x", "website": "b.no"}
    gold = {"incorporated_on": "2011-05-04", "website": "c.no"}
    label, how, disputed = settle_record([a, b], gold, SCHEMA)
    assert (label["incorporated_on"], how["incorporated_on"]) == ("2011-05-04", "gold")
    assert disputed == ["website"]


def test_a_missing_answer_counts_as_nulls_and_disagrees_with_a_stated_value():
    a = {"organisation_number": "923609016", "incorporated_on": None, "activities": None, "website": None}
    label, how, disputed = settle_record([a, None], None, SCHEMA)
    assert disputed == ["organisation_number"]
    assert label["website"] is None and how["website"] == "agree"


@pytest.mark.parametrize(
    ("addresses", "municipality"),
    [
        ({"forretningsadresse": {"kommune": "OSLO"}, "postadresse": {"kommune": "BÆRUM"}}, "OSLO"),
        ({"postadresse": {"kommune": "FLEKKEFJORD"}}, "FLEKKEFJORD"),
        ({"forretningsadresse": {"land": "Danmark"}, "postadresse": {"kommune": "HALDEN"}}, "HALDEN"),
        ({}, None),
    ],
)
def test_norway_reads_the_municipality_the_page_shows(addresses, municipality):
    gold = REGISTRIES["no_enhetsregisteret"].gold({"organisasjonsnummer": "923609016", **addresses})
    assert gold["municipality"] == municipality


@pytest.mark.parametrize(
    ("units", "count"),
    [
        ("About 1,000", 1000),
        ("About333,725", 333725),
        ("About 13,400 (In addition, about 5,600 were sold in Canada)", 13400),
        ("About 2.5 million", 2_500_000),
        (None, None),
    ],
)
def test_cpsc_reads_the_remedy_options_and_the_first_unit_count(units, count):
    recall = {"RemedyOptions": [{"Option": "Refund"}, {"Option": "Replace"}], "Products": [{"NumberOfUnits": units}]}
    gold = REGISTRIES["cpsc_recalls"].gold(recall)
    assert gold["remedy"] == ["Refund", "Replace"] and gold["units"] == count


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
