"""Name normalisation, facility codes, operator aliases and similarity (datacenters.text)."""

import pytest

from smr_dc_learning.datacenters import text


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("Digital Realty  ACC3 Data Center!", "digital realty acc3 data center"),
        ("Meta – Cedar Hollow Datacenter", "meta cedar hollow datacenter"),
        ("  QTS Lakeview LKV2-DC1 ", "qts lakeview lkv2 dc1"),
        (None, ""),
        (float("nan"), ""),
    ],
)
def test_normalize_name(raw, expected):
    assert text.normalize_name(raw) == expected


def test_strip_generic_removes_data_center_words_and_legal_suffixes():
    assert text.strip_generic("Meta Cedar Hollow Data Center LLC") == "meta cedar hollow"
    assert (
        text.strip_generic("Amazon Web Services Datacenter Complex")
        == "amazon web services complex"
    )
    assert text.strip_generic("Data Center") == ""


@pytest.mark.parametrize(
    "raw, codes",
    [
        ("AWS IAD-147 Old Mill Road", {"IAD147"}),
        ("Amazon IAD601", {"IAD601"}),
        ("PDX50/53", {"PDX50", "PDX53"}),
        ("NVA1;NVA2;NVA3", {"NVA1", "NVA2", "NVA3"}),
        ("Prime DFW03-01", {"DFW3"}),
        ("IAD1-A", {"IAD1A"}),
        ("Microsoft Millbrook 2 Data Center Building 9", set()),  # building numbers are not codes
        ("TX-18, Fort Stockton", set()),  # road numbers are not codes
        ("US 50 Corridor Data Center", set()),
        ("Digital Realty IAD58 (Building P)", {"IAD58"}),
        ("Equinix Harbor City NY9", {"NY9"}),
        ("QTS Lakeview LKV2-DC1", {"LKV2", "DC1"}),
        ("", set()),
        (None, set()),
    ],
)
def test_extract_codes(raw, codes):
    assert text.extract_codes(raw) == codes


@pytest.mark.parametrize(
    "raw, canon",
    [
        ("Amazon Web Services", "Amazon Web Services"),
        ("Amazon AWS", "Amazon Web Services"),
        ("Amazon Data Services, Inc.", "Amazon Web Services"),
        ("amazon", "Amazon Web Services"),
        ("Facebook", "Meta"),
        ("Meta Platforms, Inc.", "Meta"),
        ("Meta #confident", "Meta"),
        ("Google LLC", "Google"),
        ("Google Cloud", "Google"),
        ("Quality Technology Services", "QTS"),
        ("QTS Data Centers", "QTS"),
        ("DuPont Fabros Technology", "Digital Realty"),
        ("Cyxtera", "Centersquare"),
        ("Csquare", "Centersquare"),
        ("CenturyLink", "Lumen"),
        ("NTT Global Data Centers", "NTT"),
        ("RagingWire", "NTT"),
        ("SpaceXAI #confident", "xAI"),
        ("Iren Ltd", "IREN"),
        ("Company Not Disclosed", None),
        ("", None),
        (None, None),
        ("Some Unknown Startup Inc.", "Some Unknown Startup"),
    ],
)
def test_canonical_operator(raw, canon):
    assert text.canonical_operator(raw) == canon


@pytest.mark.parametrize(
    "operator, name, cls",
    [
        ("Amazon Web Services", None, "hyperscale"),
        ("Meta", "Meta Cedar Hollow Datacenter", "hyperscale"),
        ("Oracle", "OpenAI Stargate Harbor", "ai_campus"),
        ("CoreWeave", None, "ai_campus"),
        ("Digital Realty", None, "wholesale"),
        ("QTS", None, "wholesale"),
        ("Equinix", None, "retail_colo"),
        ("Flexential", None, "retail_colo"),
        ("Sandia National Laboratories", "HPC", "public"),
        (None, "University of Florida HiPerGator", "public"),
        ("Riot Platforms", None, "crypto"),
        ("National Security Agency", "Texas Cryptologic Center", "public"),  # not crypto mining
        ("Barclays", "Barclays Datacenter", "enterprise"),
        (None, None, "unknown"),
    ],
)
def test_operator_class(operator, name, cls):
    assert text.operator_class(operator, name) == cls


@pytest.mark.parametrize(
    "operator, name, cls",
    [
        # a long keyword matches from the start of a word, not inside one (ledger DI-P045)
        ("The Whiting-Turner Contracting / Kinetic Infrastructure Solutions", "Project Larkspur", "enterprise"),
        ("Kestrel Group", "Kestrel Mainstream - Building 1", "enterprise"),
        ("Corvane Capital / Northfield Group Holdings / BrightVantage", None, "enterprise"),
        ("Harlow Creek Investments", "Harlow Creek Business Park (data center anchor)", "enterprise"),
        (None, "Elmwood Park data center", "unknown"),
        ("Tract", None, "wholesale"),
        ("Stream Data Centers", None, "wholesale"),
        ("Vantage Data Centers", None, "wholesale"),
        ("Ark Data Centers", None, "retail_colo"),
        ("Data Canopy", "Data Canopy Harbor Data Center", "retail_colo"),
        (None, "NCAR-Wyoming Supercomputing Center", "public"),
        # public: national laboratories by name, not any "Lawrence" or any HPC campus (ledger DI-P043)
        ("Lawrence Ridge Infrastructure", "Lawrence Ridge Infrastructure Data Center", "enterprise"),
        ("Lawrence Livermore National Laboratory", None, "public"),
        ("Westbury HPC Development", "Westbury HPC Data Center (former airfield site)", "enterprise"),
        ("Keel Infrastructure (formerly Bitfarms)", "Keel Ridgeline AI/HPC Data Center Campus", "crypto"),
    ],
)
def test_operator_class_keywords_match_whole_words(operator, name, cls):
    assert text.operator_class(operator, name) == cls


def test_name_similarity_is_symmetric_and_bounded():
    a, b = "AWS IAD-147 Old Mill Road", "Amazon Web Services IAD147"
    s = text.name_similarity(a, b)
    assert 0.0 <= s <= 1.0
    assert s == text.name_similarity(b, a)
    assert text.name_similarity("Meta Cedar Hollow Data Center", "Meta Cedar Hollow Datacenter") > 0.9
    assert text.name_similarity("Meta Cedar Hollow Data Center", "Google Lakeshore") < 0.3
    assert text.name_similarity("", "anything") == 0.0


def test_core_tokens_drop_operator_and_place_words():
    toks = text.core_tokens(
        "Digital Realty Ashburn ACC3 Data Center",
        operator="Digital Realty",
        place_words={"ashburn"},
    )
    assert toks == {"acc3"}
