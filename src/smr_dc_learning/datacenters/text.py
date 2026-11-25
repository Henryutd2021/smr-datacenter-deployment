"""Name normalisation, facility codes, operator aliases and classes, similarity.

Everything here is pure string logic so it can be unit-tested without data files. The alias table is the
single place where spelling variants and well-known acquisitions are folded; it is deliberately explicit
so every roll-up can be audited.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Iterable

from rapidfuzz import fuzz

# --------------------------------------------------------------------------------------------------
# basic normalisation
# --------------------------------------------------------------------------------------------------
_PUNCT = re.compile(r"[^a-z0-9]+")
_WS = re.compile(r"\s+")

GENERIC_WORDS = {
    "data",
    "center",
    "centre",
    "centers",
    "centres",
    "datacenter",
    "datacenters",
    "datacentre",
    "dc",
    "campus",
    "facility",
    "site",
    "project",
    "llc",
    "inc",
    "corp",
    "corporation",
    "co",
    "ltd",
    "lp",
    "plc",
    "the",
    "of",
    "and",
    "at",
    "in",
}
LEGAL_SUFFIXES = ("inc", "llc", "corp", "corporation", "ltd", "lp", "plc", "co", "company", "l p")
STOP_TOKENS = GENERIC_WORDS | {
    "a",
    "an",
    "for",
    "on",
    "by",
    "to",
    "with",
    "new",
    "north",
    "south",
    "east",
    "west",
}

STATE_ABBR = {
    "alabama": "AL",
    "alaska": "AK",
    "arizona": "AZ",
    "arkansas": "AR",
    "california": "CA",
    "colorado": "CO",
    "connecticut": "CT",
    "delaware": "DE",
    "district of columbia": "DC",
    "florida": "FL",
    "georgia": "GA",
    "hawaii": "HI",
    "idaho": "ID",
    "illinois": "IL",
    "indiana": "IN",
    "iowa": "IA",
    "kansas": "KS",
    "kentucky": "KY",
    "louisiana": "LA",
    "maine": "ME",
    "maryland": "MD",
    "massachusetts": "MA",
    "michigan": "MI",
    "minnesota": "MN",
    "mississippi": "MS",
    "missouri": "MO",
    "montana": "MT",
    "nebraska": "NE",
    "nevada": "NV",
    "new hampshire": "NH",
    "new jersey": "NJ",
    "new mexico": "NM",
    "new york": "NY",
    "north carolina": "NC",
    "north dakota": "ND",
    "ohio": "OH",
    "oklahoma": "OK",
    "oregon": "OR",
    "pennsylvania": "PA",
    "rhode island": "RI",
    "south carolina": "SC",
    "south dakota": "SD",
    "tennessee": "TN",
    "texas": "TX",
    "utah": "UT",
    "vermont": "VT",
    "virginia": "VA",
    "washington": "WA",
    "west virginia": "WV",
    "wisconsin": "WI",
    "wyoming": "WY",
    "puerto rico": "PR",
}
ABBR_STATE = {v: k.title() for k, v in STATE_ABBR.items()}


def _is_missing(value) -> bool:
    if value is None:
        return True
    return bool(isinstance(value, float) and math.isnan(value))


def normalize_name(value) -> str:
    """Lower-case ASCII words only; punctuation and dashes become spaces."""
    if _is_missing(value):
        return ""
    s = unicodedata.normalize("NFKD", str(value)).encode("ascii", "ignore").decode("ascii")
    s = s.lower().replace("&", " and ")
    s = _PUNCT.sub(" ", s)
    return _WS.sub(" ", s).strip()


def tokens(value) -> set[str]:
    return set(normalize_name(value).split())


def strip_generic(value) -> str:
    """Normalised name without data-center words and legal suffixes."""
    return " ".join(t for t in normalize_name(value).split() if t not in GENERIC_WORDS)


def state_to_abbr(value) -> str | None:
    """'Virginia' -> 'VA', 'va' -> 'VA', 'virginia' -> 'VA'; unknown -> None."""
    if _is_missing(value):
        return None
    s = str(value).strip()
    if len(s) == 2 and s.upper() in ABBR_STATE:
        return s.upper()
    return STATE_ABBR.get(normalize_name(s))


# --------------------------------------------------------------------------------------------------
# facility codes (IAD147, ACC3, NVA02I, PDX50/53 ...)
# --------------------------------------------------------------------------------------------------
_CODE = re.compile(r"(?<![A-Za-z0-9])([A-Z]{2,4})([- ]?)(\d{1,3})(?:-?([A-Z]))?(?![A-Za-z0-9])")
_CODE_SLASH = re.compile(r"(?<![A-Za-z0-9])([A-Z]{2,4})(\d{1,3})/(\d{1,3})(?![A-Za-z0-9])")
# letters that denote roads / states when followed by a separator and a number ("TX-18", "US 50")
_ROAD_OR_STATE_PREFIX = {
    "US",
    "SR",
    "CR",
    "FM",
    "RM",
    "RR",
    "HWY",
    "RTE",
    "RT",
    "IH",
    "SH",
    "CO",
    "PR",
} | set(ABBR_STATE)


def _canon_code(letters: str, digits: str, suffix: str | None) -> str:
    return f"{letters}{int(digits)}{suffix or ''}"


def extract_codes(value, strict: bool = True) -> set[str]:
    """Facility codes in a name or ref string, canonicalised (no separator, no leading zeros).

    With ``strict`` (free text) a state/road prefix followed by a separator and a number is ignored
    ("TX-18", "US 50"); ``strict=False`` is for the atlas ``ref`` field where "VA-1" is a facility code.
    """
    if _is_missing(value):
        return set()
    s = str(value)
    out: set[str] = set()
    for m in _CODE_SLASH.finditer(s):
        out.add(_canon_code(m.group(1), m.group(2), None))
        out.add(_canon_code(m.group(1), m.group(3), None))
    for m in _CODE.finditer(s):
        letters, sep, digits, suffix = m.groups()
        if strict and sep and letters in _ROAD_OR_STATE_PREFIX:
            continue
        out.add(_canon_code(letters, digits, suffix))
    return out


# --------------------------------------------------------------------------------------------------
# operators
# --------------------------------------------------------------------------------------------------
UNKNOWN_OPERATOR = {
    "",
    "company not disclosed",
    "not disclosed",
    "undisclosed",
    "unknown",
    "n a",
    "na",
    "tbd",
    "confidential",
    "none",
    "nan",
    "null",
    "various",
    "multiple",
}

# canonical label -> aliases (normalised). ``contains`` aliases may appear as a phrase inside a longer
# string; ``exact`` aliases must equal the whole normalised operator string (after suffix stripping).
OPERATOR_ALIASES: dict[str, dict[str, list[str]]] = {
    "Amazon Web Services": {
        "contains": ["amazon", "aws"],
        "exact": ["vadata", "amazon data services"],
    },
    "Meta": {"contains": ["facebook", "meta platforms"], "exact": ["meta"]},
    "Google": {"contains": ["google"], "exact": []},
    "Microsoft": {"contains": ["microsoft"], "exact": []},
    "Apple": {"contains": ["apple"], "exact": []},
    "Oracle": {"contains": ["oracle"], "exact": []},
    "OpenAI": {"contains": ["openai"], "exact": []},
    "xAI": {"contains": ["spacexai", "x ai", "xai"], "exact": []},
    "Anthropic": {"contains": ["anthropic"], "exact": []},
    "CoreWeave": {"contains": ["coreweave"], "exact": []},
    "Crusoe": {"contains": ["crusoe"], "exact": []},
    "Nebius": {"contains": ["nebius"], "exact": []},
    "Applied Digital": {"contains": ["applied digital"], "exact": []},
    "Digital Realty": {
        "contains": ["digital realty", "dupont fabros", "telx", "interxion"],
        "exact": ["drt", "dlr", "digitalrealty"],
    },
    "QTS": {"contains": ["quality technology services", "qts"], "exact": []},
    "Equinix": {"contains": ["equinix"], "exact": []},
    "CyrusOne": {"contains": ["cyrusone", "cyrus one"], "exact": []},
    "NTT": {"contains": ["ntt", "ragingwire"], "exact": []},
    "CoreSite": {"contains": ["coresite"], "exact": []},
    "Switch": {
        "contains": ["switch data centers", "switch inc", "switch ltd"],
        "exact": ["switch"],
    },
    "STACK Infrastructure": {
        "contains": ["stack infrastructure", "stack infra"],
        "exact": ["stack"],
    },
    "Iron Mountain": {"contains": ["iron mountain"], "exact": []},
    "Sabey Data Centers": {"contains": ["sabey"], "exact": []},
    "Aligned Data Centers": {"contains": ["aligned"], "exact": []},
    "Vantage Data Centers": {"contains": ["vantage"], "exact": []},
    "Compass Datacenters": {"contains": ["compass"], "exact": []},
    "DataBank": {"contains": ["databank", "zcolo"], "exact": []},
    "Cologix": {"contains": ["cologix"], "exact": []},
    "TierPoint": {"contains": ["tierpoint"], "exact": []},
    "Centersquare": {"contains": ["centersquare", "cyxtera", "evoque", "csquare"], "exact": []},
    "EdgeConneX": {"contains": ["edgeconnex", "edge connex"], "exact": []},
    "EdgeCore": {"contains": ["edgecore"], "exact": []},
    "H5 Data Centers": {"contains": ["h5 data"], "exact": ["h5"]},
    "Expedient": {"contains": ["expedient"], "exact": []},
    "Element Critical": {"contains": ["element critical"], "exact": []},
    "365 Data Centers": {"contains": ["365 data"], "exact": ["365"]},
    "Novva Data Centers": {"contains": ["novva"], "exact": []},
    "Prime Data Centers": {"contains": ["prime data"], "exact": ["prime"]},
    "Edged": {"contains": ["edged"], "exact": []},
    "T5 Data Centers": {"contains": ["t5 data"], "exact": ["t5"]},
    "CloudHQ": {"contains": ["cloudhq", "cloud hq"], "exact": []},
    "Skybox Datacenters": {"contains": ["skybox"], "exact": []},
    "Yondr": {"contains": ["yondr"], "exact": []},
    "Stream Data Centers": {"contains": ["stream data"], "exact": ["stream"]},
    "Flexential": {"contains": ["flexential", "peak 10", "viawest"], "exact": []},
    "Lumen": {"contains": ["lumen", "centurylink", "level 3", "level3", "qwest"], "exact": []},
    "Verizon": {"contains": ["verizon", "terremark"], "exact": []},
    "AT&T": {
        "contains": ["at and t", "att "],
        "exact": ["att", "american telephone and telegraph"],
    },
    "Cogent Communications": {"contains": ["cogent"], "exact": []},
    "Zayo": {"contains": ["zayo"], "exact": []},
    "Evocative": {"contains": ["evocative"], "exact": []},
    "1547 Critical Systems Realty": {"contains": ["1547", "fifteenfortyseven"], "exact": []},
    "Netrality Data Centers": {"contains": ["netrality"], "exact": []},
    "Hivelocity": {"contains": ["hivelocity"], "exact": []},
    "Involta / Ark Data Centers": {"contains": ["involta", "ark data"], "exact": []},
    "US Signal": {"contains": ["us signal"], "exact": []},
    "LightEdge": {"contains": ["lightedge"], "exact": []},
    "DartPoints": {"contains": ["dartpoints"], "exact": []},
    "DC BLOX": {"contains": ["dc blox", "dcblox"], "exact": []},
    "PowerHouse Data Centers": {"contains": ["powerhouse", "power house data"], "exact": []},
    "Tract": {"contains": ["tract"], "exact": []},
    "Provident Data Centers": {"contains": ["provident"], "exact": []},
    "Corscale": {"contains": ["corscale"], "exact": []},
    "Quantum Loophole": {"contains": ["quantum loophole"], "exact": []},
    "Serverfarm": {"contains": ["serverfarm"], "exact": []},
    "Rackspace": {"contains": ["rackspace"], "exact": []},
    "Internap": {"contains": ["internap", "inap"], "exact": []},
    "Prologis": {"contains": ["prologis"], "exact": []},
    "IREN": {"contains": ["iren", "iris energy"], "exact": []},
    "Hut 8": {"contains": ["hut 8", "hut8"], "exact": []},
    "Core Scientific": {"contains": ["core scientific"], "exact": []},
    "TeraWulf": {"contains": ["terawulf"], "exact": []},
    "Cipher Mining": {"contains": ["cipher mining", "cipher digital"], "exact": []},  # renamed Cipher Digital in 2026
    "Riot Platforms": {"contains": ["riot"], "exact": []},
    "MARA": {"contains": ["marathon digital", "mara holdings"], "exact": ["mara"]},
    "Bitdeer": {"contains": ["bitdeer"], "exact": []},
    "CleanSpark": {"contains": ["cleanspark"], "exact": []},
    "Galaxy Digital": {"contains": ["galaxy digital"], "exact": []},
    "Yahoo": {"contains": ["yahoo"], "exact": []},
    "IBM": {"contains": ["ibm", "international business machines"], "exact": []},
    "Sandia National Laboratories": {"contains": ["sandia"], "exact": []},
    "National Security Agency": {"contains": ["national security agency"], "exact": ["nsa"]},
}

_SUFFIX_RE = re.compile(
    r"[\s,]+(?:inc|llc|corp|corporation|ltd|l\.?p\.?|plc|co|company)\.?\s*$", re.IGNORECASE
)
_TAG_RE = re.compile(r"#\w+")


def _clean_operator_string(value) -> str:
    s = _TAG_RE.sub("", str(value)).strip()
    s = re.sub(r"\s+", " ", s)
    prev = None
    while prev != s:
        prev = s
        s = _SUFFIX_RE.sub("", s).strip(" ,.;")
    return s


def _match_alias(norm: str) -> str | None:
    if not norm:
        return None
    padded = f" {norm} "
    for canon, spec in OPERATOR_ALIASES.items():
        if norm in spec["exact"]:
            return canon
        for alias in spec["contains"]:
            if f" {alias} " in padded or padded.startswith(f" {alias} "):
                return canon
    # second pass: strip generic words then compare with exact aliases ("stack infrastructure" ->
    # "stack", "stream data centers" -> "stream")
    core = " ".join(
        t
        for t in norm.split()
        if t
        not in GENERIC_WORDS
        | {"infrastructure", "digital", "technologies", "technology", "energy", "holdings", "group"}
    )
    for canon, spec in OPERATOR_ALIASES.items():
        if core and core in spec["exact"]:
            return canon
    return None


def _split_top_level(raw: str, pattern: str) -> list[str]:
    """Split ``raw`` on ``pattern`` only outside parentheses: "X LLC (developer; end user undisclosed)" is one name."""
    pieces, start, depth = [], 0, 0
    for match in re.finditer(rf"[()]|{pattern}", raw):
        token = match.group(0)
        if token == "(":
            depth += 1
        elif token == ")":
            depth = max(depth - 1, 0)
        elif depth == 0:
            pieces.append(raw[start:match.start()])
            start = match.end()
    pieces.append(raw[start:])
    return [p for p in pieces if p.strip()]


_PLACEHOLDER_PART = re.compile(r"\b(undisclosed|unknown|not disclosed|confidential|unnamed|anonymous|fortune \d+)\b", re.I)
_PARENTHETICAL_TEXT = re.compile(r"\([^)]*\)")


def canonical_operator(value) -> str | None:
    """Canonical operator label; None when undisclosed. Joint operators keep ' / ' between parts."""
    if _is_missing(value):
        return None
    raw = _clean_operator_string(value)
    norm = normalize_name(raw)
    if norm in UNKNOWN_OPERATOR:
        return None
    # Joint operators: " / " separates partners wherever it occurs (unchanged rule); ";" does so only outside
    # parentheses ("SoftBank; SB Energy", not "X LLC (developer; end user undisclosed)"); a comma only when every part
    # is a known operator alias, because commas also occur inside single names ("Inc., Ltd").
    slash = " / " in raw
    pieces = [p for p in raw.split(" / ") if p.strip()] if slash else _split_top_level(raw, r"\s*;\s*")
    if len(pieces) == 1 and "," in raw:
        comma = _split_top_level(raw, r",")
        if len(comma) > 1 and all(_match_alias(normalize_name(_clean_operator_string(p))) for p in comma):
            pieces = comma
    if len(pieces) > 1:
        parts = [canonical_operator(p) for p in pieces]
        # A placeholder partner ("Undisclosed developer", "Fortune 100 Company (undisclosed)") names nobody; kept as a
        # part it would make unrelated joint labels share an operator.
        parts = [p for p in parts if p and not _PLACEHOLDER_PART.search(_PARENTHETICAL_TEXT.sub(" ", p))]
        if not slash:
            # ";" / "," lists often mix the operator with project or partner names ("Galaxy Aurora II; Galaxy
            # Digital"). When a known operator is among them it is the operator identity, as before these separators
            # were split; keeping the other names would let the name matcher strip project words from facility names.
            flat = [q for p in parts for q in p.split(" / ")]
            known = [q for q in flat if q in OPERATOR_ALIASES]
            parts = known or parts
        if len(parts) > 1:
            return " / ".join(dict.fromkeys(parts))
        if len(parts) == 1:
            return parts[0]
    canon = _match_alias(norm)
    if canon:
        return canon
    return raw.strip() or None


def known_operator(value) -> str | None:
    """Canonical label of ``value`` restricted to known operators (``OPERATOR_ALIASES``); None when no part is known.

    Tracker "developer" fields also name land developers and project companies ("Taurus DC SPE", "Niagara Falls
    Redevelopment"); used as operators they would conflict with the operator other sources give the same facility.
    """
    label = canonical_operator(value)
    parts = [p for p in (label or "").split(" / ") if p in OPERATOR_ALIASES]
    return " / ".join(parts) or None


# operator classes -------------------------------------------------------------------------------
_AI_CAMPUS = (
    "xai",
    "x.ai",
    "spacexai",
    "openai",
    "stargate",
    "crusoe",
    "coreweave",
    "nebius",
    "applied digital",
    "hyperion",
    "prometheus",
    "fairwater",
    "anthropic",
    "colossus",
    "lambda",
    "core42",
    "fluidstack",
    "polaris forge",
)
_HYPERSCALE = ("amazon", "aws", "google", "microsoft", "meta", "facebook", "apple", "oracle")
_PUBLIC = (
    "national security agency",
    "nsa",
    "nasa",
    "sandia",
    "oak ridge",
    "los alamos",
    "lawrence livermore",
    "lawrence berkeley",
    "argonne",
    "idaho national",
    "national laboratory",
    "university",
    "college",
    "nist",
    "noaa",
    "usda",
    "irs",
    "state of",
    "county of",
    "city of",
    "air force",
    "army",
    "navy",
    "ncar",
    "national center",
    "department of",
    "federal",
    "social security",
    "veterans",
    "fbi",
    "cia",
    "dhs",
    "nih",
    "cdc",
    "school",
    "institute",
    "supercomput",
    "corporation for atmospheric",
    "commonwealth of",
    "government",
)
_CRYPTO = (
    "riot",
    "marathon",
    "mara",
    "ionic digital",
    "mineone",
    "us bitcoin",
    "dynamics mining",
    "newrays",
    "bitcoin",
    "core scientific",
    "cipher mining",
    "bitdeer",
    "terawulf",
    "hut 8",
    "hut8",
    "crypto",
    "mining",
    "bitfarms",
    "cleanspark",
    "iren",
    "iris energy",
    "galaxy digital",
    "greenidge",
    "stronghold digital",
    "bit digital",
    "gryphon",
)
_WHOLESALE = (
    "digital realty",
    "dupont fabros",
    "quality technology",
    "qts",
    "cyrusone",
    "vantage",
    "aligned",
    "stack",
    "cloudhq",
    "edgeconnex",
    "compass",
    "switch",
    "sabey",
    "ntt",
    "ragingwire",
    "t5",
    "stream",
    "prime",
    "iron mountain",
    "yondr",
    "skybox",
    "corscale",
    "novva",
    "tract",
    "quantum loophole",
    "edged",
    "element critical",
    "edgecore",
    "powerhouse",
    "provident",
    "prologis",
    "hyperscale",
    "wholesale",
    "cologix",
)
_RETAIL = (
    "equinix",
    "coresite",
    "flexential",
    "tierpoint",
    "databank",
    "cyxtera",
    "centersquare",
    "csquare",
    "evoque",
    "lumen",
    "centurylink",
    "level 3",
    "h5",
    "expedient",
    "365",
    "dartpoints",
    "1547",
    "netrality",
    "hivelocity",
    "internap",
    "inap",
    "rackspace",
    "us signal",
    "involta",
    "ark data",
    "peak 10",
    "colo",
    "digital fortress",
    "data canopy",
    "opus",
    "datasite",
    "serverfarm",
    "zayo",
    "windstream",
    "cogent",
    "evocative",
    "lightedge",
    "dc blox",
    "verizon",
    "at&t",
    "comcast",
    "cox",
    "sprint",
    "t-mobile",
    "frontier",
    "telx",
    "carrier",
    "hosting",
    "internet exchange",
    "colocation",
)


def _has(text_value: str, keywords: Iterable[str]) -> bool:
    """Short keywords match whole words; longer ones match from the start of a word (a stem such as "supercomput"),
    never inside one ("tract" in "contracting", "stream" in "windstream", "ark data" in "park data")."""
    for k in keywords:
        tail = r"(?![a-z0-9])" if len(k) <= 4 else ""
        if re.search(rf"(?<![a-z0-9]){re.escape(k)}{tail}", text_value):
            return True
    return False


def operator_class(operator, name=None) -> str:
    """hyperscale | ai_campus | wholesale | retail_colo | enterprise | public | crypto | unknown."""
    parts = [str(x) for x in (operator, name) if not _is_missing(x)]
    txt = normalize_name(" ".join(parts))
    if not txt:
        return "unknown"
    if _has(txt, _AI_CAMPUS):
        return "ai_campus"
    if _has(txt, _HYPERSCALE):
        return "hyperscale"
    if _has(txt, _PUBLIC):
        return "public"
    if _has(txt, _CRYPTO):
        return "crypto"
    if _has(txt, _WHOLESALE):
        return "wholesale"
    if _has(txt, _RETAIL):
        return "retail_colo"
    return "enterprise" if not _is_missing(operator) and normalize_name(operator) else "unknown"


# --------------------------------------------------------------------------------------------------
# similarity
# --------------------------------------------------------------------------------------------------
def name_similarity(a, b) -> float:
    """0..1: half token Jaccard, half rapidfuzz token_set_ratio, on names without generic words."""
    sa, sb = strip_generic(a), strip_generic(b)
    if not sa or not sb:
        return 0.0
    ta, tb = set(sa.split()), set(sb.split())
    jacc = len(ta & tb) / len(ta | tb)
    ratio = fuzz.token_set_ratio(sa, sb) / 100.0
    return round(0.5 * jacc + 0.5 * ratio, 4)


def core_tokens(name, operator=None, place_words: Iterable[str] = ()) -> set[str]:
    """Tokens of a name minus generic words, the operator's own words and place words."""
    toks = set(strip_generic(name).split())
    drop = set(STOP_TOKENS) | {normalize_name(w) for w in place_words}
    if not _is_missing(operator):
        drop |= tokens(operator)
        canon = canonical_operator(operator)
        if canon:
            drop |= tokens(canon)
            spec = OPERATOR_ALIASES.get(canon)
            if spec:
                for alias in spec["contains"] + spec["exact"]:
                    drop |= set(alias.split())
    return {t for t in toks if t not in drop}
