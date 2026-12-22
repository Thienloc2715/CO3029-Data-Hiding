"""Data cleaning, HTML unescaping, DOI normalization, and proceedings detection."""

from __future__ import annotations

import ast
import html
import re
from typing import Dict, List

BOGUS_DOIS = {
    "https://ceur-ws.org/vol-3799/abstract2gde24.pdf",
}

_PROCEEDINGS_PATTERNS = [
    r"^(?:joint\s+|workshop\s+)?proceedings\b",
    r"^technical\s+communications\s+of\b",
    r"\bfront\s+matter\b",
    r"\btable\s+of\s+contents\b",
    r":\s*proceedings\s+of\b",
    r"\bworkshop\s+proceedings\s+co-located\b",
    r"\blics\s+\d{4}\s+foreword\b",
    r"\b\d+(?:st|nd|rd|th)\s+(?:annual\s+)?(?:acm/ieee\s+|ieee\s+)?(?:international\s+)?(?:conference|symposium|workshop)\s+on\b",
    r"-\s*\d+(?:st|nd|rd|th)\s+international\s+(?:conference|workshop)\b",
    r"\b(?:fmbc|nsv|synt|hcvs|fomlas)@cav\s+\d{4}\b",
    r"\b\d+(?:st|nd|rd|th)\s+(?:ieee\s+)?connected\s+and\s+automated\s+vehicles\s+symposium\b",
]
_PROCEEDINGS_RE = re.compile("|".join(_PROCEEDINGS_PATTERNS), re.IGNORECASE)
_DOI_RE = re.compile(r"(10\.\d{4,9}/\S+)", re.IGNORECASE)
_S2_RE = re.compile(r"semanticscholar\.org/paper/([0-9a-f]{40})", re.IGNORECASE)


def clean_title(text: str) -> str:
    """Decode HTML entities, collapse whitespace, and trim trailing punctuation/spaces."""
    if not text:
        return ""
    s = html.unescape(str(text))
    s = re.sub(r"\s+", " ", s).strip()
    return s.rstrip(".").strip()


def parse_authors(authors_str: str, authors_list_str: str = "") -> List[str]:
    """Parse author names uniformly across train.csv and Test_fixed.csv."""
    names: List[str] = []
    if authors_list_str and str(authors_list_str).strip() not in ("", "[]"):
        try:
            parsed = ast.literal_eval(str(authors_list_str))
            if isinstance(parsed, list):
                names = [str(x) for x in parsed]
        except (ValueError, SyntaxError):
            names = []

    if not names and authors_str and str(authors_str).strip():
        names = [part for part in str(authors_str).split(",")]

    cleaned: List[str] = []
    for name in names:
        n = re.sub(r"\s+", " ", html.unescape(name)).strip()
        if n:
            cleaned.append(n)
    return cleaned


def is_proceedings_frontmatter(title: str) -> bool:
    """Detect conference proceedings volumes, front matter, and forewords (100% Label=1)."""
    t = clean_title(title)
    if not t:
        return False
    return bool(_PROCEEDINGS_RE.search(t))


def extract_doi_info(doi: str) -> Dict[str, str]:
    """Normalize DOI / Semantic Scholar URLs and neutralize known bogus shared DOIs."""
    raw = (doi or "").strip()
    low = raw.lower()

    if not raw:
        return {"doi_type": "empty", "clean_doi": "", "s2_paper_id": "", "doi_prefix": "empty"}
    if low in BOGUS_DOIS:
        return {"doi_type": "bogus", "clean_doi": "", "s2_paper_id": "", "doi_prefix": "bogus"}

    s2_m = _S2_RE.search(low)
    if s2_m:
        return {
            "doi_type": "s2_url",
            "clean_doi": "",
            "s2_paper_id": s2_m.group(1),
            "doi_prefix": "s2",
        }

    doi_m = _DOI_RE.search(raw)
    if doi_m:
        clean_doi = doi_m.group(1).rstrip(".,;)")
        prefix = clean_doi.split("/")[0].lower()
        return {
            "doi_type": "doi",
            "clean_doi": clean_doi.lower(),
            "s2_paper_id": "",
            "doi_prefix": f"doi:{prefix}",
        }

    if "ceur-ws.org" in low:
        return {"doi_type": "ceur_url", "clean_doi": "", "s2_paper_id": "", "doi_prefix": "ceur"}

    return {"doi_type": "other", "clean_doi": "", "s2_paper_id": "", "doi_prefix": "other"}
