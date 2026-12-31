"""Where the project's data and results live, in one place.

Absolute paths, so the code runs from any working directory.
"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

ANNOTATIONS = PROJECT_ROOT / "data" / "annotations"
VALIDATION = PROJECT_ROOT / "data" / "validation"
PROCESSED = PROJECT_ROOT / "data" / "processed"
TABLES = PROJECT_ROOT / "outputs" / "tables"
FIGURES = PROJECT_ROOT / "outputs" / "figures"

# Law text (scripts/fetch_statutes.py)
RAW_STATUTES = PROJECT_ROOT / "data" / "raw" / "statutes"
STATUTES = PROCESSED / "statutes.jsonl"
STATUTE_REFERENCES = PROCESSED / "statute_references.csv"

# Case law (scripts/fetch_caselaw.py)
RAW_CASELAW = PROJECT_ROOT / "data" / "raw" / "case_law"
CASELAW_INDEX = RAW_CASELAW / "index.csv"
XML_DIR = RAW_CASELAW / "xml"
CITATIONS = PROCESSED / "caselaw_citations.csv"

# Study A dataset (scripts/build_study_a.py) and its hand check
STUDY_A = PROCESSED / "study_a"
QUERIES = STUDY_A / "queries.jsonl"
SPLIT = STUDY_A / "split.csv"
HANDCHECK_SAMPLE = VALIDATION / "handcheck_sample.csv"


def judgment_xml(ecli: str) -> Path:
    """Where the downloaded XML of a judgment is kept."""
    return XML_DIR / f"{ecli.replace(':', '_')}.xml"
