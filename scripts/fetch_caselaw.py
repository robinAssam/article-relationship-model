"""Find Dutch civil judgments that cite WGBO articles (rechtspraak.nl open data).

Study A uses real judgments as questions and the articles they cite as the
answers, so this measures how much usable case law exists. Three stages:

    index    Fetch the summary of every published civil-law judgment with text
             (~290k, ~5 minutes) and select medical candidates by keyword.
    fetch    Download the full text of the candidates and extract every
             citation of a Book 6 / Book 7 BW article. Resumable.
    sample   Download a random sample of NON-candidates and check how many
             cite the WGBO anyway: an estimate of what the keyword filter misses.
    report   Print the counts (also run at the end of fetch and sample).

Examples (from the repo root):

    python scripts/fetch_caselaw.py index
    python scripts/fetch_caselaw.py fetch
    python scripts/fetch_caselaw.py sample --n 1000
    python scripts/fetch_caselaw.py report

Judgment texts and the summary index stay in data/raw/case_law/ (git-ignored);
only the derived citation table data/processed/caselaw_citations.csv is meant
to be committed. Source: https://www.rechtspraak.nl/Uitspraken/paginas/open-data.aspx
"""

from __future__ import annotations

import argparse
import csv
import random
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.caselaw import article_key, bw_citations, parse_judgment  # noqa: E402
from src.paths import (  # noqa: E402
    CASELAW_INDEX, CITATIONS, PROJECT_ROOT, RAW_CASELAW, XML_DIR, judgment_xml,
)

SAMPLE_LIST = RAW_CASELAW / "sample.csv"

API = "https://data.rechtspraak.nl/uitspraken"
SUBJECT = "http://psi.rechtspraak.nl/rechtsgebied#civielRecht"
PAUSE = 0.25  # seconds between requests: be polite to the public API


# Checks if an article number is a WGBO article (7:446 to 7:468).
# Used in _write_citations to pick the WGBO articles out of everything a judgment cites.
def is_wgbo(article: str) -> bool:
    """True for 7:446-468, including inserted articles such as 7:458a."""
    m = re.fullmatch(r"7:(\d+)[a-z]?", article)
    return bool(m) and 446 <= int(m.group(1)) <= 468


# Medical vocabulary for the candidate filter (matched in title + summary)
MEDICAL = re.compile(
    r"\b(wgbo|geneeskundige behandeling|behandelingsovereenkomst|hulpverlener|zorgverlener|"
    r"medisch\w*|arts|artsen|huisarts\w*|chirurg\w*|ziekenhuis\w*|kliniek|patiënt\w*|patient\w*|"
    r"tandarts\w*|orthodontist|fysiotherapeut\w*|verloskundig\w*|gynaecolo\w*|anesthesi\w*|"
    r"orthope\w*|psychiater|psycholoog|ggz|verpleeg\w*|operatie\w*|beroepsfout|"
    r"medisch dossier|informed consent|7:4[4-6]\d)\b",
    re.IGNORECASE,
)


# Downloads a URL from the rechtspraak API and retries a few times if the network fails.
# Used in cmd_index for the search pages and in _download for each judgment.
def get(url: str, params: list[tuple[str, str]] | None = None, tries: int = 4) -> bytes:
    if params:
        url += "?" + urllib.parse.urlencode(params)
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "thesis-research-script"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except Exception as e:  # network hiccup: back off and retry
            if attempt == tries - 1:
                raise
            print(f"  retry after error: {e}")
            time.sleep(5 * (attempt + 1))
    raise RuntimeError("unreachable")


# The 'index' command. Pages through all civil judgments, marks the medical ones with the
# MEDICAL keywords and saves everything to index.csv. Called from main.
def cmd_index(args) -> None:
    RAW_CASELAW.mkdir(parents=True, exist_ok=True)
    rows, offset, total = [], 0, None
    ns = {"a": "http://www.w3.org/2005/Atom"}
    while total is None or offset < total:
        body = get(f"{API}/zoeken", [
            ("type", "Uitspraak"), ("return", "DOC"), ("subject", SUBJECT),
            ("date", args.date_from), ("date", args.date_to),
            ("max", "1000"), ("from", str(offset)),
        ])
        if total is None:
            total = int(re.search(rb"Aantal gevonden ECLI's: (\d+)", body).group(1))
            print(f"{total} civil judgments with text, {args.date_from} to {args.date_to}")
        feed = ET.fromstring(body.lstrip(b"\xef\xbb\xbf"))
        entries = feed.findall("a:entry", ns)
        if not entries:
            break
        for e in entries:
            title = e.findtext("a:title", "", ns)
            summary = e.findtext("a:summary", "", ns)
            # Title: "ECLI, court name (may contain commas), dd-mm-yyyy, case number"
            date = re.search(r"\b(\d{2}-\d{2}-\d{4})\b", title)
            court = title.split(",", 1)[1][: date.start() - len(title.split(",", 1)[0]) - 1] if date else ""
            rows.append({
                "ecli": e.findtext("a:id", "", ns),
                "court": court.strip(" ,"),
                "date": date.group(1) if date else "",
                "candidate": int(bool(MEDICAL.search(title + " " + summary))),
                "summary": " ".join(summary.split()),
            })
        offset += len(entries)
        print(f"  {offset}/{total}", end="\r")
        time.sleep(PAUSE)
    with CASELAW_INDEX.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    n_cand = sum(r["candidate"] for r in rows)
    print(f"\n{len(rows)} summaries -> {CASELAW_INDEX.relative_to(PROJECT_ROOT)}; "
          f"{n_cand} medical candidates ({100 * n_cand / len(rows):.1f}%)")


# Reads index.csv back in as a list of rows.
# Used in _write_citations, cmd_fetch and cmd_sample.
def _read_index() -> list[dict]:
    with CASELAW_INDEX.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


# Downloads the full XML of each judgment into XML_DIR, skipping ones already there.
# Used in cmd_fetch and cmd_sample.
def _download(eclis: list[str], label: str) -> None:
    XML_DIR.mkdir(parents=True, exist_ok=True)
    todo = [e for e in eclis if not judgment_xml(e).exists()]
    print(f"{label}: {len(eclis)} judgments, {len(eclis) - len(todo)} already downloaded")
    for i, ecli in enumerate(todo, 1):
        body = get(f"{API}/content", [("id", ecli)])
        judgment_xml(ecli).write_bytes(body)
        print(f"  {i}/{len(todo)}", end="\r")
        time.sleep(PAUSE)
    print()


# Goes through every downloaded judgment, finds the Book 6/7 articles it cites and writes
# caselaw_citations.csv. Used in cmd_fetch, cmd_sample and cmd_report.
def _write_citations() -> None:
    index = {r["ecli"]: r for r in _read_index()}
    sampled = set()
    if SAMPLE_LIST.exists():
        with SAMPLE_LIST.open(encoding="utf-8") as f:
            sampled = {r["ecli"] for r in csv.DictReader(f)}
    rows = []
    for path in sorted(XML_DIR.glob("*.xml")):
        ecli = path.stem.replace("_", ":")
        meta = index.get(ecli, {})
        judgment = parse_judgment(path.read_bytes())
        text = judgment["text"]
        cited = bw_citations(text)
        wgbo = sorted((a for a in cited if is_wgbo(a)), key=article_key)
        rows.append({
            "ecli": ecli, "year": ecli.split(":")[3], "date": meta.get("date", ""),
            "court": meta.get("court", ""),
            "procedure": judgment["procedure"],
            "set": "sample" if ecli in sampled else "candidate",
            "mentions_wgbo": int(bool(re.search(r"\bWGBO\b", text))),
            "n_wgbo_articles": len(wgbo),
            "wgbo_articles": " ".join(wgbo),
            "book6_7_articles": " ".join(sorted(cited)),
        })
    CITATIONS.parent.mkdir(parents=True, exist_ok=True)
    with CITATIONS.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


# The 'fetch' command. Downloads the medical candidates, rebuilds the citation table and
# prints the report. Called from main.
def cmd_fetch(args) -> None:
    cands = [r["ecli"] for r in _read_index() if r["candidate"] == "1"]
    if args.limit:
        cands = cands[: args.limit]
    _download(cands, "Candidates")
    _write_citations()
    cmd_report(args)


# The 'sample' command. Downloads a random set of non-candidates to see how many WGBO
# judgments the keyword filter misses. Called from main.
def cmd_sample(args) -> None:
    rest = [r["ecli"] for r in _read_index() if r["candidate"] == "0"]
    random.Random(args.seed).shuffle(rest)
    sample = rest[: args.n]
    with SAMPLE_LIST.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ecli"])
        w.writerows([e] for e in sample)
    _download(sample, f"Random non-candidates (seed {args.seed})")
    _write_citations()
    cmd_report(args)


# The 'report' command. Prints the counts (candidates, WGBO hits, estimate of misses).
# Called from main and at the end of cmd_fetch and cmd_sample.
def cmd_report(args) -> None:
    import pandas as pd

    if XML_DIR.exists() and any(XML_DIR.glob("*.xml")):
        _write_citations()  # rebuild from the downloaded judgments

    idx = pd.read_csv(CASELAW_INDEX)
    n_all, n_cand = len(idx), int(idx["candidate"].sum())
    print(f"\nIndex: {n_all} civil judgments with text, {n_cand} medical candidates")
    if not CITATIONS.exists():
        return
    c = pd.read_csv(CITATIONS, dtype=str).fillna("")
    c["n_wgbo_articles"] = c["n_wgbo_articles"].astype(int)
    cand = c[c["set"] == "candidate"]
    hits = cand[cand["n_wgbo_articles"] > 0]
    print(f"Candidates downloaded: {len(cand)}/{n_cand}")
    print(f"  cite at least one WGBO article: {len(hits)}  (mention 'WGBO': {int(cand['mentions_wgbo'].astype(int).sum())})")
    if len(hits):
        counts = pd.Series(" ".join(hits["wgbo_articles"]).split()).value_counts()
        print("  most cited WGBO articles: " + ", ".join(f"{a} ({n})" for a, n in counts.head(10).items()))
        years = hits["year"].value_counts().sort_index()
        print("  per year: " + ", ".join(f"{y}: {n}" for y, n in years.items()))
        print("  cite 2+ WGBO articles: " + str(int((hits["n_wgbo_articles"] >= 2).sum())))
    samp = c[c["set"] == "sample"]
    if len(samp):
        s_hits = int((samp["n_wgbo_articles"] > 0).sum())
        est = s_hits / len(samp) * (n_all - n_cand)
        print(f"Random non-candidates checked: {len(samp)}; cite WGBO: {s_hits} "
              f"-> roughly {est:.0f} WGBO judgments missed by the keyword filter")


# Reads the command line and runs the matching cmd_ function.
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    pi = sub.add_parser("index")
    pi.add_argument("--date-from", default="2000-01-01")
    pi.add_argument("--date-to", default="2026-12-31")
    pf = sub.add_parser("fetch")
    pf.add_argument("--limit", type=int, default=0, help="only the first N candidates")
    ps = sub.add_parser("sample")
    ps.add_argument("--n", type=int, default=1000)
    ps.add_argument("--seed", type=int, default=42)
    sub.add_parser("report", help="rebuild the citation table from downloaded judgments and print counts")
    args = p.parse_args()
    {"index": cmd_index, "fetch": cmd_fetch, "sample": cmd_sample, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
