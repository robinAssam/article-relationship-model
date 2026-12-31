"""Build the study A dataset: real judgments as retrieval questions.

Each item is one judgment that cites a WGBO article:

    question   the facts section, with every article reference masked
    answer     the corpus articles (data/processed/statutes.jsonl) the
               judgment cites anywhere in its text

Judgments without a recognisable facts section, or with a very short one
(often just "the facts are as established by the court below"), are left out.

The split into dev (for tuning) and test (touched once, at the end) is made
per group: judgments linked on rechtspraak.nl (first instance and appeal,
interim and final judgment) or with identical facts stay on the same side,
so the same facts never appear in both. The split is frozen: assignments
already in split.csv are kept on re-runs; new groups are assigned by a hash
of their ECLIs, so the outcome does not depend on processing order.

Writes:
    data/processed/study_a/queries.jsonl       full items incl. text (git-ignored)
    data/processed/study_a/split.csv           ids, split, answers (committed)
    outputs/tables/study_a_dataset_summary.json

Run after scripts/fetch_caselaw.py fetch and scripts/fetch_statutes.py:

    python scripts/build_study_a.py
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.caselaw import mask_citations, parse_judgment  # noqa: E402
from src.data.statutes import load_statutes  # noqa: E402
from src.data.study_a import (  # noqa: E402
    MIN_WORDS, case_groups, judgment_question, load_split, wgbo_judgments,
)
from src.paths import PROJECT_ROOT, QUERIES, SPLIT, STUDY_A, TABLES, judgment_xml  # noqa: E402

SUMMARY = TABLES / "study_a_dataset_summary.json"

DEV_FRACTION = 0.3


def _hash_split(group: str) -> str:
    h = int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "dev" if h < DEV_FRACTION else "test"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--min-words", type=int, default=MIN_WORDS)
    args = p.parse_args()

    corpus = {a["article_id"] for a in load_statutes()}
    eclis = wgbo_judgments()["ecli"].tolist()

    items, dropped = [], Counter()
    for ecli in eclis:
        j = parse_judgment(judgment_xml(ecli).read_bytes())
        q = judgment_question(j, corpus, args.min_words)
        if q["dropped"]:
            dropped[q["dropped"]] += 1
            continue
        summary, _ = mask_citations(j["summary"])
        items.append({
            "ecli": ecli, "date": j["date"], "court": j["court"], "procedure": j["procedure"],
            "related": j["related"], "facts_method": j["facts_method"],
            "n_words": len(q["question"].split()), "n_masked": q["n_masked"],
            "answers": q["answers"], "question": q["question"], "summary": summary,
        })

    # One group per case; judgments with identical facts also belong together
    first_with: dict[str, str] = {}
    for it in items:
        first_with.setdefault(it["question"], it["ecli"])
    group_of = case_groups({it["ecli"]: [*it["related"], first_with[it["question"]]]
                            for it in items})
    frozen = load_split()
    group_split: dict[str, str] = {}
    for it in items:  # a group keeps the split any of its members already had
        if it["ecli"] in frozen:
            group_split.setdefault(group_of[it["ecli"]], frozen[it["ecli"]])
    for it in items:
        g = group_of[it["ecli"]]
        it["group"] = g
        it["split"] = group_split.setdefault(g, _hash_split(g))
        if it["ecli"] in frozen and frozen[it["ecli"]] != it["split"]:
            print(f"warning: {it['ecli']} moved from {frozen[it['ecli']]} to {it['split']} "
                  "(it joined a group on the other side)")

    STUDY_A.mkdir(parents=True, exist_ok=True)
    with QUERIES.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    fields = ["ecli", "split", "group", "date", "court", "procedure", "facts_method",
              "n_words", "n_masked", "answers"]
    with SPLIT.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for it in items:
            w.writerow({**it, "answers": " ".join(it["answers"])})

    # Aggregate statistics only: the test items themselves are not printed
    per_split = Counter(it["split"] for it in items)
    answer_counts = Counter(a for it in items for a in it["answers"])
    words = sorted(it["n_words"] for it in items)
    summary = {
        "judgments_citing_wgbo": len(eclis),
        "items": len(items),
        "dropped": dict(dropped),
        "facts_found_by": dict(Counter(it["facts_method"] for it in items)),
        "split": dict(per_split),
        "groups": len({it["group"] for it in items}),
        "question_words": {"min": words[0], "median": words[len(words) // 2], "max": words[-1]},
        "questions_with_masked_references": sum(it["n_masked"] > 0 for it in items),
        "answers_per_item": dict(sorted(Counter(len(it["answers"]) for it in items).items())),
        "articles_used_as_answer": len(answer_counts),
        "corpus_articles": len(corpus),
        "most_frequent_answers": dict(answer_counts.most_common(15)),
        "min_words": args.min_words,
        "dev_fraction": DEV_FRACTION,
    }
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"{len(eclis)} judgments citing the WGBO -> {len(items)} items "
          f"({per_split['dev']} dev, {per_split['test']} test, {summary['groups']} groups)")
    for reason, n in dropped.most_common():
        print(f"  dropped: {n} {reason}")
    print(f"  facts found by: {summary['facts_found_by']}")
    print(f"  question length (words): {summary['question_words']}")
    print(f"  questions where references were masked: "
          f"{summary['questions_with_masked_references']}")
    print(f"  answers per item: {summary['answers_per_item']}")
    print(f"  {len(answer_counts)} of {len(corpus)} corpus articles occur as an answer")
    print(f"-> {QUERIES.relative_to(PROJECT_ROOT)}, "
          f"{SPLIT.relative_to(PROJECT_ROOT)}, {SUMMARY.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
