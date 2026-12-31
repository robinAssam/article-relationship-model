"""The rules of the study A dataset, shared by every script and page that uses it.

    wgbo_judgments()        the judgments the dataset is built from
    judgment_question(...)  one judgment as question + answers, or why it is dropped
    case_groups(...)        which judgments belong to the same case
    load_split()            the frozen dev/test assignment
    training_citations(...) the articles cited by judgments that are never test questions

scripts/build_study_a.py builds the dataset. handcheck.py shows it to the
annotators and scripts/run_baselines.py evaluates on it, so all of them must
apply the same rules.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data.caselaw import article_key, bw_citations, mask_citations
from src.paths import CITATIONS, SPLIT

MIN_WORDS = 80  # shorter facts sections often only refer to the court below


def wgbo_judgments(path: Path | str = CITATIONS) -> pd.DataFrame:
    """Rows of the citation table for candidates citing at least one WGBO article."""
    cited = pd.read_csv(path)
    return cited[(cited["set"] == "candidate") & (cited["n_wgbo_articles"] > 0)]


def judgment_question(judgment: dict, corpus: set[str], min_words: int = MIN_WORDS) -> dict:
    """Turn a parsed judgment (see parse_judgment) into a retrieval question.

    Returns ``answers`` (corpus articles cited anywhere, in legal order),
    ``question`` (the facts with article references masked), ``n_masked``, and
    ``dropped``: why the judgment is left out of the dataset, or None.
    """
    facts = judgment["facts"]
    question, n_masked = mask_citations(facts) if facts else ("", 0)
    dropped = None
    if not facts:
        dropped = "no facts section found"
    elif len(question.split()) < min_words:
        dropped = f"facts shorter than {min_words} words"
    elif bw_citations(question) & corpus:
        dropped = "article reference left after masking"
    return {
        "answers": sorted(bw_citations(judgment["text"]) & corpus, key=article_key),
        "question": question, "n_masked": n_masked, "dropped": dropped,
    }


def case_groups(related: dict[str, list[str]]) -> dict[str, str]:
    """ECLI -> group id (the smallest ECLI in the group), by union-find.

    ``related`` lists the linked judgments of each judgment, such as first
    instance and appeal. Links to judgments that are not a key are ignored.
    """
    parent = {e: e for e in related}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for e, links in related.items():
        for other in links:
            if other in parent:
                a, b = find(e), find(other)
                parent[max(a, b)] = min(a, b)
    return {e: find(e) for e in parent}


def load_split(path: Path | str = SPLIT) -> dict[str, str]:
    """ECLI -> "dev" or "test"; empty if the dataset has not been built yet."""
    if not Path(path).exists():
        return {}
    return dict(pd.read_csv(path, usecols=["ecli", "split"]).itertuples(index=False))


def training_citations(corpus: set[str]) -> dict[str, set[str]]:
    """ECLI -> corpus articles it cites, for judgments that are never test questions.

    These are the dev judgments and the ones the build dropped. Anything
    learned from citations may only be counted over these.
    """
    split = load_split()
    cited = wgbo_judgments()
    return {ecli: set(articles.split()) & corpus
            for ecli, articles in zip(cited["ecli"], cited["book6_7_articles"].fillna(""))
            if split.get(ecli) != "test"}
