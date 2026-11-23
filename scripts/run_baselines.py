"""Run the study A baselines (no atoms) on the judgment questions.

Systems:
    random       articles in random order: the floor every system must beat
    bm25         keyword search over the article text
    dense        embedding search (default BAAI/bge-m3, which reads up to
                 8,192 tokens, so most facts sections fit whole)
    hybrid       BM25 + dense: sum of standardised scores (z-score fusion)
    hybrid_rrf   BM25 + dense: reciprocal rank fusion (k = 60)
    graph_cite   hybrid_rrf, then scores spread along citations between articles
    graph_tree   hybrid_rrf, then scores spread within sections of the legal tree
    graph_both   hybrid_rrf, then both
    popular      articles ordered by how often judges cite them, ignoring the
                 question: the bar for anything learned from citations
    hybrid_popular  hybrid_rrf plus that popularity
    graph_cocite hybrid_rrf, then scores spread between articles that judges
                 cite together
    graph_cocite_tree  hybrid_rrf, then co-citation and section spreading

Popularity and co-citation links are counted over the judgments citing the
WGBO that are never test questions (dev and dropped). For each question,
every judgment of its own case (first instance, appeal) is left out, so no
question sees the articles of its own judgment. Relations of the dropped judgments are read
from the downloaded judgments in data/raw/case_law/xml/.

The spreading strengths (--beta-*) default to the values chosen on the dev
split by nDCG@10; --sweep re-evaluates a grid of them.

Runs on the dev split by default. The test split is for the final run only,
once every system and setting is fixed, so it needs --final.

Every run writes, under outputs/tables/:

    baselines_<split>_summary.json     configuration + mean metrics per system
    baselines_<split>_per_query.csv    one row per question and system, for
                                       error analysis and paired tests
    baselines_<split>_answer_ranks.csv the rank each correct article got, per
                                       question and system
    graph_sweep_<split>.csv           with --sweep: one row per beta setting

Dense embeddings are cached in data/processed/study_a/cache/ (git-ignored).

Examples (from the repo root):

    python scripts/run_baselines.py
    python scripts/run_baselines.py --systems random bm25
    python scripts/run_baselines.py --sweep
    python scripts/run_baselines.py --split test --final
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.data.caselaw import parse_judgment  # noqa: E402
from src.graph.propagation import (  # noqa: E402
    citation_adjacency, cocitation_counts, minmax, spread, tree_adjacency,
)
from src.similarity.retrieval import (  # noqa: E402
    answer_ranks, article_documents, bm25_scores, dense_scores, evaluate, random_scores,
    rrf_fusion, zscore_fusion,
)

QUERIES = PROJECT_ROOT / "data" / "processed" / "study_a" / "queries.jsonl"
STATUTES = PROJECT_ROOT / "data" / "processed" / "statutes.jsonl"
CITATIONS = PROJECT_ROOT / "data" / "processed" / "caselaw_citations.csv"
SPLIT = PROJECT_ROOT / "data" / "processed" / "study_a" / "split.csv"
XML_DIR = PROJECT_ROOT / "data" / "raw" / "case_law" / "xml"
CACHE = PROJECT_ROOT / "data" / "processed" / "study_a" / "cache"
OUT_DIR = PROJECT_ROOT / "outputs" / "tables"

SYSTEMS = ["random", "popular", "bm25", "dense", "hybrid", "hybrid_rrf", "hybrid_popular",
           "graph_cite", "graph_tree", "graph_both", "graph_cocite", "graph_cocite_tree"]
SWEEP_BETAS = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--final", action="store_true",
                   help="required for --split test: confirms this is the final run")
    p.add_argument("--systems", nargs="+", default=SYSTEMS, choices=SYSTEMS)
    p.add_argument("--model", default="BAAI/bge-m3", help="sentence-transformer for dense")
    p.add_argument("--max-length", type=int, default=8192,
                   help="tokens the dense model reads; longer texts are truncated")
    p.add_argument("--random-draws", type=int, default=100,
                   help="random orders averaged for the random baseline")
    p.add_argument("--beta-cite", type=float, default=0.25,
                   help="spreading strength along citations, graph_cite (chosen on dev)")
    p.add_argument("--beta-tree", type=float, default=1.0,
                   help="spreading strength within sections, graph_tree (chosen on dev)")
    p.add_argument("--beta-both", type=float, nargs=2, default=[0.1, 1.0],
                   metavar=("CITE", "TREE"), help="both strengths for graph_both (chosen on dev)")
    p.add_argument("--beta-popular", type=float, default=4.0,
                   help="weight of popularity in hybrid_popular (chosen on dev)")
    p.add_argument("--beta-cocite", type=float, default=1.0,
                   help="spreading strength along co-citations, graph_cocite (chosen on dev)")
    p.add_argument("--beta-cocite-tree", type=float, nargs=2, default=[1.0, 1.0],
                   metavar=("COCITE", "TREE"),
                   help="both strengths for graph_cocite_tree (chosen on dev)")
    p.add_argument("--sweep", action="store_true",
                   help="also evaluate a grid of spreading strengths -> graph_sweep_<split>.csv")
    return p.parse_args()


def _dense(questions: list[str], docs: list[str], args) -> np.ndarray:
    """Dense scores, cached per model, length limit and input texts."""
    key = hashlib.sha256(json.dumps([args.model, args.max_length, questions, docs]).encode())
    path = CACHE / f"dense_{args.model.replace('/', '_')}_{key.hexdigest()[:12]}.npy"
    if path.exists():
        print(f"dense: cached scores {path.name}")
        return np.load(path)
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(args.model, device="cpu")
    model.max_seq_length = args.max_length
    scores = dense_scores(questions, docs, model)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(path, scores)
    return scores


def _case_groups(related: dict[str, list[str]]) -> dict[str, str]:
    """ECLI -> one ECLI per case: judgments linked as first instance and appeal."""
    parent = {e: e for e in related}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for e, rels in related.items():
        for r in rels:
            if r in parent:
                a, b = find(e), find(r)
                parent[max(a, b)] = min(a, b)
    return {e: find(e) for e in parent}


def _citation_counts(items: list[dict], all_items: list[dict],
                     ids: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Per question: how often judges cite each article (questions x articles)
    and each pair of articles together (questions x articles x articles)."""
    corpus = set(ids)
    cited = pd.read_csv(CITATIONS)
    cited = cited[(cited["set"] == "candidate") & (cited["n_wgbo_articles"] > 0)]
    articles = {e: set(str(a).split()) & corpus
                for e, a in zip(cited["ecli"], cited["book6_7_articles"].fillna(""))}
    split = pd.read_csv(SPLIT).set_index("ecli")["split"].to_dict()

    related = {it["ecli"]: it["related"] for it in all_items}
    for e in articles:
        if e not in related:  # dropped judgments are not in queries.jsonl
            raw = (XML_DIR / f"{e.replace(':', '_')}.xml").read_bytes()
            related[e] = parse_judgment(raw)["related"]
    group = _case_groups(related)

    sources = [e for e in articles if split.get(e) != "test"]
    idx = {a: i for i, a in enumerate(ids)}

    def counts(sets: list[set[str]]) -> tuple[np.ndarray, np.ndarray]:
        freq = np.zeros(len(ids))
        for arts in sets:
            freq[[idx[a] for a in arts]] += 1
        return freq, cocitation_counts(ids, sets)

    freq, pairs = counts([articles[e] for e in sources])
    by_group: dict[str, list[set[str]]] = {}
    for e in sources:
        by_group.setdefault(group[e], []).append(articles[e])
    own = {g: counts(sets) for g, sets in by_group.items()}
    empty = (np.zeros_like(freq), np.zeros_like(pairs))
    own_of = [own.get(group[it["ecli"]], empty) for it in items]
    return (np.stack([freq - f for f, _ in own_of]),
            np.stack([pairs - c for _, c in own_of]))


def main() -> None:
    args = parse_args()
    if args.split == "test" and not args.final:
        sys.exit("The test split is for the final run only. Add --final if that is now.")

    all_items = [json.loads(line) for line in QUERIES.open(encoding="utf-8")]
    items = [it for it in all_items if it["split"] == args.split]
    questions = [it["question"] for it in items]
    answers = [it["answers"] for it in items]
    ids, docs = article_documents(STATUTES)
    print(f"{len(items)} {args.split} questions, {len(ids)} articles")

    computed: dict[str, np.ndarray] = {}
    cite, tree = citation_adjacency(ids), tree_adjacency(ids, STATUTES)
    popularity, cocite = _citation_counts(items, all_items, ids)

    def scores_of(system: str) -> np.ndarray:
        if system not in computed:
            if system == "popular":
                tiebreak = np.random.default_rng(0).random(popularity.shape) * 1e-6
                computed[system] = popularity + tiebreak
            elif system == "bm25":
                computed[system] = bm25_scores(questions, docs)
            elif system == "dense":
                computed[system] = _dense(questions, docs, args)
            elif system == "hybrid":
                computed[system] = zscore_fusion(scores_of("bm25"), scores_of("dense"))
            elif system == "hybrid_rrf":
                computed[system] = rrf_fusion(scores_of("bm25"), scores_of("dense"))
            elif system == "hybrid_popular":
                computed[system] = (minmax(scores_of("hybrid_rrf"))
                                    + args.beta_popular * minmax(popularity))
            elif system == "graph_cite":
                computed[system] = spread(scores_of("hybrid_rrf"), (cite, args.beta_cite))
            elif system == "graph_tree":
                computed[system] = spread(scores_of("hybrid_rrf"), (tree, args.beta_tree))
            elif system == "graph_both":
                bc, bt = args.beta_both
                computed[system] = spread(scores_of("hybrid_rrf"), (cite, bc), (tree, bt))
            elif system == "graph_cocite":
                computed[system] = spread(scores_of("hybrid_rrf"), (cocite, args.beta_cocite))
            elif system == "graph_cocite_tree":
                bco, bt = args.beta_cocite_tree
                computed[system] = spread(scores_of("hybrid_rrf"), (cocite, bco), (tree, bt))
        return computed[system]

    summaries, per_query, per_answer = {}, [], []
    for system in args.systems:
        if system == "random":
            runs = [evaluate(random_scores(len(items), len(ids), seed=s), ids, answers)
                    for s in range(args.random_draws)]
            pq = sum(r[0] for r in runs) / len(runs)
            summary = {k: round(float(np.mean([r[1][k] for r in runs])), 4) for k in runs[0][1]}
            ranks = [[(len(ids) + 1) / 2] * len(a) for a in answers]  # expected rank
        else:
            pq, summary = evaluate(scores_of(system), ids, answers)
            ranks = answer_ranks(scores_of(system), ids, answers)
        for it, ans, rk in zip(items, answers, ranks):
            per_answer += [{"system": system, "ecli": it["ecli"], "article": a, "rank": r}
                           for a, r in zip(ans, rk)]
        summaries[system] = summary
        pq.insert(0, "system", system)
        pq.insert(1, "ecli", [it["ecli"] for it in items])
        pq.insert(2, "n_answers", [len(a) for a in answers])
        per_query.append(pq)
        print(f"{system:>10}: " + "  ".join(f"{k} {v:.3f}" for k, v in summary.items()))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.sweep:
        rows = []
        grid = ([("cite", b, 0.0, 0.0) for b in SWEEP_BETAS]
                + [("tree", 0.0, b, 0.0) for b in SWEEP_BETAS]
                + [("both", bc, bt, 0.0) for bc in (0.1, 0.25) for bt in (0.5, 1.0, 2.0)]
                + [("cocite", 0.0, 0.0, b) for b in SWEEP_BETAS]
                + [("cocite_tree", 0.0, bt, bco) for bco in (0.5, 1.0, 2.0)
                   for bt in (0.5, 1.0, 2.0)])
        for links, bc, bt, bco in grid:
            fused = spread(scores_of("hybrid_rrf"), (cite, bc), (tree, bt), (cocite, bco))
            rows.append({"links": links, "beta_cite": bc, "beta_tree": bt, "beta_cocite": bco,
                         **evaluate(fused, ids, answers)[1]})
        for b in SWEEP_BETAS:
            fused = minmax(scores_of("hybrid_rrf")) + b * minmax(popularity)
            rows.append({"links": "popular", "beta_popular": b,
                         **evaluate(fused, ids, answers)[1]})
        sweep = pd.DataFrame(rows).fillna(0.0)
        sweep.to_csv(OUT_DIR / f"graph_sweep_{args.split}.csv", index=False)
        best = sweep.loc[sweep.groupby("links")["ndcg@10"].idxmax()]
        print("best spreading strength per link type (by nDCG@10):")
        print(best[["links", "beta_cite", "beta_tree", "beta_cocite", "beta_popular", "mrr",
                    "recall@10", "ndcg@10"]]
              .to_string(index=False))

    stem = OUT_DIR / f"baselines_{args.split}"
    pd.concat(per_query).to_csv(f"{stem}_per_query.csv", index=False)
    pd.DataFrame(per_answer).to_csv(f"{stem}_answer_ranks.csv", index=False)
    config = {k: v for k, v in vars(args).items() if k not in ("final", "sweep")}
    Path(f"{stem}_summary.json").write_text(json.dumps({
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "config": config, "n_questions": len(items), "n_articles": len(ids),
        "results": summaries,
    }, indent=2), encoding="utf-8")
    print(f"-> {Path(f'{stem}_summary.json').relative_to(PROJECT_ROOT)}, "
          f"{Path(f'{stem}_per_query.csv').relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
