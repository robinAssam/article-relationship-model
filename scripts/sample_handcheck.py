"""Draw the judgments for the hand check of the study A dataset.

The hand check asks, for a random sample of the judgments citing the WGBO
(caselaw_citations.csv, before any are dropped):

    - does the script find the facts section, and is it the right text?
    - is each article counted as an answer applied in substance, or only
      cited in passing or for procedure?

The sample comes from the dev split and from the judgments the build
dropped, never from the test split: reading test questions and answers
would make the final test run less independent. The two groups are drawn
separately (default 35 dev, 15 dropped), because dropped judgments
outnumber dev ones and the answer check needs enough dataset items; the
dropped ones show whether "no facts section found" is usually right.

The sample is drawn once with a fixed seed and written to
data/validation/handcheck_sample.csv (committed), so every annotator checks
the same judgments in the same order. Re-running refuses to overwrite it
unless --force is given. The checking itself happens in handcheck.py:

    python scripts/sample_handcheck.py
    streamlit run handcheck.py
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.study_a import load_split, wgbo_judgments  # noqa: E402
from src.paths import HANDCHECK_SAMPLE, PROJECT_ROOT  # noqa: E402

SEED = 20261021


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--n-dev", type=int, default=35, help="judgments from the dev split")
    p.add_argument("--n-dropped", type=int, default=15, help="judgments the build dropped")
    p.add_argument("--force", action="store_true", help="overwrite an existing sample")
    args = p.parse_args()
    if HANDCHECK_SAMPLE.exists() and not args.force:
        sys.exit(f"{HANDCHECK_SAMPLE.relative_to(PROJECT_ROOT)} exists; the sample is fixed. "
                 "Use --force only if no one has started checking.")

    eclis = sorted(wgbo_judgments()["ecli"])
    split = load_split()
    dev = [e for e in eclis if split.get(e) == "dev"]
    dropped = [e for e in eclis if e not in split]

    rng = random.Random(SEED)
    sample = rng.sample(dev, args.n_dev) + rng.sample(dropped, args.n_dropped)
    rng.shuffle(sample)  # mixed order, so neither group is checked all in one block
    HANDCHECK_SAMPLE.parent.mkdir(parents=True, exist_ok=True)
    with HANDCHECK_SAMPLE.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["order", "ecli", "in_dataset"])
        for i, ecli in enumerate(sample, 1):
            w.writerow([i, ecli, int(ecli in split)])

    print(f"{args.n_dev} of {len(dev)} dev judgments + {args.n_dropped} of {len(dropped)} "
          f"dropped by the build -> {HANDCHECK_SAMPLE.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
