"""The start page's picture shows labels and links that the data really has.

    python -m unittest tests.test_illustration
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.atom_table import LIST_FIELDS, build_atom_table  # noqa: E402
from src.data.hierarchy import build_reference_edges  # noqa: E402
from src.illustration import LABELS, REFERS, SHARES, STATEMENT  # noqa: E402
from src.paths import ANNOTATIONS  # noqa: E402


class IllustrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = build_atom_table(ANNOTATIONS)
        cls.article = STATEMENT.split("(")[0]

    def labels(self, column: str, value: str) -> set[str]:
        rows = self.df[self.df[column] == value]
        return {label for field in LIST_FIELDS for labels in rows[field] for label in labels}

    def test_the_statement_has_the_labels_shown(self):
        self.assertLessEqual({law for _, law in LABELS}, self.labels("atom_id", STATEMENT))

    def test_the_articles_are_linked_as_shown(self):
        edges = build_reference_edges(self.df)
        citing = edges[edges["target"] == self.article]["source"].str.split("(").str[0]
        self.assertIn(REFERS, set(citing))
        for article, label in SHARES.items():
            self.assertIn(label, self.labels("article_id", article) & self.labels("article_id", self.article))


if __name__ == "__main__":
    unittest.main()
