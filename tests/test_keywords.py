"""Tests for keyword matching. Run from the repo root:

    python -m unittest discover tests
"""

import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from keywords import (  # noqa: E402
    DEFAULT_KEYWORDS, find_keyword_hits, prepare_keywords, summarise_hits,
)


def make_index(rows):
    """Build an index DataFrame from (id, speaker_id, ref_norm) tuples."""
    return pd.DataFrame(
        [{"id": i, "speaker_id": s, "text": r.upper(), "ref_norm": r} for i, s, r in rows]
    )


class PrepareKeywordsTest(unittest.TestCase):
    def test_normalises_case_and_punctuation(self):
        self.assertEqual(prepare_keywords(["FIRE!", "Gas"]), ["fire", "gas"])

    def test_removes_duplicates_and_keeps_order(self):
        self.assertEqual(prepare_keywords(["gas", "fire", "Fire"]), ["gas", "fire"])

    def test_rejects_multi_word_phrase(self):
        with self.assertRaises(ValueError):
            prepare_keywords(["rock fall"])

    def test_rejects_hyphenated_word_that_splits(self):
        with self.assertRaises(ValueError):
            prepare_keywords(["self-rescuer"])

    def test_rejects_empty_keyword(self):
        with self.assertRaises(ValueError):
            prepare_keywords([""])

    def test_default_keywords_are_valid_and_unchanged(self):
        self.assertEqual(prepare_keywords(DEFAULT_KEYWORDS), DEFAULT_KEYWORDS)


class FindKeywordHitsTest(unittest.TestCase):
    def setUp(self):
        self.index = make_index([
            ("a", 1, "the fire spread to the fireplace"),
            ("b", 1, "fire fire fire"),
            ("c", 2, "the fires were lit and he fired"),
            ("d", 2, "gas and fire on the surface"),
            ("e", 3, ""),
        ])

    def test_whole_word_exact_matches_only(self):
        hits = find_keyword_hits(self.index, ["fire"])
        self.assertEqual(dict(zip(hits["id"], hits["count"])), {"a": 1, "b": 3, "d": 1})

    def test_one_row_per_utterance_keyword_pair(self):
        hits = find_keyword_hits(self.index, ["fire", "gas", "surface"])
        d_rows = hits[hits["id"] == "d"].sort_values("keyword")
        self.assertEqual(d_rows["keyword"].tolist(), ["fire", "gas", "surface"])
        self.assertTrue((d_rows["count"] == 1).all())

    def test_no_hits_returns_empty_table_with_columns(self):
        hits = find_keyword_hits(self.index, ["radio"])
        self.assertTrue(hits.empty)
        self.assertEqual(hits.columns.tolist(), ["id", "speaker_id", "keyword", "count"])


class SummariseHitsTest(unittest.TestCase):
    def test_counts_and_zero_hit_keywords(self):
        index = make_index([
            ("a", 1, "fire fire"),
            ("b", 1, "fire"),
            ("c", 2, "fire and gas"),
        ])
        keywords = ["fire", "gas", "radio"]
        summary = summarise_hits(find_keyword_hits(index, keywords), keywords).set_index("keyword")
        self.assertEqual(summary.loc["fire"].tolist(), [4, 3, 2])
        self.assertEqual(summary.loc["gas"].tolist(), [1, 1, 1])
        self.assertEqual(summary.loc["radio"].tolist(), [0, 0, 0])

    def test_works_when_nothing_matches(self):
        keywords = ["radio"]
        summary = summarise_hits(find_keyword_hits(make_index([("a", 1, "x")]), keywords), keywords)
        self.assertEqual(summary["occurrences"].tolist(), [0])


if __name__ == "__main__":
    unittest.main()
