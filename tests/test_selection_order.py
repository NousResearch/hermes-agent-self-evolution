import itertools
import unittest

from scripts.selection_order import audit


class OrderTest(unittest.TestCase):
    def test_exhaustive_shuffle_and_unchanged_input(self):
        seed = {"family": "a", "items": ["x", "y", "z"], "selected": ["x", "z"]}
        rows = [{"family": "a", "items": list(p), "selected": ["1", "3"]}
                for p in itertools.permutations("1234")]
        report = audit([seed], rows)
        self.assertEqual(report["hits"], 4)
        self.assertEqual(report["reversed_hits"], 4)
        self.assertAlmostEqual(report["expected_shuffled_hits"], 4)
        self.assertEqual(rows[0]["items"], list("1234"))
        short = {"family": "a", "items": ["1"], "selected": ["1"]}
        self.assertEqual(audit([seed], [short])["trivial_targets"], 1)
        self.assertEqual(audit([seed], [short])["hits"], 1)

    def test_invalid_panels_fail_without_printing_ids(self):
        seed = {"family": "a", "items": ["x"], "selected": ["x"]}
        for bad in [{"items": ["x", "x"]}, {"selected": ["secret"]},
                    {"family": "b"}, {"selected": ["x", "x"]}, {"items": "x"}]:
            with self.assertRaises(ValueError) as exc:
                audit([seed], [{**seed, **bad}])
            self.assertNotIn("secret", str(exc.exception))
        with self.assertRaises(ValueError):
            audit([seed, seed], [seed])
