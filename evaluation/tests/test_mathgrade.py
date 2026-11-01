"""Grader unit tests (no model, no network).  Run:  python -m unittest evaluation.tests.test_mathgrade -v
Every case is a hand-written (prediction, gold, expected) triple; negatives matter as much as positives
because a lenient grader inflates accuracy."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mathgrade import extract_answer, grade, last_boxed, wilson  # noqa: E402

POS = [  # (pred, gold)
    ("18", "18"), ("18.0", "18"), ("$18", "18"), ("1,000", "1000"), ("18 dollars", "18"),
    ("\\frac{1}{2}", "0.5"), ("\\dfrac{3}{4}", "\\frac{3}{4}"), ("1/2", "\\frac12"), ("50\\%", "50"),
    ("x = 5", "5"), ("90^\\circ", "90"), ("\\text{5 cm}", "5"),
    ("(1,2)", "(1, 2)"), ("[0, 1)", "[0,1)"), ("2, 3", "3, 2"),
    ("\\sqrt{2}/2", "\\frac{\\sqrt{2}}{2}"), ("2\\sqrt{3}", "\\sqrt{12}"), ("x^2+2x+1", "(x+1)^2"),
    ("\\pi/2", "\\frac{\\pi}{2}"), ("-\\frac{1}{3}", "-1/3"),
]
NEG = [
    ("17", "18"), ("18.5", "18"), ("1/3", "0.33"), ("(1,2)", "(2,1)"), ("(1,2)", "[1,2]"),
    ("2", "2, 3"), ("x^2+1", "(x+1)^2"), ("\\frac{1}{2}", "\\frac{1}{3}"), ("\\sqrt{2}", "2"),
    ("5", "50"), ("", "5"), ("x>3", "x<3"),
]


class TestGrade(unittest.TestCase):
    def test_positive(self):
        for p, g in POS:
            with self.subTest(pred=p, gold=g):
                self.assertTrue(grade(p, g)[0], (p, g, grade(p, g)))

    def test_negative(self):
        for p, g in NEG:
            with self.subTest(pred=p, gold=g):
                self.assertFalse(grade(p, g)[0], (p, g, grade(p, g)))

    def test_none_is_wrong(self):
        self.assertEqual(grade(None, "5"), (False, "no_answer"))


class TestExtract(unittest.TestCase):
    def test_boxed_nested(self):
        self.assertEqual(last_boxed("so \\boxed{\\frac{1}{2}} done"), "\\frac{1}{2}")

    def test_last_boxed_wins(self):
        self.assertEqual(extract_answer("\\boxed{1} ... \\boxed{2}"), "2")

    def test_gsm8k_hash_and_fallback(self):
        self.assertEqual(extract_answer("work\n#### 42"), "42")
        self.assertEqual(extract_answer("so she has 7 apples and then 12 left", "gsm8k"), "12")
        self.assertIsNone(extract_answer("no digits here", "gsm8k"))

    def test_math_has_no_number_fallback(self):  # lenient fallback is GSM8K-only
        self.assertIsNone(extract_answer("so the thing is 12", "math"))

    def test_answer_is(self):
        self.assertEqual(extract_answer("Thus the answer is 7."), "7")


class TestWilson(unittest.TestCase):
    def test_bounds(self):
        lo, hi = wilson(0, 10)
        self.assertEqual(lo, 0.0)
        self.assertGreater(hi, 0.2)
        lo, hi = wilson(50, 100)
        self.assertAlmostEqual((lo + hi) / 2, 0.5, delta=0.01)


if __name__ == "__main__":
    unittest.main()
