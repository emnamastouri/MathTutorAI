"""Step-level checking: parsing, error typing, hints that never state the result.   python tests/test_steps.py"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mtai.steps import check_steps, hint, split_steps  # noqa: E402

D = {"kind": "derivative", "function": "x**2*exp(x)"}


class Steps(unittest.TestCase):
    def kind(self, msg, task=D):
        d = check_steps(msg, task)
        return d["first_error"]["type"] if d["first_error"] else ("correct" if d["all_correct"] else None)

    def test_split(self):
        s = split_steps("f'(x) = 2x e^x + x^2 e^x = x(x+2)e^x")
        self.assertEqual(len(s), 1)
        self.assertEqual(len(s[0]["rhs"]), 2)

    def test_correct_forms(self):
        self.assertEqual(self.kind("f'(x) = (x^2 + 2x) e^x"), "correct")
        self.assertEqual(self.kind(r"f'(x) = 2x e^{x} + x^{2} e^{x}"), "correct")

    def test_error_types(self):
        self.assertEqual(self.kind("f'(x) = 2x e^x"), "missing_rule")
        self.assertEqual(self.kind("f'(x) = 2x e^x - x^2 e^x"), "sign")
        self.assertEqual(self.kind("f'(x) = 2x^2 e^x + x^2 e^x"), "wrong_formula")
        self.assertEqual(self.kind("f'(x) = 2x e^x + 3x^2 e^x"), "arithmetic")

    def test_domain(self):
        t = {"kind": "equation", "equation": "log(x) + log(x - 2) = log(3)", "domain": "x > 2"}
        self.assertEqual(self.kind("x = 3 ou x = -1", t), "domain")
        self.assertEqual(self.kind("x = 3", t), "correct")

    def test_hint_hides_result(self):
        h = hint(check_steps("f'(x) = 2x e^x", D), "fr")
        self.assertIn("étape 1", h)
        self.assertNotIn("x^2", h)


if __name__ == "__main__":
    unittest.main(verbosity=1)
