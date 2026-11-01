"""Free-problem certification: SymPy must confirm the vote.   python tests/test_free_certify.py"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mtai.free_certify import certify  # noqa: E402

CASES = [  # problem, vote answer, expected kind, expected confirmed
    (r"Résoudre dans \(\mathbb{R}\) l'équation \(x^2 - 5x + 6 = 0\).", "x = 2 ou x = 3", "equation", True),
    (r"Résoudre dans \(\mathbb{R}\) l'équation \(x^2 - 5x + 6 = 0\).", r"S = \{3; 2\}", "equation", True),
    (r"Résoudre dans \(\mathbb{R}\) l'équation \(x^2 - 5x + 6 = 0\).", "x = 2", "equation", False),
    ("Solve 2x + 3 = 11.", "x = 4", "equation", True),
    (r"Résoudre \(e^{x} = -1\).", r"\emptyset", "equation", True),
    (r"Calculer la dérivée de \(f(x) = x^2 e^{x}\).", r"f'(x) = (x^2 + 2x)e^{x}", "derivative", True),
    (r"Calculer la dérivée de \(f(x) = x^2 e^{x}\).", r"2x e^{x}", "derivative", False),
    (r"Find the derivative of f(x) = ln(x) + 3x.", "1/x + 3", "derivative", True),
    (r"Calculer \(\int_{0}^{1} 2x \, dx\).", "1", "integral", True),
    (r"Calculer \(\int_{1}^{e} \frac{1}{x} \, dx\).", "1", "integral", True),
    (r"Calculer \(\int_{0}^{2} x^2 \, dx\).", "3", "integral", False),
    (r"Calculer \(\lim_{x \to +\infty} \frac{2x+1}{x-3}\).", "2", "limit", True),
    (r"Calculer \(\lim_{x \to 0} \frac{\sin x}{x}\)", "1", "limit", True),
    (r"Calculer \(\lim_{x \to +\infty} x e^{-x}\).", "+\\infty", "limit", False),
    (r"Calculer \(\frac{3}{4} + \frac{5}{6}\).", r"\frac{19}{12}", "value", True),
    (r"Soit \(f(x) = x^3 - 2x\). Calculer \(f(2)\).", "4", "value", True),
    ("Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did "
     "Natalia sell altogether in April and May?", "72", None, False),
]


class Certify(unittest.TestCase):
    def test_cases(self):
        for prob, ans, kind, ok in CASES:
            with self.subTest(prob=prob[:50], ans=ans):
                r = certify(prob, ans)
                self.assertEqual(r["kind"], kind, r)
                self.assertEqual(r["confirmed"], ok, r)

    def test_word_problem_reason(self):
        self.assertEqual(certify(CASES[-1][0], "72")["reason"], "no_symbolic_form")


if __name__ == "__main__":
    unittest.main(verbosity=1)
