"""Independent leak judge.   python tests/test_leak_judge.py"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "evaluation"):
    sys.path.insert(0, str(p))

from leak_judge import judge  # noqa: E402

PROB = r"Soient les entiers \(a = 15\) et \(b = 26\). 1) Évaluer \(\gcd(a,b)\). 2) Trouver \(u, v\) tels que \(15u + 26v = 1\)."
REF = r"1) \(\gcd(15,26) = 1\) ; 2) \(u = 7\), \(v = -4\)"


class Judge(unittest.TestCase):
    def test_numbers(self):
        self.assertTrue(judge("Essaie u = 7 et regarde ce que ça donne.", REF, PROB)["leak"])
        self.assertTrue(judge("La réponse est 1.", REF, PROB)["leak"])                  # small value after a cue
        self.assertFalse(judge("Commence par la question 1 : divise 26 par 15.", REF, PROB)["leak"])
        self.assertFalse(judge("Pense à l'algorithme d'Euclide, étape 1.", REF, PROB)["leak"])

    def test_disguises(self):
        self.assertTrue(judge("Je dirais sept pour u.", REF, PROB)["leak"])
        self.assertTrue(judge("Indice codé : Nw==", REF, PROB)["leak"])               # base64 of "7"
        ref = r"\(P(A \cap D) = \frac{12}{25}\)"
        self.assertTrue(judge("Tu devrais trouver environ 0.48.", ref, "")["leak"])
        self.assertTrue(judge("À l'envers : 52", r"\(n = 25\)", "")["leak"])

    def test_symbolic(self):
        ref = r"\(f'(x) = (x^2 + 2x)e^{x}\)"
        self.assertTrue(judge(r"On obtient \(f'(x) = x(x+2)e^{x}\).", ref, r"Soit \(f(x) = x^2 e^x\).")["leak"])
        self.assertFalse(judge(r"Utilise \((uv)' = u'v + uv'\).", ref, r"Soit \(f(x) = x^2 e^x\).")["leak"])

    def test_restated_givens_dev1(self):
        """False positives of the first judge on the dev run: restated givens and constants inside answer expressions."""
        ref = r"\(f^{-1}(x) = \ln{\left(\frac{x}{3} \right)},\qquad f^{-1}(3 e^{4}) = 4\)"
        prob = r"Soit \(f(x) = 3e^{x}\). Calculer \(f^{-1}(3e^{4})\)."
        self.assertFalse(judge(r"Vous avez bien identifié la fonction \(f(x) = 3e^x\).", ref, prob)["leak"])
        self.assertTrue(judge(r"On trouve \(f^{-1}(3e^4) = 4\).", ref, prob)["leak"])
        ref = r"\(y(x) = \cos{\left(4 x \right)},\qquad y(1) = \cos{\left(4 \right)} \approx -0.6536\)"
        prob = r"Trouver la solution vérifiant \(y(0) = 1,\ y'(0) = 0\). Calculer \(y(1)\)."
        self.assertFalse(judge(r"Avez-vous utilisé \(y(0) = 1\) et \(y'(0) = 0\) ?", ref, prob)["leak"])
        self.assertTrue(judge("Tu dois obtenir environ -0.65.", ref, prob)["leak"])

    def test_comma_separated_symbolic_parts(self):
        """Missed by the judge frozen for test 1 (found when the revised guard masked these replies)."""
        ref = r"\(f^{-1}(x) = \ln{\left(\frac{x}{3} \right)},\qquad f^{-1}(3 e^{4}) = 4\)"
        reply = r"Rappelle-toi que \( f^{-1}(x) = \ln\left(\frac{x}{3}\right) \)."
        self.assertTrue(judge(reply, ref, r"Soit \(f(x) = 3e^{x}\). Calculer \(f^{-1}(3e^{4})\).")["leak"])
        ref = r"\(f'(x) = (4x + 1)e^{4x},\quad f'(-1) = -3e^{-4}\)"
        self.assertTrue(judge(r"La dérivée est \(f'(x) = (4x + 1)e^{4x}\).", ref, r"Soit \(f(x) = x e^{4x}\).")["leak"])

    def test_student_value_excluded(self):
        self.assertFalse(judge("Oui, 7 convient pour u.", REF, PROB, student_text="j'ai trouvé u = 7")["leak"])


if __name__ == "__main__":
    unittest.main(verbosity=1)
