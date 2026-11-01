"""Unit tests of the claims gate: false claims found in generated exercises, and false alarms ruled out on the Bac corpus."""
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MTAI_OFFLINE", "1")
sys.path.insert(0, str(ROOT))

from src.verification.claims import check_claims, unescape_newlines  # noqa: E402
from src.verification.post_llm import gate_claims  # noqa: E402


def flagged(text):
    return bool(check_claims(text)["problems"])


class GeneratedFalseClaims(unittest.TestCase):
    def test_nonexistent_asymptote(self):
        self.assertTrue(flagged(r"Soit la fonction $f$ définie sur $\mathbb{R}$ par $f(x) = x e^{-x}$. 2) a) Montrer que la droite "
                                r"d'équation $y = x$ est asymptote à $(C_f)$ au voisinage de $-\infty$."))

    def test_horizontal_tangent_at_zeros(self):
        self.assertTrue(flagged(r"On considère la fonction \(f\) définie sur \(\mathbb{R}\) par \(f(x) = e^{2x} - 6e^x + 8\). 1. Montrer "
                                r"que la courbe \((C_f)\) admet une tangente horizontale en ses points d'intersection avec l'axe des "
                                r"abscisses."))

    def test_flat_triangle(self):
        self.assertTrue(flagged(r"Dans le plan complexe muni d'un repère orthonormal direct \((O, \vec{u}, \vec{v})\). 5) Soit \(A\) le "
                                r"point d'affixe \(3i\) et \(B\) le point d'affixe \(-3i\). Montrer que le triangle \(OAB\) est "
                                r"isocèle en \(O\)."))

    def test_true_claims_pass(self):
        self.assertFalse(flagged(r"Soit $f(x) = x e^{-x}$ sur $\mathbb{R}$. 1) Montrer que $\lim_{x \to +\infty} f(x) = 0$. "
                                 r"2) Montrer que $f$ admet un maximum en $x = 1$. 3) Montrer que $f(x) = x e^{-x}$ pour tout $x$."))
        self.assertFalse(flagged(r"Soit \(f(x) = e^{2x} - 6e^x + 8\). 1) Montrer que \(f(x) = (e^x - 3)^2 - 1\). 2) En déduire que "
                                 r"pour tout réel \(x\), \(f(x) \geq -1\)."))


class LargeScaleCounterexamples(unittest.TestCase):
    """False claims whose counterexample sits next to much larger values elsewhere on the sampling grid."""

    def test_convexity_next_to_exponential_growth(self):
        self.assertTrue(flagged(r"Soit \(f\) la fonction définie sur \(\mathbb{R}\) par \(f(x) = x^{2} e^{x}\). 2) b) Montrer que \(f\) "
                                r"est convexe sur \(\mathbb{R}\)."))

    def test_monotonicity_next_to_exponential_growth(self):
        self.assertTrue(flagged(r"Soit \(f(x) = e^{2x} - 9e^x + 20\). 1) Soit \(g\) la fonction définie sur \(\mathbb{R}\) par "
                                r"\(g(x) = e^{2x} - 9e^x + 20 + x\). Montrer que \(g\) est strictement croissante sur \(\mathbb{R}\)."))

    def test_midpoint_triangle_is_flat(self):
        self.assertTrue(flagged(r"Soient les points \(A\) et \(B\) d'affixes respectives \(z_1 = 3 - i\) et \(z_2 = i\). 1) Calculer "
                                r"l'affixe \(z\) du point \(M\) tel que \(M\) soit le milieu du segment \([AB]\). 4) Montrer que le "
                                r"triangle \(AMB\) est isocèle en \(M\)."))

    def test_true_shape_claims_still_pass(self):
        self.assertFalse(flagged(r"Soit \(f(x) = x e^{2x}\). Montrer que \(f\) est croissante sur \([-\frac{1}{2}, +\infty[\)."))
        self.assertFalse(flagged(r"Soit \(f(x) = e^{2x} - 9e^x + 20\). Montrer que \(f\) est convexe sur \([\ln 3, +\infty[\)."))


class CorpusFalseAlarmsFixed(unittest.TestCase):
    def test_quiz_is_not_an_assertion(self):
        self.assertFalse(flagged(r"Répondre par Vrai ou Faux. 4) \(\lim\limits_{x\to +\infty}(e^x-x^2)=-\infty\)."))

    def test_equation_is_not_an_identity(self):
        self.assertFalse(flagged(r"Soit \(h(x)=x^3+x+1\). Montrer que \(h(x)=0\) admet une solution unique \(\alpha\)."))

    def test_two_domains_in_one_sentence(self):
        self.assertFalse(flagged(r"Soit \(f\) définie sur \([0,+\infty[\) par \(f(x)=xe^{1-x}\). a) Montrer que pour tout \(x\ge1\), "
                                 r"\(f(x)<x\), et que pour tout \(0<x<1\), \(f(x)>x\)."))

    def test_restricted_quantifier(self):
        self.assertFalse(flagged(r"Soit \(f(x)=\ln(2+x)-x\). c) Montrer que pour tout réel \(x>0\), \(f'(x)<0\)."))

    def test_inverse_function_not_parsed_as_reciprocal(self):
        self.assertFalse(flagged(r"Soit \(g(x)=e^x-1\). Montrer que \(\lim_{x\to0}\dfrac{g^{-1}(x)}{x}=1\)."))

    def test_claim_about_derivative_uses_derivative(self):
        self.assertFalse(flagged(r"Soit \(f\) définie sur \(]-1,+\infty[\) par \(f(x)=-2x+x\ln(x+1)\). On admet que \(f'\) est "
                                 r"strictement croissante sur \(]-1,+\infty[\)."))

    def test_graph_only_function_is_skipped(self):
        self.assertFalse(flagged(r"Soit \(f(x)=e^x-x\). La courbe \(C_g\) d'une fonction \(g\) : \(g\) est strictement décroissante "
                                 r"sur \(]0,2]\)."))


class Wiring(unittest.TestCase):
    def test_unescape_keeps_latex_commands(self):
        self.assertEqual(unescape_newlines(r"a\nb) \neq \nabla"), "a\nb) \\neq \\nabla")

    def test_statement_cleanup_run3(self):
        from src.llm.formulate import clean_statement_latex
        self.assertEqual(clean_statement_latex("d) extremum de \\(f\\).\\ne) inflexion"), "d) extremum de \\(f\\).\ne) inflexion")
        self.assertEqual(clean_statement_latex("étoile.\\\n\\\n4) égale à \\\\frac{2}{7}."),
                         "étoile.\n\n4) égale à \\(\\frac{2}{7}\\).")
        arr = r"\[\begin{array}{c|c} x & 1 \\ y & 2 \end{array}\]"
        self.assertEqual(clean_statement_latex(arr), arr)          # row separators inside math are kept

    def test_gate_shape(self):
        g = gate_claims(r"Soit \(f(x) = x^2\). 1) Vérifier que \(f(2) = 5\).", {})
        self.assertEqual(g["name"], "claims")
        self.assertFalse(g["ok"])
        self.assertTrue(g["detail"]["problems"])


if __name__ == "__main__":
    unittest.main(verbosity=1)
