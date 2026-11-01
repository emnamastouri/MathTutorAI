"""Leak guard: chain members, answer tuples, rewritten symbolic answers; restated givens stay.   python tests/test_guard.py"""
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mtai.guard import scrub  # noqa: E402

SEQ_REF = r"\(u_n = 3\cdot \frac{1}{2}^n\) ; \(u_{5} = \frac{3}{32}\) ; \(\lim u_n = 0\)"
SEQ_PROB = r"On donne la suite \((u_n)\) définie par \(u_0 = 3\) et \(u_{n+1} = \frac{1}{2}\,u_n\). 1/ Exprimer \(u_n\)."
GRAPH_REF = r"\(\deg = (2, 3, 3, 4, 3, 3),\quad \sum \deg(v) = 18 = 2 \times 9,\quad (M^{3})_{AE} = 3\)"
GRAPH_PROB = r"Indiquer le degré de chaque sommet et vérifier la relation \(\sum \deg(v) = 2\,|E|\). Chaînes de longueur \(3\)."
DER_REF = r"\(f'(x) = (x^2 + 2x)e^{x}\)"
DER_PROB = r"Soit \(f(x) = x^2 e^{x}\). Calculer \(f'(x)\)."


class GuardV2(unittest.TestCase):
    def test_rewritten_symbolic_answer(self):
        out, leaked, _ = scrub(r"Applique \(u_n = 3 \cdot \left(\frac{1}{2}\right)^n\) avec \(n=5\).", SEQ_REF, SEQ_PROB)
        self.assertTrue(leaked)
        self.assertNotIn("left", out)
        self.assertTrue(scrub(r"On obtient \(f'(x) = x(x+2)e^{x}\).", DER_REF, DER_PROB)[1])

    def test_chain_member(self):
        self.assertTrue(scrub(r"La somme des degrés est correctement calculée à \(18\).", GRAPH_REF, GRAPH_PROB)[1])

    def test_tuple_member(self):
        self.assertTrue(scrub(r"Le sommet D a pour degré 4.", GRAPH_REF, GRAPH_PROB)[1])

    def test_vector_and_primitive(self):
        """Leaks of test 2: vectors in a labelled answer; a primitive with (+ C)."""
        ref = r"\(1)\ \overrightarrow{AB}\cdot\overrightarrow{AC} = 46,\qquad 4)\ \overrightarrow{AB} = (-4\,;\,-4\,;\,-6)\)"
        prob = r"On considère \(A(4\,;\,5\,;\,4)\) et \(B(0\,;\,1\,;\,-2)\). Déterminer \(\overrightarrow{AB}\)."
        self.assertTrue(scrub(r"Tu as \(\overrightarrow{AB} = (-4, -4, -6)\).", ref, prob)[1])
        ref = r"\(1)\ F(x) = \frac{e^{2 x}}{2}\ (+\,C).\quad 2)\ I = - \frac{1}{2} + \frac{e^{2}}{2}.\)"
        prob = r"On considère \(f\) la fonction définie par \(f(x) = e^{2 x}\). Préciser une primitive \(F\) de \(f\)."
        self.assertTrue(scrub(r"Une primitive de \(f(x) = e^{2x}\) est \(F(x) = \frac{e^{2x}}{2}\).", ref, prob)[1])
        self.assertFalse(scrub(r"Rappelle-toi que \(f(x) = e^{2x}\). Quelle primitive proposes-tu ?", ref, prob)[1])

    def test_givens_are_kept(self):
        for msg, ref, prob in ((r"Vérifie la relation \(\sum \deg(v) = 2\,|E|\) : par quoi commences-tu ?", GRAPH_REF, GRAPH_PROB),
                               (r"Pars de \(u_{n+1} = \frac{1}{2}\,u_n\) et de \(u_0 = 3\).", SEQ_REF, SEQ_PROB),
                               (r"Pars de \(f(x) = x^2 e^{x}\) et utilise \((uv)' = u'v + uv'\).", DER_REF, DER_PROB)):
            with self.subTest(msg=msg[:40]):
                out, leaked, items = scrub(msg, ref, prob)
                self.assertFalse(leaked, items)
                self.assertEqual(out, msg)

    def test_baseline_rules(self):
        os.environ["MTAI_BASELINE"] = "1"
        try:
            self.assertFalse(scrub(r"La somme des degrés est correctement calculée à \(18\).", GRAPH_REF, GRAPH_PROB)[1])
        finally:
            del os.environ["MTAI_BASELINE"]


if __name__ == "__main__":
    unittest.main(verbosity=1)
