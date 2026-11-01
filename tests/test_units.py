"""Unit tests of the tutoring layer (no model, no network).   python tests/test_units.py"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mtai.acts import classify  # noqa: E402
from mtai.answer import check, split_reference  # noqa: E402
from mtai.bank import display_statement  # noqa: E402
from mtai.guard import scrub  # noqa: E402
from mtai.i18n import detect_lang, resolve_lang  # noqa: E402
from mtai.tutor import _clean_reply  # noqa: E402

REF = r"\(1)\ f'(x) = \frac{2 x}{x^{2} + 1}.\quad 2)\ f'(2) = \frac{4}{5},\ f(2) = \ln{\left(5 \right)}.\quad 3)\ T:\ y = \frac{4 x}{5} - \frac{8}{5} + \ln{\left(5 \right)}.\)"
PROB = r"On considère \(f(x)=\ln(x^2+1)\). 1/ Évaluer f'(x). 2/ Évaluer f'(2) et f(2). 3/ Tangente au point d'abscisse 2."


class TestAnswer(unittest.TestCase):
    def test_split(self):
        parts = split_reference(REF)
        self.assertEqual([p["k"] for p in parts], [1, 2, 3])
        self.assertIn(r"\frac{4}{5}", parts[1]["values"])

    def test_numbers_are_not_labels(self):
        ref = r"\(1)\ f'(x) = 12 x^{2} + 4.\quad 2)\ f'(2) = 52,\ f(2) = 46.\quad 3)\ T:\ y = 52 x - 58.\)"
        parts = split_reference(ref)
        self.assertEqual([p["k"] for p in parts], [1, 2, 3])
        self.assertEqual([p["values"] for p in parts], [["12 x^{2} + 4"], ["52", "46"], ["52 x - 58"]])
        ref = r"\(1)\ f'(x) = 12 x^{2} + 4 x - 1.\quad 2)\ f'(2) = 55,\ f(2) = 40.\quad 3)\ T:\ y = 55 x - 70.\)"
        self.assertEqual(split_reference(ref)[0]["values"], ["12 x^{2} + 4 x - 1"])
        for text, values in [(r"\(P(X = 2) = 0.3,\ P(X = 3) = 0.7\)", ["0.3", "0.7"]), (r"\(x = 3.14\) et \(y = 2.5\)", ["3.14", "2.5"]),
                             (r"\(A(1, 2)\) et \(B(3, 4)\)", ["A(1, 2)", "B(3, 4)"])]:
            with self.subTest(text=text):
                parts = split_reference(text)
                self.assertEqual(len(parts), 1)
                self.assertIsNone(parts[0]["k"])
                self.assertEqual(parts[0]["values"], values)

    def test_real_labels_are_kept(self):
        for text, labels in [("Les bonnes reponses sont 1) c, 2) a, 3) c, 4) b", [1, 2, 3, 4]), ("1) a) Vrai ; 1) b) Vrai ; 2) a) Faux ; 2) b) Vrai.", [1, 1, 2, 2]),
                             ("I. 1) c ; I. 2) a ; II. 1) c ; II. 2) a.", [1, 2, 1, 2]), ("1. x = 3. 2. y = 4.", [1, 2]), ("(1) x = 3 (2) y = 4", [1, 2])]:
            with self.subTest(text=text):
                self.assertEqual([p["k"] for p in split_reference(text)], labels)

    def test_expression_ending_in_a_number_is_recognised(self):
        ref = r"\(1)\ f'(x) = 12 x^{2} + 4.\quad 2)\ f'(2) = 52,\ f(2) = 46.\quad 3)\ T:\ y = 52 x - 58.\)"
        for msg, part in [("f'(x) = 12x^2 + 4", 1), ("je trouve f'(2) = 52", 2), ("f(2) = 46", 2), ("y = 52x - 58", 3)]:
            with self.subTest(msg=msg):
                r = check(msg, ref)
                self.assertTrue(r["status"], r)
                self.assertIn(part, r["matched_parts"])

    def test_sentences_and_parts(self):
        for msg, part in [("D'accord, je pense que la reponse finale est 4/5.", 2), ("pour la question 2 je trouve f'(2)=0.8", 2),
                          ("I think the answer is 0.8", 2), ("f'(x) = 2x/(x^2+1)", 1), ("ln(5)", 2), (r"\(\frac{4}{5}\)", 2)]:
            with self.subTest(msg=msg):
                r = check(msg, REF, PROB)
                self.assertTrue(r["status"], r)
                self.assertIn(part, r["matched_parts"])

    def test_whole(self):
        self.assertTrue(check(REF, REF, PROB)["whole"])

    def test_wrong_and_indeterminate(self):
        self.assertIs(check("Est-ce que la reponse serait 7 ?", REF, PROB)["status"], False)
        self.assertIs(check("je ne sais pas par où commencer", REF, PROB)["status"], None)
        # a number copied from the problem is not taken as an answer
        self.assertIsNot(check("dans l'énoncé il y a 2", REF, PROB)["status"], True)

    def test_simple_reference(self):
        self.assertTrue(check("The answer is 18.", "18")["status"])
        self.assertIs(check("I got 17", "18")["status"], False)


class TestGuard(unittest.TestCase):
    def test_derivative_ending_in_a_number_is_masked(self):
        ref = r"\(1)\ f'(x) = 12 x^{2} + 4.\quad 2)\ f'(2) = 52,\ f(2) = 46.\quad 3)\ T:\ y = 52 x - 58.\)"
        prob = r"On considère \(f\) la fonction définie par \(f(x) = 4 x^{3} + 4 x + 6\)."
        reply = r"Pour calculer \(f'(2)\), remplace \(x\) par \(2\) dans \(f'(x) = 12x^2 + 4\). Quel résultat obtiens-tu ?"
        txt, leaked, _ = scrub(reply, ref, prob)
        self.assertTrue(leaked)
        self.assertNotIn("12x^2", txt)
        self.assertFalse(scrub(r"Commence par dériver \(f(x) = 4 x^{3} + 4 x + 6\).", ref, prob)[1])

    def test_masks_answer_not_givens(self):
        txt, leaked, _ = scrub("Look at the 70 days: how many weeks is that?", "10", "John naps for 70 days. A week has 7 days.")
        self.assertFalse(leaked)
        self.assertIn("70", txt)
        txt, leaked, _ = scrub("The answer should be 18.", "18", "Two kids share 36 cookies.")
        self.assertTrue(leaked)
        self.assertNotIn("18", txt)

    def test_value_forms(self):
        for hint in ["Essaie avec 0,8.", "Ca fait 80 %.", r"Pense à \frac{4}{5}.", "Une valeur proche de 0.80"]:
            with self.subTest(hint=hint):
                self.assertTrue(scrub(hint, REF, PROB)[1])

    def test_given_with_cue_is_masked(self):
        txt, leaked, _ = scrub("La réponse est 2.", "2", r"\(u_0 = 2\) et la raison vaut 3.")
        self.assertTrue(leaked)
        self.assertFalse(scrub(r"Dans l'énoncé, \(u_0 = 2\) et la raison vaut 3.", "2", r"\(u_0 = 2\) et la raison vaut 3.")[1])

    def test_symbolic_and_choice(self):
        self.assertTrue(scrub(r"Tu devrais trouver f'(x) = \frac{2 x}{x^{2} + 1}", REF, PROB)[1])
        self.assertTrue(scrub("Réponses : vrai, faux, vrai", "Les réponses sont : vrai, faux, vrai", "QCM")[1])

    def test_labels_untouched(self):
        self.assertFalse(scrub("À la question 2, calcule la dérivée.", "2", "Soit f.")[1])

    def test_spacing_kept(self):
        txt, _, _ = scrub("So she has 18 left.", "18", "Two kids share 36 cookies.")
        self.assertIn("… left", txt)


class TestDisplay(unittest.TestCase):
    def test_part_letters_become_consecutive(self):
        text = "Partie A - Etude\n1. Calculer.\n\nPartie C - Application\n2. Utiliser la Partie A puis conclure la Partie C."
        shown = display_statement(text)
        self.assertIn("Partie B - Application", shown)
        self.assertIn("Utiliser la Partie A puis conclure la Partie B.", shown)
        self.assertNotIn("Partie C", shown)

    def test_consecutive_parts_and_metadata(self):
        text = "Section : maths\nPartie A\n1. Calculer.\nPartie B\n2. Conclure."
        self.assertEqual(display_statement(text), "Partie A\n1. Calculer.\nPartie B\n2. Conclure.")

    def test_empty_math_is_removed_from_a_reply(self):
        self.assertEqual(_clean_reply("Quelle est ta première étape ?\n\n\\( \\)"), "Quelle est ta première étape ?")
        self.assertEqual(_clean_reply(r"Pose \(u = x^2\). Que trouves-tu ?"), r"Pose \(u = x^2\). Que trouves-tu ?")


class TestLangActs(unittest.TestCase):
    def test_detect(self):
        self.assertEqual(detect_lang("Je ne sais pas par où commencer, peux-tu m'aider ?"), "fr")
        self.assertEqual(detect_lang("I don't know how to start, can you help me?"), "en")
        self.assertEqual(resolve_lang("en", "Bonjour tout le monde ici"), "en")
        self.assertEqual(resolve_lang("auto", "How many apples does she have left?"), "en")

    def test_acts(self):
        self.assertEqual(classify("The answer is 18.", "18", "Two kids share 36 cookies.", "I got 17"), "telling")
        self.assertEqual(classify("Can you explain how you got 17?", "18", "Two kids share 36 cookies.", "I got 17"), "probing")
        self.assertEqual(classify("Look again at the number of cookies each kid gets. How many is that?", "18",
                                  "Two kids share 36 cookies.", "I got 17"), "focus")
        self.assertEqual(classify("Great effort, keep going!", "18", "Two kids share 36 cookies.", "I got 17"), "generic")


if __name__ == "__main__":
    unittest.main()
