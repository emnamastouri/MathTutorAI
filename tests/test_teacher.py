"""Teacher workspace: queue decisions, re-check of edits, export (assignments: tests/test_teacher_ui.py).   python tests/test_teacher.py"""
import shutil
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "core"):
    sys.path.insert(0, str(p))

from mtai import teacher  # noqa: E402
from mtai.bank import ExerciseBank  # noqa: E402

PLOT = {"kind": "plot", "caption": "Courbe de f", "var": "x", "xmin": -2.0, "xmax": 2.0, "funcs": [{"expr": "x**2", "label": "f(x)"}]}


def bank_with_items():
    b = ExerciseBank(tempfile.mkdtemp(), "fr")
    for k in range(3):
        b.add({"status": "ACCEPTED", "section": "mathematiques", "topic": "t", "tier": "claims_covered",
               "exercise_statement": rf"Soit \(f(x) = x^2\). {k + 1}) Calculer \(f'(x)\) (100 % du barème).", "figures": [PLOT],
               "solution": r"\(f'(x) = 2x\)", "variation_table": None, "sign_table": None})
    return b


class Queue(unittest.TestCase):
    def test_accept_reject_persist(self):
        b = bank_with_items()
        ids = [i["bank_id"] for i in b.items]
        teacher.accept(b, ids[0], "prof")
        teacher.reject(b, ids[1], "prof", "trop facile")
        self.assertEqual([i["bank_id"] for i in teacher.queue(b)], [ids[2]])
        again = ExerciseBank(b.path.parent, "fr")                           # decisions survive a reload
        self.assertEqual(next(i for i in again.items if i["bank_id"] == ids[0])["tier"], "teacher_validated")
        self.assertIsNone(again.get("mathematiques", "t", min_tier="teacher_validated", seen={ids[0]}))
        self.assertEqual({again.get("mathematiques", "t", seed=s)["bank_id"] for s in range(40)}, {ids[0], ids[2]})

    def test_edit_is_rechecked(self):
        b = bank_with_items()
        bid = b.items[0]["bank_id"]
        bad = teacher.edit(b, bid, "prof", r"Soit \(f(x) = x^2\). 1) Montrer que \(f\) admet un maximum en \(x = 0\).")
        self.assertNotEqual(bad.get("tier"), "teacher_validated")              # false claim: not validated
        good = teacher.edit(b, bid, "prof", r"Soit \(f(x) = x^2\). 1) Montrer que \(f\) admet un minimum en \(x = 0\).")
        self.assertEqual(good["tier"], "teacher_validated")


class ExportBrokenLatex(unittest.TestCase):
    def test_one_broken_statement_does_not_lose_the_document(self):
        if not shutil.which("pdflatex"):
            self.skipTest("pdflatex not installed")
        items = [{"exercise_statement": r"Soit \(f(x) = x^2\). Calculer \(f'(x)\).", "solution": r"\(2x\)"},
                 {"exercise_statement": r"Résoudre dans $]0, +\infty[$$ l'équation $2\ln(x) = 1$.", "solution": r"\(x = \sqrt{e}\)"},
                 {"exercise_statement": r"Calculer \(1 + 1\).", "solution": r"x^2 sans délimiteurs \infty"}]
        r = teacher.export_pdf(items, with_solutions=True)
        self.assertIsNotNone(r["pdf"], r["note"])
        self.assertEqual(r["as_is"], {2: ["statement"], 3: ["solution"]})
        self.assertGreater(Path(r["pdf"]).stat().st_size, 1000)


class Export(unittest.TestCase):
    def test_latex_and_pdf(self):
        b = bank_with_items()
        z = teacher.export_latex(b.items, with_solutions=True)
        names = zipfile.ZipFile(z).namelist()
        self.assertIn("exercises.tex", names)
        self.assertEqual(sum(n.endswith(".png") for n in names), 3)
        r = teacher.export_pdf(b.items)
        if shutil.which("pdflatex"):
            self.assertIsNotNone(r["pdf"], r["note"])
        else:
            self.assertIn("pdflatex", r["note"])


if __name__ == "__main__":
    unittest.main(verbosity=1)
