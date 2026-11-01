"""Headless run of the Streamlit app: the teacher workspace renders, accept/reject act on the bank, a student sees an
assignment.   python tests/test_teacher_ui.py   (offline provider; temporary bank and class files)"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "core"):
    sys.path.insert(0, str(p))

TMP = Path(tempfile.mkdtemp())
os.environ.update(MTAI_OFFLINE="1", MTAI_BANK_DIR=str(TMP / "bank"), MTAI_STATE_DIR=str(TMP / "state"),
                  MTAI_LEARNER_MODEL=str(TMP / "learner.json"))

from mtai.bank import ExerciseBank  # noqa: E402


def seed_bank():
    b = ExerciseBank(TMP / "bank", "fr")
    for k in range(2):
        b.add({"status": "ACCEPTED", "section": "mathematiques", "topic": "Fonctions logarithmes", "tier": "claims_covered",
               "exercise_statement": rf"Soit \(f(x) = x^2 + {k}\). 1) Calculer \(f'(x)\).", "solution": r"\(f'(x) = 2x\)"})
    return [i["bank_id"] for i in b.items]


class TeacherUI(unittest.TestCase):
    def test_queue_and_assignment(self):
        from streamlit.testing.v1 import AppTest
        ids = seed_bank()
        at = AppTest.from_file(str(ROOT / "app" / "streamlit_ui.py"), default_timeout=600).run()
        self.assertFalse(at.exception, at.exception)
        at.radio(key="role").set_value("teacher").run()
        self.assertFalse(at.exception, at.exception)
        at.button(key=f"ok_{ids[0]}").click().run()
        at.button(key=f"rj_{ids[1]}").click().run()
        self.assertFalse(at.exception, at.exception)
        items = {i["bank_id"]: i for i in map(json.loads, (TMP / "bank" / "bank_fr.jsonl").read_text(encoding="utf-8").splitlines())}
        self.assertEqual(items[ids[0]]["tier"], "teacher_validated")
        self.assertTrue(items[ids[1]]["rejected"])

        at.text_input(key="grp_name").input("4M1")
        at.text_input(key="grp_students").input("eleve-1, sara")
        at.button(key="create_group").click().run()
        at.multiselect(key="pick_items").select(ids[0])
        at.selectbox(key="asg_grp").select("g1")
        at.button(key="assign").click().run()
        self.assertFalse(at.exception, at.exception)
        at = AppTest.from_file(str(ROOT / "app" / "streamlit_ui.py"), default_timeout=600).run()   # the student's view
        self.assertFalse(any("corrigé" in e.label.lower() or "solution" in e.label.lower() for e in list(at.expander) + list(at.status)))
        self.assertTrue(any("Mes devoirs" in e.label for e in at.status))
        at.button(key=f"open_g1_0_{ids[0]}").click().run()
        self.assertFalse(at.exception, at.exception)
        self.assertTrue(any("x^2 + 0" in m.value for m in at.markdown))
        groups = json.loads((TMP / "state" / "teacher_groups.json").read_text(encoding="utf-8"))["groups"]
        self.assertEqual(groups["g1"]["assignments"][0]["exercise_id"], ids[0])


if __name__ == "__main__":
    unittest.main(verbosity=1)
