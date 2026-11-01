"""BKT updates, prerequisite-aware recommendation, service wiring.   python tests/test_learner_model.py"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mtai.learner_model import LearnerModel, prerequisites  # noqa: E402

SKILLS = ["Analyse — fonctions, limites, continuité, dérivation et représentation graphique",
          "Analyse — fonction exponentielle", "Probabilités — dénombrement et équiprobabilité",
          "Probabilités — loi binomiale et schéma de Bernoulli"]


class BKT(unittest.TestCase):
    def test_updates_move_in_the_right_direction(self):
        m = LearnerModel()
        p0 = m.mastery("s", SKILLS[0])
        self.assertGreater(m.update("s", SKILLS[0], True), p0)
        m2 = LearnerModel()
        self.assertLess(m2.update("s", SKILLS[0], False), m.mastery("s", SKILLS[0]))

    def test_prerequisites(self):
        self.assertEqual(prerequisites(SKILLS[1], SKILLS), [SKILLS[0]])
        self.assertEqual(prerequisites(SKILLS[3], SKILLS), [SKILLS[2]])

    def test_recommend_respects_prerequisites(self):
        m = LearnerModel()
        self.assertIn(m.recommend("s", SKILLS), (SKILLS[0], SKILLS[2]))      # roots first
        for _ in range(6):
            m.update("s", SKILLS[0], True)
            m.update("s", SKILLS[2], True)
        self.assertIn(m.recommend("s", SKILLS), (SKILLS[1], SKILLS[3]))      # unlocked children next


if __name__ == "__main__":
    unittest.main(verbosity=1)
