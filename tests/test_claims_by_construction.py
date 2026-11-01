"""Claims by construction: catalogue, renderer, no-free-assertion gate, tiers, bank filter.   python tests/test_claims_by_construction.py"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MTAI_OFFLINE", "1")
for p in (ROOT, ROOT / "app", ROOT / "core"):
    sys.path.insert(0, str(p))

from mtai.bank import ExerciseBank  # noqa: E402
from src.llm.claims_formulate import render  # noqa: E402
from src.verification.catalogue import build_catalogue  # noqa: E402
from src.verification.free_assertion import gate_no_free_assertion, tier_of  # noqa: E402

SKEL = {  # f(x) = x e^{-x}; the skeleton asks for the limit at +oo (the answer is 0)
    "instruction": r"Soit \(f\) la fonction définie sur \(\mathbb{R}\) par \(f(x) = x e^{-x}\). Calculer \(\lim_{x \to +\infty} f(x)\).",
    "questions": [r"Calculer \(\lim_{x \to +\infty} f(x)\)."],
    "final_answer": r"\(0\)",
    "checks": [{"type": "limit", "function": "x*exp(-x)", "variable": "x", "point": "oo", "claimed": "0"}],
    "mathematical_contract": {"objects": ["x*exp(-x)"], "must_contain": ["f(x) = x e^{-x}"]},
}


class Catalogue(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cat = build_catalogue(SKEL)
        cls.by_type = {}
        for c in cls.cat["claims"]:
            cls.by_type.setdefault(c["type"], []).append(c)

    def test_function_found(self):
        self.assertEqual(self.cat["functions"], {"f": "x*exp(-x)"})

    def test_true_maximum(self):
        ex = self.by_type["extremum"][0]
        self.assertEqual(ex["data"]["kind"], "maximum")
        self.assertEqual(ex["data"]["at"], "1")

    def test_answer_not_assertable(self):
        lim = [c for c in self.by_type["limit"] if c["data"]["at"] == "oo"][0]
        self.assertFalse(lim["assertable"])                  # it is the skeleton's answer
        self.assertFalse(any(c["assertable"] for c in self.cat["claims"] if c["type"].startswith("answer:")))

    def test_tangent_at_zero(self):
        tan0 = [c for c in self.by_type["tangent"] if c["data"]["at"] == "0"][0]
        self.assertEqual(tan0["data"]["line"], "x")


class Gate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cat = build_catalogue(SKEL)
        cls.ok_id = next(c["id"] for c in cls.cat["claims"] if c["assertable"] and c["type"] == "extremum")
        cls.ans_id = next(c["id"] for c in cls.cat["claims"] if not c["assertable"])
        cls.sk = [SKEL["instruction"]] + SKEL["questions"]

    def g(self, *raws):
        items = [{"n": i + 1, "raw": r, "claims": []} for i, r in enumerate(raws)]
        return gate_no_free_assertion(items, SKEL["instruction"], self.cat, skeleton_texts=self.sk)

    def test_compliant(self):
        self.assertTrue(self.g(SKEL["questions"][0], f"Montrer que {{{self.ok_id}}}.", "Dresser le tableau de variations de f.")["ok"])

    def test_free_assertion_rejected(self):
        self.assertFalse(self.g(r"Montrer que \(f\) admet un maximum en \(x = 2\).")["ok"])

    def test_extra_relation_rejected(self):
        self.assertFalse(self.g(f"Montrer que {{{self.ok_id}}} et que \\(f(3) = 1\\).")["ok"])

    def test_declarative_rejected(self):
        self.assertFalse(self.g(r"La droite d'équation \(y = x\) est tangente à la courbe de \(f\).")["ok"])

    def test_answer_cannot_be_asserted(self):
        self.assertFalse(self.g(f"Montrer que {{{self.ans_id}}}.")["ok"])

    def test_render_substitutes_verified_wording(self):
        out = render({"intro": "Soit f.", "parts": [{"title": "Partie A", "questions": [
            {"text": f"Montrer que {{{self.ok_id}}}.", "claims": [self.ok_id]}]}]}, self.cat, "fr")
        self.assertIn("maximum local", out["questions"][0])
        self.assertNotRegex(out["questions"][0], r"\{C\d+\}")


class Tiers(unittest.TestCase):
    def test_tiers(self):
        acc = {"accepted": True, "gates": {"claims": {"ok": True, "detail": {"problems": []}}}}
        self.assertEqual(tier_of(acc, {"ok": True}), "claims_covered")
        self.assertEqual(tier_of(acc, {"ok": False}), "skeleton_verified")
        self.assertEqual(tier_of(acc, None), "skeleton_verified")
        self.assertEqual(tier_of({"accepted": False}, {"ok": True}), "rejected")

    def test_bank_filter(self):
        d = tempfile.mkdtemp()
        b = ExerciseBank(d, "fr")
        base = {"status": "ACCEPTED", "section": "s", "topic": "t"}
        b.add({**base, "tier": "skeleton_verified", "exercise_id": "a"})
        b.add({**base, "tier": "claims_covered", "exercise_id": "b"})
        for _ in range(10):
            self.assertEqual(b.get("s", "t", min_tier="claims_covered")["exercise_id"], "b")
        self.assertIsNone(b.get("s", "t", min_tier="teacher_validated"))


class OfflinePipeline(unittest.TestCase):
    """Claims mode end to end with the offline wiring provider (needs the corpus)."""

    def test_generation_is_claims_covered(self):
        os.environ["MTAI_BANK_DIR"] = tempfile.mkdtemp()
        from hybrid_bridge import build_system
        gen = build_system(verbose=False)["generator"]
        self.assertEqual(gen.cfg.claims_mode, "construct")
        for fam in ("derivatives", "logarithm"):
            r = gen.generate_one(fam, "T-" + fam, seed=11, sibling_statements=[], avoid_texts=[])
            self.assertEqual(r["status"], "ACCEPTED", fam)
            self.assertEqual(r["tier"], "claims_covered", fam)
            self.assertNotRegex(r["exercise_statement"], r"\{C\d+\}")

    def test_free_assertion_question_is_pruned(self):
        """A model that adds an unverified assertion (and cites a claim as an object): the question is dropped, every gate
        re-run, the exercise stays claims_covered without that sentence."""
        import json
        from hybrid_bridge import build_system
        from src.llm.claims_formulate import TASK_MARK
        from src.pipeline import HybridBacGenerator
        base = build_system(verbose=False)["generator"]

        class Noisy:
            name = "noisy-offline"

            def generate(self, system, user, **kw):
                out = base.provider.generate(system, user, **kw)
                if TASK_MARK not in (system or "") + (user or ""):
                    return out
                d = json.loads(out)
                d["parts"][0]["questions"].append({"text": "Montrer que la courbe admet une branche parabolique.",
                                                   "claims": [{"id": "C1"}]})
                return json.dumps(d, ensure_ascii=False)

        gen = HybridBacGenerator(base.cfg, base.corpus, base.retriever, provider=Noisy())
        r = gen.generate_one("derivatives", "T-prune", seed=11, sibling_statements=[], avoid_texts=[])
        self.assertEqual((r["status"], r["tier"]), ("ACCEPTED", "claims_covered"))
        self.assertNotIn("branche parabolique", r["exercise_statement"])
        self.assertTrue(any(a.get("stage") == "prune" and a.get("accepted") for a in r.get("attempts_log") or []))


if __name__ == "__main__":
    unittest.main(verbosity=1)
