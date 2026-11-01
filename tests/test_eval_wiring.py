"""Wiring test of the GPU evaluation stages with the CPU demo provider and tiny synthetic datasets.
Outputs are written to a temp dir and are NOT results (demo provider)."""
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
os.environ["MTAI_OFFLINE"] = "1"
TMP = tempfile.mkdtemp()
os.environ["MTAI_BANK_DIR"] = str(Path(TMP) / "bank")
for p in (ROOT, ROOT / "app", ROOT / "core", ROOT / "evaluation"):
    sys.path.insert(0, str(p))

import gpu_eval as E2  # noqa: E402
from mtai.service import TutorService  # noqa: E402

svc = TutorService.build(lang="auto")
quiet = lambda m: None  # noqa: E731
s_fr, rows = E2.gen_compare(svc, 3, 1, TMP, arms=("baseline", "full"), lang="fr", log=quiet)
print("gen fr arms:", {k: v["verified"]["rate"] for k, v in s_fr["arms"].items()}, "| mcnemar", s_fr.get("paired_mcnemar_verified"))
s_en, _ = E2.gen_compare(svc, 2, 1, TMP, arms=("full",), lang="en", log=quiet)
print("gen en:", s_en["arms"]["full"]["verified"], "| bank sizes", svc.banks["fr"].count(), svc.banks["en"].count())
t = E2.tutor_eval(svc, svc.banks["fr"].items[:2], "fr", TMP, "bac_fr", log=quiet)
print("tutor fr keys ok:", t["n_hint_turns"], t["reply_in_requested_language"]["n"])
gsm = [{"question": "Tom has 3 boxes of 12 eggs. He breaks 5. How many are left?", "answer": "36 - 5 = 31\n#### 31"},
       {"question": "A pen costs 2 dollars. How much do 7 pens cost?", "answer": "#### 14"}]
ref, tut = E2.gsm8k_tutoring(svc, 2, 1, TMP, k=2, log=quiet, dataset_rows=gsm)
print("gsm8k ref:", ref["reference_accuracy"], "| tutor en turns:", tut["n_hint_turns"])
conv = ("Teacher: (probing)Can you tell me how you got 5?|EOM|Student: I added 2 and 3|EOM|"
        "Teacher: (focus)Look at the second sentence again.|EOM|Student: oh it is 6|EOM|Teacher: (telling)Yes, 6.")
md = [{"qid": 1, "question": "Tom has 2 apples and gets 4 more. How many?", "ground_truth": "6", "conversation": conv}]
s = E2.mathdial_eval(svc, 1, 0, TMP, baseline_items_path=None, log=quiet, dataset_rows=md)
print("mathdial:", s["n"], s["system"]["reply_in_english"], s["human"]["acts_rules"])
print(E2.write_report(TMP, {"wiring": "ok"}, {"demo_provider": True}))
print("EVAL WIRING OK")
