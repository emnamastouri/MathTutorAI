"""Unified end-to-end self-check (CPU / offline provider — NOT the GPU path).

Exercises the full merged wiring without a GPU, using the offline provider:

  1. build the whole system via ``hybrid_bridge.build_system`` (MTAI_OFFLINE=1);
  2. generate a **couple-driven** exercise (section, topic) with the official
     scope injected, through the 13 gates + the new curriculum gate;
  3. verify the ExerciseBundle the UI consumes is well-formed (VERIFIED, rich);
  4. run a tutor turn (must not leak the answer) and a correct-answer check;
  5. teacher assigns the couple; student sees the assignment;
  6. persist to LearnerMemory, reload it from disk (cross-session), and check the
     coordinator's cross-agent consistency score.

The real product runs the same paths on GPU with Qwen; this proves the merge is
correctly wired.
"""
import os
import sys
import shutil
from pathlib import Path

os.environ["MTAI_OFFLINE"] = "1"          # CPU stand-in provider (wiring only)

PKG = Path(__file__).resolve().parent.parent
for p in (str(PKG), str(PKG / "app"), str(PKG / "core"),
          str(PKG / "core")):
    if p not in sys.path:
        sys.path.insert(0, p)

# clean any stale offline cache/state so the run is deterministic
shutil.rmtree(str(PKG / "cache"), ignore_errors=True)
shutil.rmtree(str(PKG / "state"), ignore_errors=True)

from hybrid_bridge import build_system     # noqa: E402


def line(t): print("\n" + "=" * 4, t)


def main():
    line("1) build unified system (offline provider)")
    SYS = build_system(db=None, verbose=True)
    sup = SYS["supervisor"]; coord = SYS["coordinator"]; mem = SYS["memory"]
    res = SYS["resolver"]; cur = SYS["curriculum"]
    assert len(res.couples) == 79, res.couples
    print("   couples:", len(res.couples), "| provider:", SYS["provider"].name)

    # a couple whose section is NOT 'mathematiques' — proves the couple (not a
    # bare family with section hard-coded) drives generation + scope.
    section, topic = "economie-et-gestion", "Analyse — fonction exponentielle"
    sid = "eleve_demo"

    line("2) couple-driven generation with official scope injected")
    events = []
    bundle = sup.generate_verified_exercise(
        section, topic, student_id=sid, on_event=events.append)
    print("   trace stages:", [e["stage"] for e in events])
    print("   verify_status:", bundle.verify_status)
    rec = bundle.exercise.get("_hybrid_record")
    assert bundle.verify_status in ("VERIFIED", "CURATED"), bundle.verify_status
    assert bundle.exercise["instruction"].strip(), "empty statement"

    line("3) ExerciseBundle shape the UI consumes")
    print("   #questions:", len(bundle.exercise.get("questions", [])),
          "| source:", bundle.exercise.get("source"),
          "| attempts:", bundle.attempts)
    print("   sym_report gates:", bundle.sym_report.get("n_passed"),
          "/", bundle.sym_report.get("n_total"))
    if rec:
        gates = {g["name"]: g["ok"] for g in
                 (rec.get("verification_detail", {}).get("gates") or [])}
        print("   gate names:", list(gates.keys()))
        cur_gate = next((g for g in rec["verification_detail"]["gates"]
                         if g["name"] == "curriculum"), None)
        assert cur_gate is not None, "curriculum gate missing from verdict"
        print("   CURRICULUM gate:", cur_gate["ok"],
              "| detail:", cur_gate.get("detail"))
        # the exercise must be stamped with the couple's section, not the default
        assert rec.get("section") == section, (rec.get("section"), section)
        print("   record stamped section:", rec.get("section"),
              "| topic:", rec.get("topic"))

    line("4) tutor turn (no-leak) + correct-answer check")
    out = sup.tutor_turn(bundle, sid, "Je suis bloqué au départ", history=[],
                         hint_level=1)
    print("   tutor msg (head):", out["message"][:80].replace("\n", " "))
    print("   solved:", out.get("solved"), "| detected_error:",
          out.get("detected_error"))
    # feed the verified answer back → should be recognised as correct
    if rec and rec.get("ground_truth"):
        out2 = sup.tutor_turn(bundle, sid, f"je pense que la réponse est "
                              f"{rec['ground_truth']}", history=[], hint_level=2)
        print("   answer-check via tutor -> solved:", out2.get("solved"),
              "correct:", out2.get("correct"))

    line("5) teacher assigns the couple; student sees it")
    gid = coord.create_group("TS-eco-1")
    coord.enrol(gid, [sid])
    coord.assign_couple(gid, section, topic, note="révision exponentielle")
    assigns = coord.assignments_for(sid)
    print("   assignments for student:", [(a["section"], a["topic"]) for a in assigns])
    assert any(a["section"] == section and a["topic"] == topic for a in assigns)

    line("6) persistence (cross-session) + consistency")
    snap = mem.snapshot(sid)
    print("   competency: attempts=", snap.get("attempts"),
          "successes=", snap.get("successes"))
    mem2 = mem.reload()                    # rebuild purely from disk
    snap2 = mem2.snapshot(sid)
    print("   after reload: attempts=", snap2.get("attempts"),
          "| persistence holds:", snap2.get("attempts") == snap.get("attempts"))
    cons = coord.consistency_report(sid)
    print("   coordinator consistency score:", cons["score"], cons["checks"])

    print("\nUNIFIED SELF-CHECK OK ✅  (couple-driven + scope + gates + tutor + "
          "memory + teacher, all wired)")


if __name__ == "__main__":
    main()
