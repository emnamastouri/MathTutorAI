"""Regression tests for the two correctness fixes (offline, no model).

1. The sign/consistency gate inside `closed_world` must REJECT a false
   universally-quantified inequality (the 'f(x) > 0 on [-1,1]' bug that slipped
   through while the same exercise computed f(-1) = -1/2), while leaving true
   claims and 'solve the inequality' tasks untouched.

2. The deterministic leak guard must scrub SYMBOLIC answers (e.g. '3x^2 - 2',
   'z = i ou z = -i'), not only numeric atoms, and must not mangle plain prose.

Run:  python tests/test_inequality_and_leak.py   (exits non-zero on failure)
"""
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent.parent
for p in (str(PKG), str(PKG / "core"), str(PKG / "core")):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.verification.post_llm import gate_closed_world
from src.tutor.socratic_tutor import scrub_leak, answer_leak_present

RAT = {"kind": "rational", "f": "(2*x + 1)/(x**2 + 1)"}   # f(-1) = -1/2 < 0


def test_false_inequality_is_rejected():
    stmt = r"Expliquer pourquoi \(f(x) > 0\) pour tout \(x \in [-1, 1]\)."
    g = gate_closed_world(stmt, {"params": RAT})
    assert not g["ok"], "false 'f>0 on [-1,1]' must be rejected"
    assert g["detail"]["problems"], "a reason must be recorded"


def test_true_inequality_passes():
    stmt = r"Montrer que \(f(x) > 0\) pour tout \(x \in [1, 5]\)."
    assert gate_closed_world(stmt, {"params": RAT})["ok"]


def test_solve_inequation_not_flagged():
    stmt = r"Résoudre l'inéquation \(f(x) > 0\)."
    assert gate_closed_world(stmt, {"params": RAT})["ok"]


def test_leak_guard_scrubs_symbolic():
    for hint, ans in [
        ("La réponse est f'(x) = 3x^2 - 2.", "3x^2 - 2"),
        ("Tu trouves z = i ou z = -i.", "z = i ou z = -i"),
        ("La primitive est x^3/3 + x.", "x^3/3 + x"),
        ("On a I = 0.6931.", "0.6931"),
    ]:
        scrubbed, leaked = scrub_leak(hint, ans)
        assert leaked, f"leak should be detected for {ans!r}"
        assert not answer_leak_present(scrubbed, ans), \
            f"answer {ans!r} still present after scrub"


def test_leak_guard_keeps_prose():
    prose = "Commence par calculer la dérivée puis étudie son signe."
    scrubbed, leaked = scrub_leak(prose, "3x^2 - 2")
    assert scrubbed == prose and not leaked


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in fns:
        try:
            fn(); print(f"[PASS] {fn.__name__}")
        except AssertionError as e:
            failed += 1; print(f"[FAIL] {fn.__name__}: {e}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    raise SystemExit(1 if failed else 0)
