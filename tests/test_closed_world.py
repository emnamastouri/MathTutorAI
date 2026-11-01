"""Self-contained regression test for the 13th gate (closed_world).

Runs offline, no model. Feeds the gate synthetic (statement, skeleton) pairs that
reproduce the four failure modes found in the first local run, plus clean cases,
and asserts the gate bounces the bad ones and passes the good ones.
"""
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent.parent
for p in (str(PKG), str(PKG / "core")):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.verification.post_llm import gate_closed_world


def sk(**kw):
    kw.setdefault("mathematical_contract", {})
    kw.setdefault("params", {})
    return kw


CASES = [
    # (name, statement, skeleton, should_bounce)
    ("false f-value",
     r"Soit \(f(x)=x^{2}(x+2)\). On modélise un stock par \(f(0)=2\) et \(f(1)=3\).",
     sk(params={"kind": "product", "f": "x**2*(x + 2)"}), True),

    ("true f-value (clean)",
     r"Soit \(f(x)=x^{2}(x+2)\). On note que \(f(1)=3\) et \(f(-2)=0\).",
     sk(params={"kind": "product", "f": "x**2*(x + 2)"}), False),

    ("phantom table",
     r"Les résultats figurent dans le tableau ci-dessous. Calculer la moyenne de x.",
     sk(params={"xs": [2, 4, 6], "ys": [1, 2, 3]}), True),

    ("wrong mean",
     r"Sachant que la moyenne de \(y\) est \(\overline{y}=10\), calculer la variance.",
     sk(params={"xs": [2, 4, 6], "ys": [0, -4, -8]}), True),  # true mean = -4

    ("collinear triangle",
     r"On pose \(z=-2\). Soit \(M\) d'affixe \(z\), \(N\) d'affixe \(z+2i\) et "
     r"\(P\) d'affixe \(z-i\). Montrer que le triangle MNP est rectangle en M.",
     sk(mathematical_contract={"must_contain": ["z = -2"]},
        params={"variant": "mod_arg"}), True),

    ("valid geometry (clean)",
     r"On pose \(z=1\). Soit \(M\) d'affixe \(z\), \(N\) d'affixe \(z+i\) et "
     r"\(P\) d'affixe \(z+1\). Étudier le triangle MNP.",
     sk(mathematical_contract={"must_contain": ["z = 1"]},
        params={"variant": "mod_arg"}), False),

    ("student asked to draw (clean, not a phantom ref)",
     r"Soit \(f(x)=x+1\). Représenter graphiquement \(f\) dans un repère orthonormé.",
     sk(params={"f": "x + 1"}), False),
]


def main():
    ok = 0
    for name, stmt, skel, should_bounce in CASES:
        g = gate_closed_world(stmt, skel)
        bounced = not g["ok"]
        passed = (bounced == should_bounce)
        ok += passed
        tag = "OK " if passed else "FAIL"
        print(f"[{tag}] {name:38s} bounce={bounced} (expected {should_bounce})")
        for pb in g["detail"]["problems"]:
            print(f"        -> {pb}")
    print(f"\n{ok}/{len(CASES)} cases behaved as expected")
    assert ok == len(CASES), "closed_world gate regression!"
    print("closed_world gate OK")


if __name__ == "__main__":
    main()
