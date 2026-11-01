"""Teacher workspace: validation queue and LaTeX/PDF export with figures (groups and assignments: core/teacher_agent.py).

* Validation queue: bank items not yet ``teacher_validated``.  ``accept`` raises the tier to teacher_validated; ``edit``
  replaces the statement, re-runs the text checks that do not need the skeleton (claims gate, missing-figure reference) and
  marks the item validated only if they pass; ``reject`` removes it from what students can be served.  Every decision is kept
  in the item (reviewer, time, previous statement).
* Groups and assignments use the existing ``TeacherAgent``; an assignment of a bank exercise carries its ``exercise_id``
  (the bank id), so a later reject also withdraws it from the students (``TutorService.assignments``).
* ``export_latex`` writes a standalone .tex with the statements, the deterministic tables and the figures as PNG files, zipped;
  ``export_pdf`` compiles it when ``pdflatex`` is installed and says so when it is not.  A statement or solution whose LaTeX does
  not compile (real model output sometimes has unbalanced math) is printed as is and reported; the others are not lost.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import textwrap
import time
import zipfile
from pathlib import Path
from typing import Dict, List

from .bank import display_statement

TIERS = ("skeleton_verified", "claims_covered", "teacher_validated")


# ------------------------------------------------------------------------------------------------ validation queue
def queue(bank) -> List[dict]:
    return [i for i in bank.items if i.get("tier") != "teacher_validated" and not i.get("rejected")]


def _decide(bank, bank_id: str, **fields) -> dict:
    with bank._lock:
        item = next(i for i in bank.items if i["bank_id"] == bank_id)
        item.update(fields)
        tmp = bank.path.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in bank.items), encoding="utf-8")
        os.replace(tmp, bank.path)
    return item


def accept(bank, bank_id: str, reviewer: str) -> dict:
    return _decide(bank, bank_id, tier="teacher_validated", reviewed_by=reviewer, reviewed_at=time.strftime("%Y-%m-%d %H:%M"))


def reject(bank, bank_id: str, reviewer: str, reason: str = "") -> dict:
    return _decide(bank, bank_id, rejected=True, reviewed_by=reviewer, reject_reason=reason,
                   reviewed_at=time.strftime("%Y-%m-%d %H:%M"))


def edit(bank, bank_id: str, reviewer: str, new_statement: str) -> dict:
    """Replace the statement; validated only if the edited text passes the claims gate and has no dangling figure reference."""
    from src.verification.claims import check_claims
    from src.verification.data_blocks import block_present
    from src.verification.post_llm import _DEICTIC_FIG
    item = next(i for i in bank.items if i["bank_id"] == bank_id)
    cl = check_claims(new_statement, {})
    sk = item.get("mathematical_skeleton") or {}
    dangling = bool(_DEICTIC_FIG.search(new_statement)) and not block_present(new_statement, sk)
    ok = not cl["problems"] and not dangling
    fields = {"exercise_statement": new_statement, "edited": True, "previous_statement": item.get("exercise_statement"),
              "edit_check": {"claims_problems": cl["problems"], "dangling_figure_reference": dangling}}
    if ok:
        fields.update(tier="teacher_validated", reviewed_by=reviewer, reviewed_at=time.strftime("%Y-%m-%d %H:%M"))
    return _decide(bank, bank_id, **fields)


# ------------------------------------------------------------------------------------------------ export
_PREAMBLE = r"""\documentclass[11pt,a4paper]{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage[french]{babel}
\usepackage{amsmath,amssymb}
\usepackage{graphicx}
\usepackage[margin=2cm]{geometry}
\setlength{\parindent}{0pt}
\begin{document}
"""


def _tex_safe(s: str) -> str:
    """Escape LaTeX specials outside math (statements mix prose and \\( ... \\) math)."""
    parts = re.split(r"(\\\(.+?\\\)|\\\[.+?\\\]|\$\$.+?\$\$|\$.+?\$)", s or "", flags=re.S)
    out = []
    for i, p in enumerate(parts):
        if i % 2 == 0:
            p = re.sub(r"(?<!\\)([%&#_])", r"\\\1", p)
            p = p.replace("\\textbf{", "\\textbf{")
        out.append(p)
    return "".join(out).replace("\n", "\n\n")


def figures_to_embed(item: dict) -> List[dict]:
    """A data table already typeset in the statement (LaTeX array) is not embedded a second time as an image."""
    has_array = "\\begin{array}" in (item.get("exercise_statement") or "")
    return [f for f in item.get("figures") or [] if not (f.get("kind") == "table" and has_array)]


def _as_is(text: str) -> str:
    """Text a teacher can still read when its LaTeX does not compile: verbatim, wrapped, Latin-1 only."""
    lines = []
    for line in str(text or "").encode("latin-1", "replace").decode("latin-1").split("\n"):
        lines += textwrap.wrap(line, 95, break_long_words=True, replace_whitespace=False) or [""]
    return "\\begin{verbatim}\n" + "\n".join(lines) + "\n\\end{verbatim}\n"


def compiles(tex: str) -> bool:
    """Does this body compile with pdflatex on its own?  (True when pdflatex is not installed: nothing to check.)"""
    exe = shutil.which("pdflatex")
    if not exe:
        return True
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "c.tex").write_text(_PREAMBLE + tex + "\n\\end{document}\n", encoding="utf-8")
        try:
            return subprocess.run([exe, "-interaction=nonstopmode", "-halt-on-error", "-draftmode", "c.tex"], cwd=d,
                                  capture_output=True, encoding="utf-8", errors="replace", timeout=120).returncode == 0
        except subprocess.TimeoutExpired:
            return False


def _solution_text(it: dict) -> str:
    sol = it.get("solution")
    return str((sol.get("solution") if isinstance(sol, dict) else sol) or "")


def _statement_tex(it: dict, as_is: bool = False) -> str:
    if as_is:
        return "\\textbf{[Énoncé affiché tel quel : son LaTeX ne compile pas.]}\n" + _as_is(display_statement(it.get("exercise_statement", "")))
    return _tex_safe(display_statement(it.get("exercise_statement", "")))


def _solution_tex(it: dict, as_is: bool = False) -> str:
    sol = _solution_text(it)
    extra = [x for x in (it.get("variation_table"), it.get("sign_table")) if x and x not in sol]    # claims mode: already in
    if as_is:
        return "\\paragraph{Corrigé (affiché tel quel : son LaTeX ne compile pas).}\n" + _as_is(sol) + "\n".join(extra) + "\n"
    return "\\paragraph{Corrigé.} " + _tex_safe(sol) + "\n" + "\n".join(extra) + "\n"


def export_latex(items: List[dict], title: str = "Exercices", with_solutions: bool = False, as_is=None) -> Path:
    """Zip with exercises.tex and fig_*.png; returns the zip path.  ``as_is``: {k: {'statement', 'solution'}} shown verbatim."""
    import figures as F                                   # core/figures.py
    as_is = as_is or {}
    d = Path(tempfile.mkdtemp())
    body = [_PREAMBLE, f"\\section*{{{_tex_safe(title)}}}\n"]
    for k, it in enumerate(items, 1):
        bad = as_is.get(k, ())
        body.append(f"\\subsection*{{Exercice {k}}}\n{_statement_tex(it, 'statement' in bad)}\n")
        for j, fig in enumerate(figures_to_embed(it), 1):
            png = F.figure_to_png(fig)
            if png:
                name = f"fig_{k}_{j}.png"
                (d / name).write_bytes(png)
                body.append(f"\\begin{{center}}\\includegraphics[width=0.7\\textwidth]{{{name}}}\\end{{center}}\n")
        if with_solutions:
            body.append(_solution_tex(it, "solution" in bad))
    body.append("\\end{document}\n")
    (d / "exercises.tex").write_text("".join(body), encoding="utf-8")
    z = d / "exercises_latex.zip"
    with zipfile.ZipFile(z, "w") as zf:
        for p in d.iterdir():
            if p.suffix in (".tex", ".png"):
                zf.write(p, p.name)
    return z


def _compile_doc(d: Path, exe: str):
    r = subprocess.run([exe, "-interaction=nonstopmode", "-halt-on-error", "exercises.tex"], cwd=d, capture_output=True, encoding="utf-8",
                       errors="replace", timeout=300)
    return r.returncode == 0, (r.stdout[-800:] if r.stdout else "pdflatex failed")


def export_pdf(items: List[dict], title: str = "Exercices", with_solutions: bool = False) -> Dict:
    """PDF of the exercises.  A statement or solution whose LaTeX does not compile is printed as is and listed in ``as_is``;
    the other exercises are not lost."""
    z = export_latex(items, title, with_solutions)
    exe = shutil.which("pdflatex")
    if not exe:
        return {"pdf": None, "zip": str(z), "as_is": {}, "note": "pdflatex is not installed on this host: download the LaTeX zip instead"}
    ok, note = _compile_doc(z.parent, exe)
    as_is = {}
    if not ok:                                    # find the culprits one by one, show them as is, compile again
        for k, it in enumerate(items, 1):
            bad = []
            if not compiles(_statement_tex(it)):
                bad.append("statement")
            if with_solutions and not compiles(_solution_tex(it)):
                bad.append("solution")
            if bad:
                as_is[k] = bad
        z = export_latex(items, title, with_solutions, as_is=as_is)
        ok, note = _compile_doc(z.parent, exe)
    pdf = z.parent / "exercises.pdf"
    return {"pdf": str(pdf) if pdf.exists() and ok else None, "zip": str(z), "as_is": as_is, "note": "" if ok else note}
