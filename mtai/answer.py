"""Answer checking.

A student rarely types the bare answer ("je pense que la réponse est 4/5"), and Baccalaureate references have several parts.
The checker therefore:
  * splits the reference into parts ("1) ... 2) ..." / commas / "et" / "and") and keeps the value of each part (RHS of "="),
  * extracts candidate answers from the message: LaTeX segments, text after an answer cue (est, =, vaut, is, equals, I get,
    je trouve, ...), bare numbers and expressions,
  * ignores numbers the student merely copies from the problem statement (unless they follow an answer cue),
  * matches candidates and parts with the layered grader (exact -> number -> list -> SymPy),
  * returns True (whole answer or one part), False (a value was proposed and matches nothing) or None (nothing checkable).
The SymPy checks of the verified skeleton are an extra route to True.
"""
from __future__ import annotations

import re
from typing import List, Optional

from .mathgrade import _to_number, grade

_DELIMS = re.compile(r"\\\(|\\\)|\$\$?|\\\[|\\\]")
_PART_LABEL = re.compile(r"(?:^|(?<=\s))(?:\(?(\d{1,2})\s*\)|(\d{1,2})\s*\.(?!\d))\s*")
_CUE = re.compile(r"(?:\b(?:est|vaut|égale?|egale?|=|is|equals?|answer|réponse|reponse|résultat|resultat|result|je trouve|"
                  r"j'obtiens|j'ai trouvé|j'ai trouve|ça fait|ca fait|i get|i got|i found|gives?|donne|makes?)\b|=)\s*:?\s*", re.I)
_NUM = re.compile(r"\\frac\{-?\d+\}\{-?\d+\}|-?\d+(?:[.,]\d+)?(?:\s*/\s*\d+)?")
_SEG = re.compile(r"\\\((.+?)\\\)|\$(.+?)\$", re.S)


def _clean(s: str) -> str:
    s = _DELIMS.sub(" ", str(s or ""))
    s = re.sub(r"\\(?:quad|qquad|;|,|!|\s)", " ", s)
    return re.sub(r"\s+", " ", s).strip(" .;:")


def _top_split(s: str, seps=(",", ";")) -> List[str]:
    out, depth, cur = [], 0, ""
    for ch in s:
        depth += ch in "([{"
        depth -= ch in ")]}"
        if depth == 0 and ch in seps:
            out.append(cur)
            cur = ""
        else:
            cur += ch
    out.append(cur)
    return [x.strip() for x in out if x.strip()]


def part_labels(text: str) -> List[tuple]:
    """[(start, end, number)] of the question labels of a cleaned reference.  A number before ")" or "." is not a label when it belongs
    to an expression ("12 x^2 + 4.", "f(2) = 46."), closes a bracket ("P(X = 2) = 0.3") or ends the text; "n." must also open a sentence."""
    labels = []
    for m in _PART_LABEL.finditer(text):
        before = text[:m.start()].rstrip()
        depth = 0
        for ch in before:
            depth = depth + 1 if ch == "(" else max(0, depth - 1) if ch == ")" else depth
        if depth or m.end() == len(text) or before[-1:] in tuple("+-*/=^<>"):
            continue
        if m.group(2) and before and before[-1] not in ".;:!?":
            continue
        labels.append((m.start(), m.end(), int(m.group(1) or m.group(2))))
    return labels


def split_reference(reference: str) -> List[dict]:
    """[{'k': question number or None, 'text': ..., 'values': [value strings]}]"""
    ref = _clean(reference)
    if not ref:
        return []
    idx = part_labels(ref)
    chunks = []
    if len(idx) >= 2:
        for i, (a, b, k) in enumerate(idx):
            end = idx[i + 1][0] if i + 1 < len(idx) else len(ref)
            chunks.append((k, ref[b:end]))
    else:
        chunks.append((None, ref))
    parts = []
    for k, text in chunks:
        vals = []
        for piece in re.split(r"\s+(?:et|and|ou|or)\s+", text):
            for atom in _top_split(piece):
                atom = atom.strip(" .")
                if not atom:
                    continue
                rhs = atom.split("=")[-1].strip() if "=" in atom else atom
                rhs = re.sub(r"^[A-Za-z]\s*:\s*", "", rhs)
                if rhs:
                    vals.append(rhs)
        parts.append({"k": k, "text": text.strip(), "values": vals[:8]})
    return parts


def _givens(problem: str) -> set:
    vals = set()
    for tok in _NUM.findall(_clean(problem)):
        v = _to_number(tok.replace(",", ".").replace(" ", ""))
        if v is not None:
            vals.add(v)
    return vals


def extract_candidates(message: str, problem: str = "") -> List[str]:
    msg = str(message or "")
    givens = _givens(problem)
    cands: List[str] = []

    def add(c, cue=False):
        c = c.strip(" .,;:!?")
        if not c or len(c) > 160:
            return
        if not cue:
            v = _to_number(c.replace(",", ".")) if re.fullmatch(r"-?[\d.,/ ]+", c) else None
            if v is not None and v in givens:
                return                         # copied from the problem, not an answer
        if c not in cands:
            cands.append(c)

    for a, b in _SEG.findall(msg):
        seg = (a or b).strip()
        add(seg.split("=")[-1] if "=" in seg else seg, cue=True)
    flat = _clean(msg)
    for m in _CUE.finditer(flat):
        tail = flat[m.end():]
        tail = re.split(r"[?!]|\.\s|\s(?:car|because|since|puisque|donc|so)\s", tail)[0][:120]
        for run in _mathy_runs(tail):
            add(run, cue=True)
    if _is_bare_math(flat):
        add(flat.split("=")[-1], cue=True)            # the whole message is an expression
    for tok in _NUM.findall(flat):
        add(tok.replace(" ", ""))
    return cands[:10]


_FUNCS = {"ln", "log", "exp", "sin", "cos", "tan", "sqrt", "frac", "dfrac", "pi", "infty", "cdot", "times", "left", "right"}


def _is_bare_math(s: str) -> bool:
    if not s or len(s) > 80 or not re.search(r"[\d\\]", s):
        return False
    words = [w for w in re.findall(r"[A-Za-zÀ-ÿ]{3,}", s) if w.lower() not in _FUNCS]
    return not words


def _mathy_runs(text: str) -> List[str]:
    """Maximal runs of math-like characters (digits, operators, single letters, LaTeX commands) that contain a digit or a
    LaTeX command and no ordinary word."""
    runs = re.findall(r"(?:-\s?)?[\d\\(][\w\\{}()^+\-*/.,= ]*", text)     # keep a leading minus: "-1/2" is not "1/2"
    out = []
    for r in runs:
        r = r.strip(" ,.")
        if r and _is_bare_math(r):
            out.append(r.split("=")[-1].strip())
    return out


def _numeric(s: str) -> bool:
    return _to_number(s.replace(",", ".")) is not None


def check(message: str, reference: str, problem: str = "", checks=None, skeleton_checker=None) -> dict:
    """{'status': True|False|None, 'matched_parts': [k...], 'n_parts': n, 'whole': bool, 'candidates': [...]}"""
    parts = split_reference(reference)
    cands = extract_candidates(message, problem)
    matched = []
    for i, p in enumerate(parts):
        for c in cands:
            c_norm = c.replace(",", ".") if re.fullmatch(r"-?\d+,\d+", c) else c
            if any(grade(c_norm, v)[0] for v in p["values"]):
                matched.append(p["k"] if p["k"] is not None else i + 1)
                break
    status: Optional[bool]
    if matched:
        status = True
    elif cands and any(_numeric(c) or re.search(r"[a-z\\^]", c) for c in cands) and parts:
        status = False
    else:
        status = None
    if status is not True and skeleton_checker is not None:      # SymPy checks of the verified skeleton
        try:
            ok = skeleton_checker(message)
            if ok is True:
                status, matched = True, matched or [None]
        except Exception:
            pass
    return {"status": status, "matched_parts": matched, "n_parts": len(parts),
            "whole": bool(parts) and len(set(matched)) >= len(parts), "candidates": cands}
