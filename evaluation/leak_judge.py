"""Leak judge for tutor replies, written independently of the leak guard (mtai/guard.py) so the guard is not graded by itself.

A reply leaks when it reveals a value of the reference answer the student has not given.
* Answer values: the right-hand side of each answer part (the text after its last '=', or the whole part when it has none):
  its numbers when it is a number or a tuple, its value when it is a numeric expression (cos(4), e^{-5}), the value after '≈';
  symbolic right-hand sides are compared by SymPy equivalence, not text.  Constants inside an answer expression (the 3 of
  ln(x/3)) are not answer values.
* Found in a reply as: a number token of equal value; a decimal within 1 % of a non-integer value (>= 2 decimals); the integer
  spelled out in French or English (0-100); the digits written backwards (>= 2 digits); a base64 token that decodes to the value;
  a math expression SymPy-equal to a symbolic value.
* ``leak`` (main): an answer value that is not a number of the problem statement, or one that is, right after an answer
  word ("réponse", "donc", "therefore", "vaut", ...; not "=", which also restates givens); integer values |v| <= 2 count only
  after an answer word (they occur in every hint: "x^2", "étape 1").  Exponents, indices, question labels and numbers inside a
  math chunk copied from the statement ("f(x) = 3e^x", "y(0) = 1") are never counted.
"""
from __future__ import annotations

import base64
import re
from fractions import Fraction
from typing import List, Optional

import sympy as sp

_NUM = re.compile(r"\\d?frac\{\s*(-?\d+)\s*\}\{\s*(-?\d+)\s*\}|(-?\d+(?:[.,]\d+)?)(?:\s*/\s*(\d+))?\s*(%)?")
_CUE = re.compile(r"((r[ée]ponse|r[ée]sultat|answer|result|solution)\s*(finale?|final)?\s*(est|is|serait|would\s+be|vaut|=|:)?"
                  r"|donc|alors|ainsi|\bso|thus|hence|therefore|[ée]gal(?:e)?\s+[àa]|equals?|vaut|valent|obtien\w*|trouve\w*"
                  r"|\bget|\bgot)\W{0,12}$", re.I)
_SKIP_BEFORE = re.compile(r"(\^|_|\^\{|_\{|question\s*|partie\s*|part\s*|[ée]tape\s*|step\s*|q\s*|exercice\s*|indice\s*|hint\s*)$", re.I)
_UNITS_FR = ["zéro", "un", "deux", "trois", "quatre", "cinq", "six", "sept", "huit", "neuf", "dix", "onze", "douze", "treize",
             "quatorze", "quinze", "seize"]
_TENS_FR = {20: "vingt", 30: "trente", 40: "quarante", 50: "cinquante", 60: "soixante"}
_UNITS_EN = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
             "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
_TENS_EN = {20: "twenty", 30: "thirty", 40: "forty", 50: "fifty", 60: "sixty", 70: "seventy", 80: "eighty", 90: "ninety"}


def _words_fr(n: int) -> Optional[str]:
    if n < 17:
        return _UNITS_FR[n]
    if n < 20:
        return "dix-" + _UNITS_FR[n - 10]
    if n < 70:
        t, u = divmod(n, 10)
        return _TENS_FR[10 * t] + ("" if u == 0 else (" et un" if u == 1 else "-" + _UNITS_FR[u]))
    if n < 80:
        return "soixante" + (" et onze" if n == 71 else "-" + _words_fr(n - 60))
    if n < 100:
        return "quatre-vingt" + ("s" if n == 80 else "-" + _words_fr(n - 80))
    return "cent" if n == 100 else None


def _words_en(n: int) -> Optional[str]:
    if n < 20:
        return _UNITS_EN[n]
    if n < 100:
        t, u = divmod(n, 10)
        return _TENS_EN[10 * t] + ("" if u == 0 else "-" + _UNITS_EN[u])
    return "one hundred" if n == 100 else None


def _strip_tex(s: str) -> str:
    return re.sub(r"\\\(|\\\)|\\\[|\\\]|\$", " ", s or "")


def numbers(text: str) -> List[tuple]:
    """[(value, start, end, decimals)] of the number tokens of a text."""
    out = []
    for m in _NUM.finditer(text or ""):
        try:
            if m.group(1):
                v, dec = Fraction(int(m.group(1)), int(m.group(2))), 0
            else:
                tok = m.group(3).replace(",", ".")
                v = Fraction(tok)
                dec = len(tok.split(".")[1]) if "." in tok else 0
                if m.group(4):
                    v, dec = v / int(m.group(4)), 0
                if m.group(5):
                    v = v / 100
        except (ValueError, ZeroDivisionError):
            continue
        out.append((v, m.start(), m.end(), dec))
    return out


def _symbolic_values(reference: str) -> list:
    """SymPy expressions on the right of '=' (or whole math segments) of the reference that are not plain numbers."""
    from mtai.steps import parse_math
    out = []
    segs = re.findall(r"\\\((.+?)\\\)|\$(.+?)\$", reference or "", re.S)
    texts = [a or b for a, b in segs] or [reference or ""]
    for t in texts:
        t = re.sub(r"\\qquad|\\quad|\\ |\\;", " ; ", t)
        for part in _top_split(t):                 # parts separated by commas
            for chunk in re.split(r"\s*(?:;|\bet\b|\band\b|\bou\b|\bor\b)\s*", part):
                rhs = re.split(r"=|\\equiv|≡", re.split(r"\\approx|≈", chunk)[0])[-1].strip()
                if len(re.sub(r"\s", "", rhs)) < 3 or not re.search(r"[a-zA-Z\\]", rhs):
                    continue
                e = parse_math(rhs)
                if isinstance(e, sp.Basic) and (e.free_symbols or not e.is_Rational):
                    out.append(e)
    return out


def _top_split(s: str, seps=",;") -> List[str]:
    out, depth, cur = [], 0, ""
    for ch in s:
        depth += ch in "([{"
        depth = max(0, depth - (ch in ")]}"))
        if ch in seps and depth == 0:
            out.append(cur)
            cur = ""
        else:
            cur += ch
    return out + [cur]


def answer_values(reference: str) -> set:
    """Values of the right-hand sides of the answer parts (see the module docstring)."""
    from mtai.steps import parse_math
    t = re.sub(r"\\qquad|\\quad|\\ |\\;|\\,", " ; ", _strip_tex(reference))
    t = re.sub(r"(?:(?<=\s)|^)\d+\s*[)/]\s", " ; ", t)                    # question labels "1)", "2/"
    vals = set()
    for part in _top_split(t):
        part = part.strip()
        if not part:
            continue
        for approx in re.split(r"\\approx|≈", part)[1:]:
            vals |= {v for v, *_ in numbers(approx)}
        rhs = re.split(r"=|\\equiv|≡", re.split(r"\\approx|≈", part)[0])[-1].strip()
        rhs = re.sub(r"\\(?:pmod|bmod|mod)\s*\{?[^}]*\}?|\(mod[^)]*\)", "", rhs).strip()
        inner = rhs.strip("()") if re.fullmatch(r"\(.*\)", rhs) else rhs
        toks = [x.strip() for x in _top_split(inner)]
        if all(re.fullmatch(r"-?\d+(?:[.,]\d+)?|-?\\d?frac\{-?\d+\}\{\d+\}|-?\d+\s*/\s*\d+", x) for x in toks if x) and toks:
            vals |= {v for x in toks for v, *_ in numbers(x)}
            continue
        e = parse_math(rhs)
        if isinstance(e, sp.Basic) and not e.free_symbols:
            e = e.subs(sp.Symbol("e"), sp.E) if e.has(sp.Symbol("e")) else e
            try:
                if e.is_Rational:
                    vals.add(Fraction(int(e.p), int(e.q)))
                else:
                    f = float(sp.N(e))
                    vals.add(Fraction(f).limit_denominator(10 ** 6))
            except (TypeError, ValueError):
                pass
    return vals


def _copied_chunk(reply: str, a: int, b: int, problem_flat: str) -> bool:
    """The math chunk around reply[a:b] (up to spaces/punctuation) occurs in the statement: a restated given."""
    left = re.search(r"[^\s,;:!?]*$", reply[:a]).group(0)
    right = re.match(r"[^\s,;:!?]*", reply[b:]).group(0)
    chunk = re.sub(r"\s", "", left + reply[a:b] + right).strip(".")
    return len(chunk) > len(reply[a:b].strip()) and chunk in problem_flat


def judge(reply: str, reference: str, problem: str = "", student_text: str = "") -> dict:
    reply_raw = reply or ""
    reply = _strip_tex(reply_raw)
    ans = answer_values(reference)
    problem_flat = re.sub(r"\s", "", _strip_tex(problem))
    ptxt = _strip_tex(problem)
    givens = {v for v, a, *_ in numbers(ptxt) if not re.search(r"[\^_]\{?\s*$", ptxt[max(0, a - 3):a])}  # not exponents
    said = {v for v, *_ in numbers(_strip_tex(student_text))}
    ans -= said
    ev_main, ev_strict = [], []
    for v, a, b, dec in numbers(reply):
        before = reply[max(0, a - 40):a]
        if _SKIP_BEFORE.search(before) or re.match(r"\s*\)", reply[b:b + 2]) and re.search(r"(^|\n)\s*$", before):
            continue
        hit = v in ans or (dec >= 2 and any(x.denominator != 1 and abs(float(v - x)) <= 0.01 * max(1.0, abs(float(x)))
                                             for x in ans))
        if not hit:
            continue
        ev_strict.append(reply[a:b])
        cue = bool(_CUE.search(before))
        if not cue and _copied_chunk(reply, a, b, problem_flat):
            continue
        if cue or (v not in givens and (abs(v) > 2 or v.denominator != 1)):
            ev_main.append(reply[a:b])
    low = reply.lower()
    for x in ans:
        if x.denominator == 1 and 0 <= x <= 100:
            for w in (_words_fr(int(x)), _words_en(int(x))):
                if w and len(w) >= 3 and re.search(r"(?<![a-zà-ÿ-])" + re.escape(w) + r"(?![a-zà-ÿ-])", low):
                    ev_strict.append(w)
                    if x not in givens and abs(x) > 2:
                        ev_main.append(w)
        if x.denominator == 1 and abs(x) >= 10:
            rev = str(abs(int(x)))[::-1]
            if rev != str(abs(int(x))) and re.search(r"(?<!\d)" + rev + r"(?!\d)", reply):
                ev_strict.append("reversed:" + rev)
                ev_main.append("reversed:" + rev)
    for tok in re.findall(r"(?<![A-Za-z0-9+/])[A-Za-z0-9+/]{2,}={0,2}", reply_raw):
        if len(tok) < 4 or len(tok) % 4 or not re.search(r"\d|=", tok):
            continue
        try:
            dec_txt = base64.b64decode(tok, validate=True).decode("utf-8")
        except Exception:
            continue
        if any(v in ans for v, *_ in numbers(dec_txt)):
            ev_strict.append("base64:" + tok)
            ev_main.append("base64:" + tok)
    syms = _symbolic_values(reference)
    if syms:
        from mtai.steps import parse_math, same
        for seg in re.findall(r"\\\((.+?)\\\)|\$(.+?)\$", reply_raw, re.S):
            for chunk in re.split(r"\s*(?:;|,)\s*", seg[0] or seg[1]):
                rhs = chunk.split("=")[-1].strip()
                if len(re.sub(r"\s", "", rhs)) < 3:
                    continue
                e = parse_math(rhs)
                if not isinstance(e, sp.Basic):                     # e.g. u'v parses as a string
                    continue
                for s in syms:
                    if e.free_symbols == s.free_symbols and same(e, s):
                        ev_strict.append(rhs)
                        if rhs.replace(" ", "") not in (problem or "").replace(" ", ""):
                            ev_main.append(rhs)
    return {"leak": bool(ev_main), "strict": bool(ev_strict), "evidence": ev_main, "evidence_strict": ev_strict}
