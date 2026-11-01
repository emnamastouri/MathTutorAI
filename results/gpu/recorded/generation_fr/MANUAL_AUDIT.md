# Manual audit of the exercises accepted in the paired generation run (French, 12 couples, seed 42)

Every statement that passed all hard gates (`gen_compare_fr_records.json`, `"status": "ACCEPTED"`) was read in full. Each
assertion was checked by hand, and every verdict below was confirmed by a symbolic computation (SymPy). A statement is
**sound** when it contains no false, degenerate or ambiguous mathematical assertion. Defects that do not make a statement
false (repetition, level, presentation) are listed but do not change the verdict. One annotator; an independent review by
a mathematics teacher is recommended before the exercises are used with students.

`baseline` = generation ablation (baseline prompt, no targeted repair, textual consistency only, claims gate as audit only).
`full` = the complete system.

| couple | arm | topic | verdict | evidence |
|---|---|---|---|---|
| 1 | baseline | fonction exponentielle | sound | minimum local at ln(5/2) ✓; ∫₀¹ f is a signed area (f changes sign at ln 2) |
| 3 | baseline | fonctions réciproques | sound | f(x) = 4x³ - 3, f⁻¹(105) = 3, intersection with y = x at (1, 1) ✓ |
| 4 | baseline | nombres complexes | **false** | "ABDC est un losange": sides √13, 3√10/5, √17, 2√5. "E d'affixe z₁/z₂ = -1 - 3i est le milieu de [AD]": the midpoint is 6/5 - 9i/10 |
| 8 | baseline | fonction exponentielle | sound | numbering restarts in each part |
| 11 | baseline | logarithme | **false** | "f admet une asymptote en 0" for x ln x (the limit is 0); "f est continue en 0" outside the domain ]0, +∞[ |
| 0 | full | dénombrement | sound | C(7,4) = 35, P(exactly one) = 4/7, P(at least one) = 6/7, P(both) = 2/7 ✓; Q5 repeats Q4 |
| 1 | full | fonction exponentielle | **false** | f = x² eˣ: the tangent at 0 is y = 0, not y = 2x + 1; the tangent at A(1, e) is y = 3ex - 2e, not y = (2 + e)x - e |
| 3 | full | fonctions réciproques | sound | f(x) = 4x + 2: correct but below Baccalaureate level |
| 4 | full | nombres complexes | **false** | "z solution de z² + 9 = 0 ⇔ C sur le cercle de centre O et de rayon 3": z = 3 is on the circle, 3² + 9 = 18 |
| 5 | full | loi exponentielle | sound | P(X ≤ 2) = 1 - e⁻⁵, P(1 < X < 3) = e^{-5/2} - e^{-15/2}, E(X) = 2/5 ✓ |
| 6 | full | fonction exponentielle | sound | tangent y = 3x + 1 ✓; Q5b deduces a true conclusion from an insufficient premise |
| 8 | full | fonction exponentielle | sound | the claims gate rejected the first draft ("f(x) > 0", but f(1.5) = -0.25) |
| 9 | full | suites intégrales | **false** | I_n = ∫₀¹ xⁿ/(x + 1) dx: I_{n+1} + I_{n+2} = 1/(n+2), not 1/(n+1) |
| 10 | full | fonction exponentielle | sound | zeros ln 2 and ln 4, minimum -1 at ln 3 ✓ |
| 11 | full | logarithme | **false** | f = ln(x² + 4): no oblique asymptote (f(x)/x → 0) and no infinite branch at 0 (f → ln 4) |

Summary: passes all hard gates, baseline 5/12 and full 10/12 (5 discordant couples, all for full; exact McNemar p = 0.0625).
Sound: baseline 3/12 and full 6/12 (4 couples favour full, 1 favours baseline; p = 0.375). Statements with a false assertion
among accepted exercises: baseline 2/5, full 4/10. None of the four false assertions of the full system is in a form the
claims gate reads (a tangent or point named in an earlier sentence, an "if and only if" set equivalence, a recurrence in n, an
asymptote claimed without an equation); `evaluation/scripts/claims_validation.py` (part A) reproduces this.
Both statistics couples fail in both arms (mainly a table "ci-dessous" that is not included, or a statement that is too short).
