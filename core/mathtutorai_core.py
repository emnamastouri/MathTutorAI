# -*- coding: utf-8 -*-
"""
mathtutorai_core.py — MathTutorAI engine (data + Memento memory + agents + orchestrator).

Implements the multi-agent architecture from the thesis (Fig. 2.2) with **Memento**
(memory-based adaptation, no fine-tuning) as the chosen personalization strategy,
Qwen2.5 as the local open-weights LLM, and the strong SymPy verifier (sympy_engine.py)
as the reliability layer.

Layers implemented:
    Context & Data  : CurriculumStore, MemoryRetriever, CaseBank (Memento), StudentStore
    Generation/Verif: ExerciseGeneratorAgent, PedagogicalJudgeAgent, SymbolicVerifierAgent,
                       SolutionGeneratorAgent, StepVerifierAgent
    Tutoring        : ScaffoldingTutorAgent
    Orchestration   : SupervisorAgent (workflow + regeneration loops)

Heavy deps (torch/transformers/sentence-transformers) are imported lazily so this module
can be imported and partially tested without a GPU. Use MockLLM for CPU-only testing.
"""
from __future__ import annotations

import os
import re
import json
import time
import glob
import hashlib
import threading
from dataclasses import dataclass, field, asdict

import numpy as np



# --------------------------------------------------------------------------- #
#  Paths & config                                                             #
# --------------------------------------------------------------------------- #
DEFAULT_MODEL_ID = "Qwen/Qwen2.5-14B-Instruct"   # selected model (see README); 7B is the fallback
EMBED_MODEL_ID = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

def _default_data_dir() -> str:
    for cand in (("/kaggle/working/mathtutorai_data",) if os.path.isdir("/kaggle/working") else ()) + ("./mathtutorai_data",):
        try:
            os.makedirs(cand, exist_ok=True)
            return cand
        except Exception:
            continue
    os.makedirs("mathtutorai_data", exist_ok=True)
    return "mathtutorai_data"

DATA_DIR = _default_data_dir()


def find_file(names, search_roots=None):
    """Locate a data file across common Kaggle / local locations."""
    if isinstance(names, str):
        names = [names]
    roots = search_roots or [
        ".", "./data", "/kaggle/working", "/kaggle/input",
        os.path.dirname(os.path.abspath(__file__)),
    ]
    # direct hits
    for r in roots:
        for n in names:
            p = os.path.join(r, n)
            if os.path.isfile(p):
                return p
    # recursive under /kaggle/input and cwd
    for r in ["/kaggle/input", "."]:
        if not os.path.isdir(r):
            continue
        for n in names:
            hits = glob.glob(os.path.join(r, "**", n), recursive=True)
            if hits:
                return hits[0]
    return None


# --------------------------------------------------------------------------- #
#  Data loading                                                               #
# --------------------------------------------------------------------------- #
def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_dataset(path=None):
    """Load the exercise dataset. Prefers the clean, curated data-set.json
    (double-escaped LaTeX, no duplicates); falls back to data-set-merged.json
    only if the clean file is absent. Override with $MTAI_DATASET."""
    if path is None:
        path = os.environ.get("MTAI_DATASET") or find_file(
            ["MASTOURI-TUN-BAC-MATH.json", "data-set_validated.json", "data-set.json",
             "dataset.json", "data-set-merged.json", "dataset-merged.json"])
    if path is None or not os.path.isfile(path):
        raise FileNotFoundError(
            "Could not find the MASTOURI-TUN-BAC-MATH corpus. Run "
            "`python scripts/fetch_dataset.py` or place it in data/.")
    data = load_json(path)
    # normalise
    clean = []
    for x in data:
        if not str(x.get("instruction", "")).strip():
            continue
        clean.append({
            "topic": str(x.get("topic", "")).strip(),
            "section": str(x.get("section", "")).strip(),
            "year": str(x.get("year", "")).strip(),
            "modality": (str(x.get("modality", "")).strip() or None),
            "instruction": str(x.get("instruction", "")).strip(),
            "solution": str(x.get("solution", "")).strip(),
            "final_answer": str(x.get("final_answer", "")).strip(),
        })
    return clean, path


def load_curriculum(path=None):
    """Load the Tunisian program alignment metadata."""
    if path is None:
        path = find_file(["alignment_metadata_existing_couples_clean.json",
                          "alignment_metadata.json", "curriculum.json"])
    if path is None or not os.path.isfile(path):
        raise FileNotFoundError("Could not find alignment_metadata_existing_couples_clean.json")
    return load_json(path), path


# --------------------------------------------------------------------------- #
#  Curriculum store (grounding)                                               #
# --------------------------------------------------------------------------- #
class CurriculumStore:
    """Serves official_program_scope + topic_focus for a (section, topic)."""

    def __init__(self, entries):
        self.entries = entries
        self._by_pair = {}
        self._labels = {}
        self._topics = {}
        for e in entries:
            sec = e["section"]; top = e["topic"]
            self._by_pair[(sec, top)] = e
            self._labels[sec] = e.get("section_label", sec)
            self._topics.setdefault(sec, [])
            if top not in self._topics[sec]:
                self._topics[sec].append(top)

    def sections(self):
        return sorted(self._topics.keys())

    def section_label(self, section):
        return self._labels.get(section, section)

    def topics(self, section):
        return sorted(self._topics.get(section, []))

    def scope(self, section, topic):
        e = self._by_pair.get((section, topic))
        if e is None:
            return {"section": section, "topic": topic,
                    "section_label": self._labels.get(section, section),
                    "official_program_scope": "", "topic_focus": "", "warnings": []}
        return {
            "section": section, "topic": topic,
            "section_label": e.get("section_label", section),
            "official_program_scope": e.get("official_program_scope", ""),
            "topic_focus": e.get("topic_focus", ""),
            "warnings": e.get("warnings", []),
        }

# --------------------------------------------------------------------------- #
#  Memory retriever  (sentence-transformers primary, TF-IDF fallback)         #
# --------------------------------------------------------------------------- #
class MemoryRetriever:
    """Embeds a text corpus and returns nearest neighbours by cosine similarity."""

    def __init__(self, use_st=True, embed_model=EMBED_MODEL_ID, device="cpu"):
        self.texts = []
        self.metas = []
        self._emb = None            # np.ndarray [N, d], L2-normalised
        self.mode = None
        self._st = None
        self._tfidf = None
        self._tfidf_matrix = None
        if use_st:
            try:
                from sentence_transformers import SentenceTransformer
                self._st = SentenceTransformer(embed_model, device=device)
                self.mode = "st"
            except Exception as e:
                print(f"[memory] sentence-transformers unavailable ({e}); using TF-IDF.")
                self.mode = "tfidf"
        else:
            self.mode = "tfidf"

    # ---- encoding ---- #
    def _encode(self, texts):
        if self.mode == "st":
            v = self._st.encode(texts, convert_to_numpy=True,
                                normalize_embeddings=True, show_progress_bar=False)
            return v.astype(np.float32)
        raise RuntimeError("encode called in tfidf mode")

    def build(self, texts, metas):
        self.texts = list(texts)
        self.metas = list(metas)
        if not self.texts:
            return
        if self.mode == "st":
            self._emb = self._encode(self.texts)
        else:
            from sklearn.feature_extraction.text import TfidfVectorizer
            self._tfidf = TfidfVectorizer(max_features=20000, ngram_range=(1, 2))
            self._tfidf_matrix = self._tfidf.fit_transform(self.texts)

    def add(self, text, meta):
        self.texts.append(text)
        self.metas.append(meta)
        if self.mode == "st":
            v = self._encode([text])
            self._emb = v if self._emb is None else np.vstack([self._emb, v])
        else:
            # refit lazily on next search (cheap for our sizes)
            self._tfidf = None

    def _ensure_tfidf(self):
        if self.mode != "tfidf":
            return
        if self._tfidf is None and self.texts:
            from sklearn.feature_extraction.text import TfidfVectorizer
            self._tfidf = TfidfVectorizer(max_features=20000, ngram_range=(1, 2))
            self._tfidf_matrix = self._tfidf.fit_transform(self.texts)

    def search(self, query, k=5, candidate_idx=None):
        """Return list of (score, meta, text). candidate_idx restricts the pool."""
        if not self.texts:
            return []
        if self.mode == "st":
            q = self._encode([query])[0]
            sims = self._emb @ q
        else:
            self._ensure_tfidf()
            from sklearn.metrics.pairwise import linear_kernel
            qv = self._tfidf.transform([query])
            sims = linear_kernel(qv, self._tfidf_matrix)[0]
        if candidate_idx is not None:
            mask = np.full(len(sims), -1e9, dtype=np.float32)
            for i in candidate_idx:
                if 0 <= i < len(sims):
                    mask[i] = sims[i]
            sims = mask
        order = np.argsort(-sims)[:k]
        return [(float(sims[i]), self.metas[i], self.texts[i])
                for i in order if sims[i] > -1e8]


# --------------------------------------------------------------------------- #
#  MEMENTO — the case bank (memory-based adaptation, NO fine-tuning)          #
# --------------------------------------------------------------------------- #
@dataclass
class Case:
    kind: str                    # "exercise_seed" | "generation" | "tutoring" | "attempt"
    section: str = ""
    topic: str = ""
    student_id: str = ""
    text: str = ""               # what gets embedded
    payload: dict = field(default_factory=dict)
    reward: float = 0.0          # +1 good, 0 neutral, -1 bad  (Memento reward signal)
    ts: float = field(default_factory=time.time)


class CaseBank:
    """Two episodic memories:
         * exercise memory  — seeded from the dataset (grounds RAG generation)
         * learner  memory  — grows during use (drives personalization)
       Retrieval reuses past cases (case-based reasoning) instead of updating weights.
    """

    def __init__(self, use_st=True, device="cpu", persist_dir=DATA_DIR):
        self.persist_dir = persist_dir
        self.exercise_mem = MemoryRetriever(use_st=use_st, device=device)
        self.learner_mem = MemoryRetriever(use_st=use_st, device=device)
        self.exercise_cases: list[Case] = []
        self.learner_cases: list[Case] = []
        self._sec_index = {}      # (section)->[idx]; (section,topic)->[idx]

    # ---- seeding from dataset ---- #
    def seed_from_dataset(self, items):
        texts, metas = [], []
        for i, it in enumerate(items):
            c = Case(kind="exercise_seed", section=it["section"], topic=it["topic"],
                     text=f"{it['topic']} | {it['instruction']}",
                     payload=it, reward=0.0)
            self.exercise_cases.append(c)
            texts.append(c.text)
            metas.append({"idx": i, "section": c.section, "topic": c.topic})
            self._sec_index.setdefault(c.section, []).append(i)
            self._sec_index.setdefault((c.section, c.topic), []).append(i)
        self.exercise_mem.build(texts, metas)

    # ---- guaranteed-valid fallback: a real exercise from the corpus ---- #
    @staticmethod
    def _curated_quality(it) -> float:
        """Score how usable a corpus item is as a served fallback. Penalises
        placeholder / qualitative-only answers and rewards a real worked
        solution + a concrete final answer (so we never serve 'voir solution')."""
        fa = str(it.get("final_answer", "")).strip()
        sol = str(it.get("solution", "")).strip()
        instr = str(it.get("instruction", "")).strip()
        low = fa.lower()
        placeholders = ("voir solution", "voir corrigé", "voir corrige", "à compléter",
                        "a completer", "utilise les angles", "solution détaillée",
                        "solution detaillee", "cf solution", "n/a", "-", "...")
        score = 0.0
        if len(fa) >= 6 and not any(p in low for p in placeholders):
            score += 2.0
        if re.search(r"\d", fa):            # a concrete value is present
            score += 1.0
        if len(sol) >= 40:                  # has a real worked solution
            score += 1.5
        if 20 <= len(instr) <= 1200:        # a sensible, self-contained statement
            score += 0.5
        if it.get("modality"):              # needs a figure -> less usable text-only
            score -= 2.0
        return score

    def get_curated(self, section, topic, prefer_text_only=True, rng=None):
        """Return a real dataset exercise (dict) for (section, topic), choosing a
        HIGH-QUALITY item (real solution + concrete answer, text-only when asked)
        rather than a random one. Returns None if nothing usable exists."""
        idxs = (self._sec_index.get((section, topic))
                or self._sec_index.get(section)
                or list(range(len(self.exercise_cases))))
        items = [self.exercise_cases[i].payload for i in idxs]
        if not items:
            return None
        if prefer_text_only:
            txt = [it for it in items if not it.get("modality")]
            if txt:
                items = txt
        scored = sorted(items, key=self._curated_quality, reverse=True)
        # keep the good ones, then pick randomly among them for variety
        best = self._curated_quality(scored[0]) if scored else 0.0
        top = [it for it in scored if self._curated_quality(it) >= max(2.5, best - 1.0)] or scored[:1]
        import random as _r
        return (rng or _r.Random()).choice(top)

    # ---- retrieval for generation ---- #
    def retrieve_exercises(self, section, topic, query=None, k=4):
        """Same-section (and topic if possible) real exercises, ranked by similarity."""
        cand = self._sec_index.get((section, topic))
        relaxed = False
        if not cand:
            cand = self._sec_index.get(section, [])
            relaxed = True
        if not cand:
            cand = list(range(len(self.exercise_cases)))
            relaxed = True
        q = query or f"{topic}"
        hits = self.exercise_mem.search(q, k=k, candidate_idx=cand)
        out = []
        for score, meta, text in hits:
            it = self.exercise_cases[meta["idx"]].payload
            out.append({"score": score, "item": it})
        return {"examples": out, "relaxed": relaxed, "n_candidates": len(cand)}

    # ---- learner memory (personalization) ---- #
    def add_learner_case(self, case: Case):
        self.learner_cases.append(case)
        self.learner_mem.add(case.text, {"idx": len(self.learner_cases) - 1,
                                         "student_id": case.student_id,
                                         "topic": case.topic, "reward": case.reward})
        self._save_learner()

    def retrieve_learner_cases(self, student_id, query, k=4, kinds=None):
        if not self.learner_cases:
            return []
        hits = self.learner_mem.search(query, k=max(k * 4, 12))
        out = []
        for score, meta, text in hits:
            c = self.learner_cases[meta["idx"]]
            if c.student_id != student_id:
                continue
            if kinds and c.kind not in kinds:
                continue
            # Memento reward shaping: prefer cases that previously helped
            out.append((score + 0.15 * c.reward, c))
        out.sort(key=lambda z: -z[0])
        return [c for _, c in out[:k]]

    # ---- persistence ---- #
    def _save_learner(self):
        try:
            with open(os.path.join(self.persist_dir, "learner_cases.json"),
                      "w", encoding="utf-8") as f:
                json.dump([asdict(c) for c in self.learner_cases], f, ensure_ascii=False)
        except Exception as e:
            print("[memory] save failed:", e)

    def load_learner(self):
        p = os.path.join(self.persist_dir, "learner_cases.json")
        if os.path.isfile(p):
            try:
                data = load_json(p)
                self.learner_cases = [Case(**c) for c in data]
                self.learner_mem.build([c.text for c in self.learner_cases],
                                       [{"idx": i, "student_id": c.student_id,
                                         "topic": c.topic, "reward": c.reward}
                                        for i, c in enumerate(self.learner_cases)])
            except Exception as e:
                print("[memory] load failed:", e)

    def stats(self):
        return {"exercise_cases": len(self.exercise_cases),
                "learner_cases": len(self.learner_cases),
                "mode": self.exercise_mem.mode}


# --------------------------------------------------------------------------- #
#  Student model + progress store                                             #
# --------------------------------------------------------------------------- #
class StudentStore:
    def __init__(self, persist_dir=DATA_DIR):
        self.persist_dir = persist_dir
        self.students = {}
        self._lock = threading.RLock()     # concurrent sessions / evaluation workers update and save the same dict
        self._load()

    def _load(self):
        p = os.path.join(self.persist_dir, "student_models.json")
        if os.path.isfile(p):
            try:
                self.students = load_json(p)
            except Exception:
                self.students = {}

    def _save(self):
        try:
            with open(os.path.join(self.persist_dir, "student_models.json"),
                      "w", encoding="utf-8") as f, self._lock:
                json.dump(self.students, f, ensure_ascii=False)
        except Exception as e:
            print("[student] save failed:", e)

    def get(self, sid):
        if sid not in self.students:
            self.students[sid] = {
                "student_id": sid, "attempts": 0, "successes": 0,
                "support_level": "medium", "error_counts": {},
                "mastered_topics": [], "history": [],
            }
        return self.students[sid]

    def record_attempt(self, sid, topic, correct, error_summary=""):
        with self._lock:
            return self._record_attempt(sid, topic, correct, error_summary)

    def _record_attempt(self, sid, topic, correct, error_summary=""):
        s = self.get(sid)
        s["attempts"] += 1
        if correct:
            s["successes"] += 1
            if topic not in s["mastered_topics"] and s["error_counts"].get(topic, 0) == 0:
                pass  # mastery decided by streaks; keep simple
        else:
            s["error_counts"][topic] = s["error_counts"].get(topic, 0) + 1
        # support level heuristic
        rate = s["successes"] / max(1, s["attempts"])
        s["support_level"] = "high" if rate < 0.4 else ("low" if rate > 0.75 else "medium")
        s["history"].append({"topic": topic, "correct": bool(correct),
                             "error": error_summary[:200], "ts": time.time()})
        s["history"] = s["history"][-50:]
        self._save()
        return s

    def profile_text(self, sid, topic=None):
        s = self.get(sid)
        weak = sorted(s["error_counts"].items(), key=lambda z: -z[1])[:4]
        weak_str = ", ".join(f"{t} ({n} erreurs)" for t, n in weak) or "aucune faiblesse enregistrée"
        return (f"Niveau de soutien: {s['support_level']}. "
                f"Tentatives: {s['attempts']}, réussites: {s['successes']}. "
                f"Points faibles: {weak_str}.")


# --------------------------------------------------------------------------- #
#  LLM engines                                                                #
# --------------------------------------------------------------------------- #
def extract_json(text):
    """Robustly extract the first JSON object/array from an LLM response."""
    if text is None:
        return None
    t = text.strip()
    # strip code fences
    t = re.sub(r"^```(?:json)?", "", t.strip()).strip()
    t = re.sub(r"```$", "", t).strip()
    # find first balanced { } or [ ]
    for open_c, close_c in (("{", "}"), ("[", "]")):
        start = t.find(open_c)
        if start == -1:
            continue
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(t)):
            ch = t[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == open_c:
                    depth += 1
                elif ch == close_c:
                    depth -= 1
                    if depth == 0:
                        blob = t[start:i + 1]
                        parsed = _try_load(blob)
                        if parsed is not None:
                            return parsed
                        break
    return _try_load(t)


_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0e-\x1f]")  # C0 controls except \t \n \f(handled below)


def _repair_latex_escapes(s: str) -> str:
    r"""Undo the silent corruption where an LLM emits a *single-backslash* LaTeX
    command inside JSON. Because \f (form-feed) and \b (backspace) are valid JSON
    escapes, json.loads turns "\frac" into "\x0crac" and "\binom" into "\x08inom",
    destroying the math. Rather than DELETE those control chars (which left broken
    "rac"/"\rac" in earlier runs), we restore the intended backslash-letter so the
    LaTeX renders and SymPy can parse it."""
    if not s:
        return s
    # form-feed / backspace that came from \frac, \binom, \begin, \bar, ...
    s = s.replace("\x0c", "\\f").replace("\x08", "\\b")
    # defensive: fix already-corrupted forms that lost only the first letter
    s = re.sub(r"\\rac\b", r"\\frac", s)
    s = re.sub(r"\\inom\b", r"\\binom", s)
    return s.replace("\r", " ")


def _strip_ctrl(obj):
    """Repair LaTeX-escape corruption and drop any remaining stray control chars,
    recursively through dicts/lists. Keeps \\t and \\n."""
    if isinstance(obj, str):
        return _CTRL_RE.sub("", _repair_latex_escapes(obj))
    if isinstance(obj, list):
        return [_strip_ctrl(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _strip_ctrl(v) for k, v in obj.items()}
    return obj


def _try_load(blob):
    """Parse JSON, repairing the ways LLM output commonly breaks it.

    The critical case is LaTeX: models emit single-backslash commands (\\frac,
    \\left, \\theta, $...$) inside JSON strings. Because \\f \\b \\n \\r \\t are all
    *valid* JSON escapes, a naive json.loads SUCCEEDS but silently turns \\frac into
    a form-feed + "rac", destroying the math. So we try the backslash-HARDENED
    variant FIRST (double every lone backslash so it decodes back to literal LaTeX),
    and only fall back to the raw blob for already-valid JSON (e.g. the mock)."""
    if blob is None:
        return None
    variants = []

    def add(x):
        if x and x not in variants:
            variants.append(x)

    # collapse raw (unescaped) newlines/tabs that are illegal inside JSON strings
    nl = re.sub(r"[\r\n\t]+", " ", blob)
    # HARDENED first: double any backslash that is not a valid JSON escape initiator,
    # turning single-backslash LaTeX (\(  \frac  \theta  \left ...) into valid JSON.
    for base in (nl, blob):
        hardened = re.sub(r'\\(?!["\\/]|u[0-9a-fA-F]{4})', r"\\\\", base)
        add(re.sub(r",\s*([}\]])", r"\1", hardened))   # + strip trailing commas
        add(hardened)
    # then the raw / lightly-repaired variants (already-valid JSON, e.g. MockLLM output)
    add(re.sub(r",\s*([}\]])", r"\1", blob))
    add(blob)
    add(nl)
    add(blob.replace("'", '"'))
    for v in variants:
        try:
            return _strip_ctrl(json.loads(v))
        except Exception:
            continue
    return None


def _best_compute_dtype(torch):
    """Pick the fastest compute dtype the *actual* GPU supports.

    bfloat16 needs tensor cores from Ampere (sm_80) onwards. On a Kaggle T4
    (Turing, sm_75) or a P100 (Pascal, sm_60) bf16 tensors exist but there is no
    hardware path for them, so every matmul falls back to a slow emulated kernel.
    Forcing bf16 there silently costs a large multiple in tokens/second — which is
    exactly what made the evaluation suite take hours. Use fp16 on those cards.
    """
    if not torch.cuda.is_available():
        return torch.float32
    try:
        major, _ = torch.cuda.get_device_capability()
    except Exception:
        major = 0
    return torch.bfloat16 if major >= 8 else torch.float16


class LLMEngine:
    """Local Qwen2.5 (transformers, 4-bit). Heavy imports happen here, not at module load.

    Instances are cached per (model_id, 4bit, device_map) inside a process — call
    ``LLMEngine.get(...)`` instead of ``LLMEngine(...)`` to avoid loading the model twice.
    """

    _CACHE = {}

    @classmethod
    def get(cls, model_id=DEFAULT_MODEL_ID, load_in_4bit=True,
            device_map="auto", max_memory=None, dtype=None):
        key = (model_id, bool(load_in_4bit), str(device_map))
        eng = cls._CACHE.get(key)
        if eng is None:
            eng = cls(model_id=model_id, load_in_4bit=load_in_4bit,
                      device_map=device_map, max_memory=max_memory, dtype=dtype)
            cls._CACHE[key] = eng
        else:
            print(f"[llm] reusing already-loaded {model_id} (no second load)", flush=True)
        return eng

    def __init__(self, model_id=DEFAULT_MODEL_ID, load_in_4bit=True,
                 device_map="auto", max_memory=None, dtype=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.model_id = model_id

        # dtype=None -> auto-detect (fp16 on T4/P100, bf16 on A100/L4/...).
        if dtype is None:
            compute_dtype = _best_compute_dtype(torch)
        elif isinstance(dtype, str):
            compute_dtype = getattr(torch, dtype)
        else:
            compute_dtype = dtype
        self.compute_dtype = compute_dtype

        t0 = time.time()
        quant = None
        if load_in_4bit and torch.cuda.is_available():
            from transformers import BitsAndBytesConfig
            quant = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute_dtype,
            )
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        kwargs = dict(device_map=device_map if torch.cuda.is_available() else None)
        # Set torch_dtype even when quantizing: it governs the layers bnb leaves
        # alone (embeddings, norms, lm_head). Without it they stay in fp32.
        kwargs["torch_dtype"] = compute_dtype if torch.cuda.is_available() else torch.float32
        if quant is not None:
            kwargs["quantization_config"] = quant
        if max_memory:
            kwargs["max_memory"] = max_memory
        if torch.cuda.is_available():
            print(f"[llm] {model_id} | 4bit={bool(quant)} | compute dtype="
                  f"{str(compute_dtype).replace('torch.', '')} | "
                  f"gpu={torch.cuda.get_device_name(0)}", flush=True)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
        self.model.eval()
        if not torch.cuda.is_available():
            self.model.to("cpu")
        self.model.generation_config.use_cache = True
        print(f"[llm] loaded in {time.time() - t0:.0f}s", flush=True)

    # ---------------------------------------------------------------- #
    def _prompt_ids(self, system, user):
        msgs = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": user})
        text = self.tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True)
        return self.tokenizer(text, return_tensors="pt").to(self.model.device)

    def chat(self, system, user, max_new_tokens=1024, temperature=0.3, top_p=0.9):
        inputs = self._prompt_ids(system, user)
        gen = dict(max_new_tokens=max_new_tokens, do_sample=temperature > 0,
                   temperature=max(0.01, temperature), top_p=top_p,
                   pad_token_id=self.tokenizer.eos_token_id)
        try:
            with self.torch.no_grad():
                out = self.model.generate(**inputs, **gen)
        except self.torch.cuda.OutOfMemoryError:
            # release cached blocks and retry once (long prompts can hit fragmentation out-of-memory errors)
            self.torch.cuda.empty_cache()
            with self.torch.no_grad():
                out = self.model.generate(**inputs, **gen)
        new = out[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(new, skip_special_tokens=True).strip()

    def chat_n(self, system, user, n=1, max_new_tokens=500,
               temperature=0.4, top_p=0.9):
        """n independent samples from ONE prompt, decoded as a single batch.

        Same statistics as calling chat() n times (the prompt is identical and
        sampling is independent), but the prompt is encoded once and the n
        sequences share every forward pass -> roughly n-times less wall clock.
        Used by the difficulty eval, which solves each exercise K times.
        """
        if n <= 1:
            return [self.chat(system, user, max_new_tokens, temperature, top_p)]
        inputs = self._prompt_ids(system, user)
        gen = dict(max_new_tokens=max_new_tokens, do_sample=True,
                   temperature=max(0.01, temperature), top_p=top_p,
                   num_return_sequences=n,
                   pad_token_id=self.tokenizer.eos_token_id)
        try:
            with self.torch.no_grad():
                out = self.model.generate(**inputs, **gen)
        except Exception:   # OOM or an unsupported combo -> sequential fallback
            return [self.chat(system, user, max_new_tokens, temperature, top_p)
                    for _ in range(n)]
        cut = inputs["input_ids"].shape[1]
        return [self.tokenizer.decode(row[cut:], skip_special_tokens=True).strip()
                for row in out]

    def json_chat(self, system, user, retries=None, **kw):
        # MTAI_JSON_RETRIES caps the silent 3x-call amplification when the model
        # returns un-parseable JSON (default 1 re-ask instead of 2).
        if retries is None:
            try:
                retries = int(os.environ.get("MTAI_JSON_RETRIES", "1"))
            except ValueError:
                retries = 1
        prompt = user
        raw = ""
        for attempt in range(retries + 1):
            raw = self.chat(system, prompt, **kw)
            data = extract_json(raw)
            if data is not None:
                return data, raw
            prompt = (user + "\n\nIMPORTANT: réponds UNIQUEMENT avec un objet JSON "
                      "valide, sans texte autour, sans ```.")
        return None, raw


# --------------------------------------------------------------------------- #
#  MockLLM exercise bank                                                       #
# --------------------------------------------------------------------------- #
# A small library of self-consistent (exercise, solution) pairs whose SymPy
# `checks` genuinely pass. Each entry carries topic KEYWORDS so the mock returns
# a *topic-relevant* exercise (complex-numbers topic -> a complex exercise, etc.)
# and, failing a keyword match, rotates through the bank by a hash of the topic —
# so different (section, topic) requests yield DIFFERENT exercises even offline.
# This makes MockLLM useful for demos/wiring tests; the real Qwen2.5 model is what
# produces genuinely original exercises.
_MOCK_BANK = [
    {   # 0 — derivative (default for exponential/derivative topics)
        "keys": ["exponentielle", "dériv", "deriv", "logarithme", "fonction"],
        "exercise": {
            "instruction": r"Soit la fonction \(f\) définie sur \(\mathbb{R}\) par "
                           r"\(f(x)=x\,e^{x}\). Calculer \(f'(x)\).",
            "final_answer": r"\(f'(x)=e^{x}(x+1)\)",
            "requires_figure": False,
            "checks": [{"type": "derivative", "function": "x*exp(x)",
                        "variable": "x", "claimed": "exp(x)*(x+1)"}]},
        "solution": {
            "steps": [
                {"text": r"On applique la règle du produit: \((uv)'=u'v+uv'\).", "check": None},
                {"text": r"Avec \(u=x\) et \(v=e^{x}\): \(u'=1\), \(v'=e^{x}\).", "check": None},
                {"text": r"Donc \(f'(x)=e^{x}+x\,e^{x}=e^{x}(x+1)\).",
                 "check": {"type": "derivative", "function": "x*exp(x)",
                           "variable": "x", "claimed": "exp(x)*(x+1)"}}],
            "final_answer": r"\(f'(x)=e^{x}(x+1)\)",
            "checks": [{"type": "derivative", "function": "x*exp(x)",
                        "variable": "x", "claimed": "exp(x)*(x+1)"}]},
    },
    {   # 1 — definite integral
        "keys": ["intégr", "integr", "primitive", "aire"],
        "exercise": {
            "instruction": r"Calculer l'intégrale \(\displaystyle\int_{0}^{1} 2x\,dx\).",
            "final_answer": r"\(\int_{0}^{1} 2x\,dx = 1\)",
            "requires_figure": False,
            "checks": [{"type": "integral", "function": "2*x", "lower": "0",
                        "upper": "1", "variable": "x", "claimed": "1"}]},
        "solution": {
            "steps": [
                {"text": r"Une primitive de \(2x\) est \(x^{2}\).", "check": None},
                {"text": r"On évalue: \([x^{2}]_{0}^{1}=1^{2}-0^{2}=1\).",
                 "check": {"type": "integral", "function": "2*x", "lower": "0",
                           "upper": "1", "variable": "x", "claimed": "1"}}],
            "final_answer": r"\(1\)",
            "checks": [{"type": "integral", "function": "2*x", "lower": "0",
                        "upper": "1", "variable": "x", "claimed": "1"}]},
    },
    {   # 2 — limit
        "keys": ["limite", "continu", "asymptote"],
        "exercise": {
            "instruction": r"Déterminer \(\displaystyle\lim_{x\to 0}\frac{\sin x}{x}\).",
            "final_answer": r"\(\lim_{x\to 0}\frac{\sin x}{x}=1\)",
            "requires_figure": False,
            "checks": [{"type": "limit", "function": "sin(x)/x", "point": "0",
                        "variable": "x", "claimed": "1"}]},
        "solution": {
            "steps": [
                {"text": r"C'est une limite de référence du cours.", "check": None},
                {"text": r"\(\lim_{x\to 0}\frac{\sin x}{x}=1\).",
                 "check": {"type": "limit", "function": "sin(x)/x", "point": "0",
                           "variable": "x", "claimed": "1"}}],
            "final_answer": r"\(1\)",
            "checks": [{"type": "limit", "function": "sin(x)/x", "point": "0",
                        "variable": "x", "claimed": "1"}]},
    },
    {   # 3 — complex modulus
        "keys": ["complexe", "module", "argument", "affixe"],
        "exercise": {
            "instruction": r"Soit \(z=3+4i\). Calculer le module \(|z|\).",
            "final_answer": r"\(|z|=5\)",
            "requires_figure": False,
            "checks": [{"type": "complex_modulus", "z": "3+4*i", "claimed": "5"}]},
        "solution": {
            "steps": [
                {"text": r"\(|z|=\sqrt{a^{2}+b^{2}}\) avec \(a=3\), \(b=4\).", "check": None},
                {"text": r"\(|z|=\sqrt{9+16}=\sqrt{25}=5\).",
                 "check": {"type": "complex_modulus", "z": "3+4*i", "claimed": "5"}}],
            "final_answer": r"\(5\)",
            "checks": [{"type": "complex_modulus", "z": "3+4*i", "claimed": "5"}]},
    },
    {   # 4 — solve quadratic
        "keys": ["équation", "equation", "polynom", "second degré", "racine"],
        "exercise": {
            "instruction": r"Résoudre dans \(\mathbb{R}\) l'équation \(x^{2}-5x+6=0\).",
            "final_answer": r"\(x\in\{2,\;3\}\)",
            "requires_figure": False,
            "checks": [{"type": "solve_equation", "equation": "x**2-5*x+6=0",
                        "variable": "x", "claimed_solutions": ["2", "3"]}]},
        "solution": {
            "steps": [
                {"text": r"Discriminant \(\Delta=25-24=1>0\).", "check": None},
                {"text": r"\(x=\frac{5\pm 1}{2}\), soit \(x=2\) ou \(x=3\).",
                 "check": {"type": "solve_equation", "equation": "x**2-5*x+6=0",
                           "variable": "x", "claimed_solutions": ["2", "3"]}}],
            "final_answer": r"\(\{2,3\}\)",
            "checks": [{"type": "solve_equation", "equation": "x**2-5*x+6=0",
                        "variable": "x", "claimed_solutions": ["2", "3"]}]},
    },
    {   # 5 — sequence value (suites)
        "keys": ["suite", "récurren", "recurren", "arithmét"],
        "exercise": {
            "instruction": r"Soit la suite \((u_n)\) définie par \(u_n=2^{n}\). "
                           r"Calculer \(u_5\).",
            "final_answer": r"\(u_5=32\)",
            "requires_figure": False,
            "checks": [{"type": "sequence_value", "formula": "2**n", "variable": "n",
                        "n": "5", "claimed": "32"}]},
        "solution": {
            "steps": [
                {"text": r"On remplace \(n\) par \(5\): \(u_5=2^{5}\).", "check": None},
                {"text": r"\(2^{5}=32\).",
                 "check": {"type": "sequence_value", "formula": "2**n", "variable": "n",
                           "n": "5", "claimed": "32"}}],
            "final_answer": r"\(32\)",
            "checks": [{"type": "sequence_value", "formula": "2**n", "variable": "n",
                        "n": "5", "claimed": "32"}]},
    },
    {   # 6 — probability / statistics (numeric mean)
        "keys": ["probabil", "binomiale", "bernoulli", "statisti", "loi", "moyenne"],
        "exercise": {
            "instruction": r"Calculer la moyenne de la série de valeurs \(2,\;4,\;6\).",
            "final_answer": r"\(\bar{x}=4\)",
            "requires_figure": False,
            "checks": [{"type": "numeric", "expr": "(2+4+6)/3", "claimed": "4"}]},
        "solution": {
            "steps": [
                {"text": r"\(\bar{x}=\frac{2+4+6}{3}\).", "check": None},
                {"text": r"\(\bar{x}=\frac{12}{3}=4\).",
                 "check": {"type": "numeric", "expr": "(2+4+6)/3", "claimed": "4"}}],
            "final_answer": r"\(4\)",
            "checks": [{"type": "numeric", "expr": "(2+4+6)/3", "claimed": "4"}]},
    },
    {   # 7 — factorisation (géométrie/algèbre fallback variety)
        "keys": ["factor", "identité", "identite", "développ", "developp"],
        "exercise": {
            "instruction": r"Factoriser l'expression \(x^{2}-4\).",
            "final_answer": r"\(x^{2}-4=(x-2)(x+2)\)",
            "requires_figure": False,
            "checks": [{"type": "factor", "expr": "x**2-4", "claimed": "(x-2)*(x+2)"}]},
        "solution": {
            "steps": [
                {"text": r"On reconnaît \(a^{2}-b^{2}=(a-b)(a+b)\) avec \(a=x\), \(b=2\).",
                 "check": None},
                {"text": r"Donc \(x^{2}-4=(x-2)(x+2)\).",
                 "check": {"type": "factor", "expr": "x**2-4", "claimed": "(x-2)*(x+2)"}}],
            "final_answer": r"\((x-2)(x+2)\)",
            "checks": [{"type": "factor", "expr": "x**2-4", "claimed": "(x-2)*(x+2)"}]},
    },
]


def _mock_topic(user):
    """Extract the requested topic from an agent prompt (the '_scope_block' line)."""
    m = re.search(r"Chapitre:\s*(.+)", user)
    return (m.group(1).strip() if m else "").lower()


def _mock_pick(user):
    """Choose a bank entry: first by topic keyword, else deterministically by topic hash."""
    topic = _mock_topic(user)
    if topic:
        for entry in _MOCK_BANK:
            if any(k in topic for k in entry["keys"]):
                return entry
        # no keyword hit -> stable rotation so different topics differ
        idx = int(hashlib.md5(topic.encode("utf-8")).hexdigest(), 16) % len(_MOCK_BANK)
        return _MOCK_BANK[idx]
    return _MOCK_BANK[0]


class MockLLM:
    """Deterministic stand-in used for CPU-only testing / offline demos.

    Routes by the [[TASK:...]] tag injected into each agent's user prompt and
    returns valid structured JSON whose SymPy `checks` actually pass. Unlike a
    trivial stub, it selects a *topic-relevant* exercise from `_MOCK_BANK` (and
    rotates by topic hash otherwise), so different sections/topics yield different
    exercises even without a GPU. NOTE: this is a fixed library, not real
    generation — run the actual Qwen2.5 model (use_mock=False, GPU) for original,
    fully topic-specific exercises.
    """
    def __init__(self, *a, **k):
        self.model_id = "mock"

    def chat(self, system, user, **kw):
        return "(mock plain text)"

    def chat_n(self, system, user, n=1, **kw):
        return [self.chat(system, user, **kw) for _ in range(n)]

    def json_chat(self, system, user, **kw):
        tag = ""
        m = re.search(r"\[\[TASK:([A-Z_]+)\]\]", user)
        if m:
            tag = m.group(1)
        if tag == "EXERCISE":
            data = dict(_mock_pick(user)["exercise"])
        elif tag == "JUDGE":
            data = {"accept": True, "curriculum_fit": True, "clear": True,
                    "solvable_without_figure": True, "level_ok": True,
                    "issues": [], "suggestion": ""}
        elif tag == "SOLUTION":
            data = dict(_mock_pick(user)["solution"])
        elif tag == "TUTOR":
            data = {"message": "Par quoi peux-tu commencer ? Identifie la notion "
                               "clé de l'exercice et écris la première étape.",
                    "detected_error": None, "gave_away_answer": False}
        else:
            data = {"ok": True}
        return data, json.dumps(data, ensure_ascii=False)
