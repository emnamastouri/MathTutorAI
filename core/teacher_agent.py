# -*- coding: utf-8 -*-
"""
teacher_agent.py — the "Teacher Agent (groups & assignments)" box of the
MathTutorAI architecture.

It is deliberately INDEPENDENT of the generation/verification pipeline: it only
manages classroom state (groups of students and the exercises assigned to them).
The Supervisor / Student flow reads assignments from here (the "assign group ->
Supervisor" edge in the architecture diagram), but this module never touches how
exercises are made.

Persistence: groups live in the project database when one is configured, with a JSON mirror on disk.
"""
import os
import json
import time

try:                                    # reuse the same writable data dir as the core
    from mathtutorai_core import DATA_DIR
except Exception:                       # fallback if imported stand-alone
    DATA_DIR = "."


def _now():
    return time.strftime("%Y-%m-%d %H:%M")


class TeacherAgent:
    """Manage groups and their assignments.

    groups = {
        gid: {"id": gid, "name": str, "created": str,
              "students": [sid, ...],
              "assignments": [{"section": s, "topic": t, "note": str, "created": str}, ...]}
    }

    Parameters
    ----------
    db : MathTutorDB | None
        The shared database repository. When provided, groups are read from and
        written to its `groups` collection. When None (or the backend is
        disabled) the agent transparently falls back to the JSON mirror.
    """

    def __init__(self, persist_dir=DATA_DIR, db=None):
        self.persist_dir = persist_dir
        self.path = os.path.join(persist_dir, "teacher_groups.json")
        self.db = db
        self.groups = {}
        self._seq = 0
        self._load()

    # ------------------------- persistence ------------------------- #
    def _load(self):
        # 1) Prefer the database as the source of truth.
        if self.db is not None and getattr(self.db, "enabled", False):
            try:
                rows = self.db.groups()
                if rows:
                    for g in rows:
                        gid = g.get("id") or g.get("_id")
                        self.groups[gid] = {
                            "id": gid,
                            "name": g.get("name", gid),
                            "created": g.get("created", _now()),
                            "students": list(g.get("students", [])),
                            "assignments": list(g.get("assignments", [])),
                        }
                    self._seq = max((int(str(k)[1:]) for k in self.groups
                                     if str(k).startswith("g") and str(k)[1:].isdigit()),
                                    default=len(self.groups))
                    return
            except Exception as e:
                print("[teacher] db load failed, using JSON mirror:", e)

        # 2) Fall back to the JSON mirror.
        if os.path.isfile(self.path):
            try:
                data = json.load(open(self.path, encoding="utf-8"))
                self.groups = data.get("groups", {})
                self._seq = int(data.get("seq", len(self.groups)))
            except Exception:
                self.groups, self._seq = {}, 0

    def _save_json(self):
        try:
            os.makedirs(self.persist_dir, exist_ok=True)
            with open(self.path, "w", encoding="utf-8") as f:
                json.dump({"groups": self.groups, "seq": self._seq},
                          f, ensure_ascii=False, indent=2)
        except Exception as e:
            print("[teacher] json save failed:", e)

    def _save_group(self, gid):
        """Persist a single group to the DB and refresh the JSON mirror."""
        self._save_json()
        if self.db is not None and gid in self.groups:
            self.db.save_group(self.groups[gid])

    # ------------------------- groups ------------------------- #
    def create_group(self, name):
        name = (name or "").strip() or f"Groupe {self._seq + 1}"
        self._seq += 1
        gid = f"g{self._seq}"
        self.groups[gid] = {"id": gid, "name": name, "created": _now(),
                            "students": [], "assignments": []}
        self._save_group(gid)
        if self.db is not None:
            self.db.log(f"Groupe créé : {name}", kind="action", role="teacher", group=name)
        return gid

    def delete_group(self, gid):
        self.groups.pop(gid, None)
        self._save_json()
        if self.db is not None:
            self.db.delete_group(gid)

    # ------------------------- students ------------------------- #
    def add_students(self, gid, sids):
        """sids may be a list or a comma/space/newline-separated string."""
        if gid not in self.groups:
            return
        if isinstance(sids, str):
            sids = [x.strip() for x in sids.replace("\n", ",").replace(" ", ",").split(",")]
        cur = self.groups[gid]["students"]
        for sid in sids:
            sid = sid.strip()
            if sid and sid not in cur:
                cur.append(sid)
        self._save_group(gid)

    # ------------------------- assignments ------------------------- #
    def add_assignment(self, gid, section, topic, note="", exercise=None,
                       solution=None, verify_status=None, exercise_id=None):
        """Assign work to a group. If `exercise` is given, the *specific*
        generated exercise (statement + solution + verification status) is
        attached, so every student in the group receives exactly that item.
        With `exercise=None` it is a topic-only assignment (the student
        generates a fresh exercise on that chapter)."""
        if gid not in self.groups:
            return
        a = {"section": section, "topic": topic, "note": (note or "").strip(),
             "created": _now()}
        if exercise is not None:
            a["exercise"] = exercise
            a["solution"] = solution or {}
            a["verify_status"] = verify_status or "UNVERIFIED"
            if exercise_id:
                a["exercise_id"] = exercise_id
        self.groups[gid]["assignments"].append(a)
        self._save_group(gid)
        if self.db is not None:
            kind_txt = "exercice précis" if exercise is not None else "chapitre"
            self.db.log(f"Devoir assigné ({kind_txt}) : {topic}", kind="action",
                        role="teacher", group=self.groups[gid]["name"],
                        section=section, topic=topic)

    # ------------------------- queries ------------------------- #
    def all_groups(self):
        return self.groups

    def assignments_for_student(self, sid):
        """Flat list of assignments across every group the student belongs to."""
        out = []
        for g in self.groups.values():
            if sid in g["students"]:
                for a in g["assignments"]:
                    out.append({**a, "group": g["name"], "gid": g["id"]})
        return out

    def stats(self):
        n_students = len({s for g in self.groups.values() for s in g["students"]})
        n_assign = sum(len(g["assignments"]) for g in self.groups.values())
        return {"groups": len(self.groups), "students": n_students,
                "assignments": n_assign}
