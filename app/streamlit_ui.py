# -*- coding: utf-8 -*-
"""MathTutorAI interface (French / English).

Student space: a verified Baccalaureate exercise or any pasted problem, with a Socratic tutor. Worked solutions are never shown here.
Teacher space: validation queue, classes and assignments, export, learner mastery, exercise bank and verification console.
Set MTAI_TEACHER_CODE to protect the teacher space, MTAI_LANG to fix the language.
"""
import os
import re
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "app", ROOT / "core"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import figures as figure_renderer  # noqa: E402
from mtai import teacher as teacher_tools  # noqa: E402
from mtai.bank import display_statement  # noqa: E402
from mtai.i18n import section_name, t  # noqa: E402
from mtai.service import TutorService  # noqa: E402

st.set_page_config(page_title="MathTutorAI", page_icon=":material/functions:", layout="wide")

STYLE = """
<style>
#MainMenu, footer {visibility: hidden;}
.block-container {padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1320px;}
.mt-brand {display: flex; align-items: center; gap: .7rem; margin-bottom: .2rem;}
.mt-logo {width: 2.4rem; height: 2.4rem; border-radius: .6rem; background: #1f4e79; color: #fff; display: flex; align-items: center;
          justify-content: center; font-size: 1.45rem; font-family: serif;}
.mt-name {font-size: 1.15rem; font-weight: 700; color: #16324f; line-height: 1.1;}
.mt-sub {font-size: .76rem; color: #5b6b7b;}
.mt-title {font-size: 1.55rem; font-weight: 700; color: #16324f; margin: 0;}
.mt-lead {color: #5b6b7b; margin: .1rem 0 1rem 0;}
.mt-head {font-size: 1.02rem; font-weight: 650; color: #16324f; margin-bottom: .4rem;}
.mt-pill {display: inline-block; padding: .16rem .62rem; border-radius: 999px; font-size: .74rem; font-weight: 650; letter-spacing: .02em;}
.mt-ok {background: #e3f4ea; color: #1b6b3e;}
.mt-info {background: #e6eef7; color: #1f4e79;}
.mt-warn {background: #fdf1dc; color: #8a5a00;}
.mt-meta {color: #5b6b7b; font-size: .78rem; margin-left: .45rem;}
div[data-testid="stMetric"] {background: #fff; border: 1px solid #e3e8ef; border-radius: .6rem; padding: .55rem .8rem;}
.stTabs [data-baseweb="tab"] {font-weight: 600;}
</style>
"""


@st.cache_resource(show_spinner=False)
def get_service():
    return TutorService.build(lang=os.environ.get("MTAI_LANG", "auto"))


def latex(s: str) -> str:
    """Markdown ready text: Streamlit renders $...$, the engine writes \\( \\) and \\[ \\]; part titles in bold; line breaks kept."""
    s = re.sub(r"\\\[(.+?)\\\]", lambda m: "$$" + m.group(1) + "$$", str(s or ""), flags=re.S)
    s = re.sub(r"\\\((.+?)\\\)", lambda m: "$" + m.group(1).strip() + "$", s, flags=re.S)
    blocks = s.split("$$")
    for i in range(0, len(blocks), 2):
        blocks[i] = re.sub(r"\\text(?:bf|it)\{([^{}$]*)\}", r"\1", blocks[i])                    # outside math: titles are set in bold below
        blocks[i] = re.sub(r"(?m)^\s*((?:Partie|Part)\s+[A-Z]\b.*?|Lecture graphique|Graph reading)\s*:?\s*$", r"**\1**", blocks[i])
        blocks[i] = re.sub(r"\n+", "\n\n", blocks[i])
    return "$$".join(blocks)


def statement(record: dict) -> str:
    return latex(display_statement(record.get("exercise_statement", "")))


def heading(text: str):
    st.markdown(f'<div class="mt-head">{text}</div>', unsafe_allow_html=True)


def show_figures(record: dict, width: int = 480):
    for fig in record.get("figures") or []:
        png = figure_renderer.figure_to_png(fig)
        if png:
            st.image(png, caption=fig.get("caption", ""), width=width)


def status_pill(exercise: dict, lang: str) -> str:
    prov = exercise["provenance"]
    label = {"VERIFIED": t("verified_badge", lang), "CURATED": t("curated_badge", lang), "CERTIFIED": t("certified_badge", lang),
             "GIVEN": t("given_badge", lang), "UNCERTIFIED": t("unverified_badge", lang)}.get(prov, prov)
    kind = {"VERIFIED": "mt-ok", "CERTIFIED": "mt-ok", "GIVEN": "mt-info", "CURATED": "mt-info"}.get(prov, "mt-warn")
    meta = t("from_bank", lang) if exercise.get("from_bank") else (f"{exercise['seconds']} s" if exercise.get("seconds") else "")
    return f'<span class="mt-pill {kind}">{label}</span><span class="mt-meta">{meta}</span>'


def reset_chat():
    ss.chat, ss.hint_level = [], 1


ss = st.session_state
for key, value in {"exercise": None, "chat": [], "hint_level": 1, "last_events": [], "teacher_ok": False}.items():
    ss.setdefault(key, value)
st.markdown(STYLE, unsafe_allow_html=True)

with st.spinner("Chargement / Loading…"):
    try:
        svc = get_service()
    except FileNotFoundError as e:                  # the corpus is gated and is not part of the repository
        st.error(str(e))
        st.stop()

# ------------------------------------------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown('<div class="mt-brand"><div class="mt-logo">∑</div><div><div class="mt-name">MathTutorAI</div>'
                '<div class="mt-sub">Baccalauréat · Tunisie</div></div></div>', unsafe_allow_html=True)
    st.divider()
    choice = st.radio("Langue / Language", ["auto", "fr", "en"], horizontal=True, key="lang",
                      format_func=lambda x: {"auto": "Auto", "fr": "FR", "en": "EN"}[x])
    svc.guided_tutor.lang_setting = choice
    L = choice if choice in ("fr", "en") else "fr"
    role = st.radio(t("space", L), ["student", "teacher"], key="role", format_func=lambda r: t(r, L),
                    captions=[t("space_student_hint", L), t("space_teacher_hint", L)])
    if role == "student":
        sid = st.text_input(t("student_id", L), value="eleve-1", key="sid")
        mode = st.radio(t("mode", L), ["bac", "free"], key="mode", format_func=lambda m: t("mode_" + m, L))
    else:
        sid, mode = st.session_state.get("sid", "eleve-1"), "bac"
    st.divider()
    st.caption(f"{t('model_label', L)} : " + ("demo" if svc.is_demo else svc.cfg.model_id.split("/")[-1]))
    if svc.is_demo:
        st.warning(t("demo_banner", L))
    with st.expander(t("about", L), icon=":material/info:"):
        st.markdown(t("about_body", L))


# ------------------------------------------------------------------------------------------------------------- student
def student_space():
    st.markdown(f'<p class="mt-title">{t("student_title", L)}</p><p class="mt-lead">{t("student_lead", L)}</p>', unsafe_allow_html=True)
    left, right = st.columns([1.15, 1], gap="large")
    with left:
        with st.container(border=True):
            if mode == "bac":
                pick_bac_exercise()
            else:
                pick_free_problem()
        show_assignments()
        ex = ss.exercise
        if ex and ex.get("record"):
            with st.container(border=True):
                heading(t("exercise_title", L))
                st.markdown(status_pill(ex, L), unsafe_allow_html=True)
                if ex["provenance"] == "UNCERTIFIED":
                    st.caption(t("not_confirmed", L))
                st.markdown(statement(ex["record"]))
                show_figures(ex["record"])
        elif ex:
            st.error(t("no_exercise_available", L))
    with right:
        with st.container(border=True):
            heading(t("tutor_title", L))
            tutor_panel()


def pick_bac_exercise():
    couples = svc.couples()
    c1, c2 = st.columns([1, 1.6])
    sec = c1.selectbox(t("section", L), sorted({s for s, _ in couples}), key="sec", format_func=lambda s: section_name(s, L))
    topics = sorted({tp for s, tp in couples if s == sec})
    suggested = svc.next_topic(sid, sec)
    top = c2.selectbox(t("topic", L), topics, index=topics.index(suggested) if suggested in topics else 0, key="top")
    if suggested:
        st.caption(f"{t('suggested', L)} : {suggested}")
    fresh = st.toggle(t("fresh", L), key="fresh")
    if st.button(t("get_exercise", L), type="primary", width="stretch", icon=":material/auto_awesome:", key="get_exercise"):
        events = []
        with st.spinner(t("generating", L)):
            ex = svc.get_exercise(sec, top, sid, fresh=fresh, lang=choice, on_event=events.append)
        ss.exercise, ss.last_events = ex, events
        reset_chat()


def pick_free_problem():
    prob = st.text_area(t("paste_problem", L), height=130, key="free_problem")
    with st.expander(t("reference_optional", L)):
        ref = st.text_input(t("reference_label", L), key="ref_answer")
    if st.button(t("start_tutoring", L), type="primary", width="stretch", icon=":material/play_arrow:", key="start_free") and prob.strip():
        with st.spinner(t("solving", L)):
            ss.exercise = svc.free_problem(prob, sid, lang=choice, reference=ref.strip() or None)
        ss.last_events = []
        reset_chat()


def show_assignments():
    mine = svc.assignments(sid)
    if not mine:
        return
    with st.expander(f"{t('my_assignments', L)} ({len(mine)})", icon=":material/assignment:"):
        for k, a in enumerate(mine):
            st.markdown(f"**{a['group']}** · {a.get('topic', '')} · {a.get('note') or ''}")
            if a["item"] and st.button(t("open", L), key=f"open_{a['gid']}_{k}_{a['item']['bank_id']}"):
                ss.exercise, ss.last_events = svc.open_item(a["item"], sid), []
                reset_chat()
                st.rerun()


def tutor_panel():
    ex = ss.exercise
    box = st.container(height=430, border=False)
    with box:
        if not ss.chat:
            st.caption(t("tutor_empty" if ex and ex.get("record") else "no_exercise", L))
        for m in ss.chat:
            with st.chat_message("user" if m["role"] == "student" else "assistant"):
                st.markdown(latex(m["content"]))
    if not (ex and ex.get("record")):
        return
    ask_hint = st.button(t("hint", L), width="stretch", icon=":material/lightbulb:", key="hint")
    msg = st.chat_input(t("your_message", L))
    if ask_hint and not msg:
        msg = t("hint_request", L)
    if msg:
        history = [{"role": m["role"], "content": m["content"]} for m in ss.chat]
        out = svc.tutor(ex, sid, msg, history, ss.hint_level)
        ss.chat += [{"role": "student", "content": msg}, {"role": "tutor", "content": out["message"], "act": out.get("act")}]
        if out.get("act") != "confirm":
            ss.hint_level = min(3, ss.hint_level + 1)
        st.rerun()
    prog = svc.progress(sid)
    if prog and prog.get("attempts"):
        st.caption(f"{prog.get('successes', 0)} {t('successes', L)} · {prog.get('attempts', 0)} {t('attempts', L)}")


# ------------------------------------------------------------------------------------------------------------- teacher
def teacher_space():
    code = os.environ.get("MTAI_TEACHER_CODE")
    if code and not ss.teacher_ok:
        entered = st.text_input(t("teacher_code", L), type="password", key="teacher_code")
        if entered and entered == code:
            ss.teacher_ok = True
            st.rerun()
        return
    lang = "en" if L == "en" else "fr"
    bank = svc.banks[lang]
    queue = svc.validation_queue(lang)
    groups = svc.classroom.all_groups()
    st.markdown(f'<p class="mt-title">{t("teacher_title", L)}</p><p class="mt-lead">{t("teacher_lead", L)}</p>', unsafe_allow_html=True)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(t("bank_size", L), bank.count())
    k2.metric(t("validation_queue", L), len(queue))
    k3.metric(t("group_count", L), len(groups))
    k4.metric(t("student_count", L), len({s for g in groups.values() for s in g["students"]}))
    tabs = st.tabs([":material/fact_check: " + t("validation_queue", L), ":material/groups: " + t("classes", L),
                    ":material/picture_as_pdf: " + t("export", L), ":material/monitoring: " + t("progress", L),
                    ":material/inventory_2: " + t("bank_tab", L), ":material/verified: " + t("console", L)])
    servable = [i for i in bank.items if not i.get("rejected")]
    with tabs[0]:
        validation_tab(bank, queue)
    with tabs[1]:
        classes_tab(servable)
    with tabs[2]:
        export_tab(servable)
    with tabs[3]:
        progress_tab()
    with tabs[4]:
        rows = [{t("section", L): section_name(s, L), t("topic", L): tp, "FR": svc.banks["fr"].count(s, tp), "EN": svc.banks["en"].count(s, tp)}
                for s, tp in svc.couples()]
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    with tabs[5]:
        console_tab()


def validation_tab(bank, queue):
    if not queue:
        st.info(t("queue_empty", L))
    for it in queue[:15]:
        bid = it["bank_id"]
        with st.expander(f"{section_name(it.get('section'), L)} · {it.get('topic', '')[:60]} · {it.get('tier')}"):
            st.markdown(statement(it))
            show_figures(it, 420)
            new = st.text_area("LaTeX", it.get("exercise_statement", ""), height=170, key=f"ed_{bid}")
            c1, c2, c3 = st.columns(3)
            if c1.button(t("accept", L), key=f"ok_{bid}", icon=":material/check:", width="stretch"):
                teacher_tools.accept(bank, bid, sid)
                st.rerun()
            if c2.button(t("save_edit", L), key=f"sv_{bid}", icon=":material/edit:", width="stretch") and new != it.get("exercise_statement"):
                r = teacher_tools.edit(bank, bid, sid, new)
                if r.get("tier") != "teacher_validated":
                    st.warning(t("edit_not_validated", L, why=r["edit_check"]))
                else:
                    st.rerun()
            if c3.button(t("reject", L), key=f"rj_{bid}", icon=":material/close:", width="stretch"):
                teacher_tools.reject(bank, bid, sid)
                st.rerun()


def pick_items(servable, key):
    label = {i["bank_id"]: f"{i.get('topic', '')[:48]} · {i.get('tier')} · {i['bank_id'][:6]}" for i in servable}
    return st.multiselect(t("exercises", L), list(label), format_func=label.get, key=key)


def classes_tab(servable):
    classroom = svc.classroom
    c1, c2 = st.columns(2)
    name = c1.text_input(t("group", L), key="grp_name")
    students = c2.text_input(t("students_list", L), key="grp_students")
    if st.button(t("create_group", L), key="create_group", icon=":material/group_add:") and name.strip():
        gid = next((g["id"] for g in classroom.all_groups().values() if g["name"] == name.strip()), None) or classroom.create_group(name)
        classroom.add_students(gid, students)
    groups = classroom.all_groups()
    if groups:
        st.dataframe(pd.DataFrame([{t("group", L): g["name"], t("students_list_short", L): ", ".join(g["students"]),
                                    t("assignments_short", L): len(g["assignments"])} for g in groups.values()]),
                     width="stretch", hide_index=True)
    st.divider()
    pick = pick_items(servable, "pick_items")
    a1, a2 = st.columns(2)
    target = a1.selectbox(t("group", L), list(groups) or ["—"], format_func=lambda g: groups[g]["name"] if g in groups else g, key="asg_grp")
    due = a2.text_input(t("due", L), key="asg_due")
    if st.button(t("assign", L), key="assign", icon=":material/send:") and pick and target in groups:
        svc.assign_items(target, [i for i in servable if i["bank_id"] in pick], note=f"{t('due', L)} {due}" if due else "")
        st.success(f"{len(pick)} → {groups[target]['name']}")


def export_tab(servable):
    pick = pick_items(servable, "export_items")
    solutions = st.toggle(t("with_solutions", L), key="exp_sol")
    chosen = [i for i in servable if i["bank_id"] in pick]
    if not chosen:
        return
    e1, e2 = st.columns(2)
    e1.download_button("LaTeX (.zip)", teacher_tools.export_latex(chosen, with_solutions=solutions).read_bytes(),
                       file_name="exercices_latex.zip", icon=":material/folder_zip:", width="stretch")
    if e2.button("PDF", icon=":material/picture_as_pdf:", width="stretch", key="make_pdf"):
        r = teacher_tools.export_pdf(chosen, with_solutions=solutions)
        if r["pdf"]:
            st.download_button("exercices.pdf", Path(r["pdf"]).read_bytes(), file_name="exercices.pdf")
        else:
            st.warning(r["note"])


def progress_tab():
    c1, c2 = st.columns(2)
    who = c1.text_input(t("student_id", L), value=sid, key="teacher_sid")
    section = c2.selectbox(t("section", L), sorted({s for s, _ in svc.couples()}), key="mastery_sec", format_func=lambda s: section_name(s, L))
    report = svc.mastery(who, section)
    st.dataframe(pd.DataFrame([{t("topic", L): r["skill"], t("mastery", L): r["mastery"]} for r in report]), width="stretch", hide_index=True,
                 column_config={t("mastery", L): st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.2f")})


def console_tab():
    ex = ss.exercise
    if not (ex and ex.get("record")):
        st.info(t("no_exercise", L))
        return
    rec = ex["record"]
    st.dataframe(pd.DataFrame([{"provenance": ex.get("provenance"), "tier": rec.get("tier"), "family": rec.get("family"),
                                "attempts": rec.get("generation_attempts")}]), width="stretch", hide_index=True)
    gates = (rec.get("verification_detail") or {}).get("gates") or []
    if gates:
        heading(t("gates", L))
        st.dataframe(pd.DataFrame([{"gate": g.get("name"), "ok": g.get("ok"), "score": g.get("score")} for g in gates]),
                     hide_index=True, width="stretch")
    for e in ss.last_events:
        st.text(("✗ " if e.get("error") else "✓ ") + f"[{e.get('stage')}] {e.get('msg')}")


if role == "student":
    student_space()
else:
    teacher_space()
