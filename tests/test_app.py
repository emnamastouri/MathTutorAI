"""Headless test of the Streamlit app (demo provider, torch blocked = CPU host).   python tests/test_app.py"""
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
os.environ["MTAI_OFFLINE"] = "1"
os.environ["MTAI_BANK_DIR"] = tempfile.mkdtemp()


class _Block:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in ("torch", "transformers", "bitsandbytes"):
            raise ImportError("blocked: " + name)


sys.meta_path.insert(0, _Block())
from streamlit.testing.v1 import AppTest  # noqa: E402

at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=300).run()
assert not at.exception, [e.value for e in at.exception]
print("boot ok; tabs:", len(at.tabs))

# Bac mode: get an exercise, then answer in a sentence
at.button(key="get_exercise").click().run()
assert not at.exception, [e.value for e in at.exception]
page = " ".join(m.value for m in at.markdown)
assert "mt-pill" in page
for forbidden in ("Voir le corrigé", "Show the worked solution"):
    assert forbidden not in page and all(forbidden not in e.label for e in list(at.expander) + list(at.status))
at.chat_input[0].set_value("Je ne sais pas par où commencer").run()
assert not at.exception, [e.value for e in at.exception]
msgs = [m for m in at.chat_message]
print("chat messages after 1 turn:", len(msgs))
assert len(msgs) == 2

# switch to English and ask in English
at.radio(key="lang").set_value("en").run()
at.chat_input[0].set_value("I am stuck, can you give me a hint?").run()
assert not at.exception, [e.value for e in at.exception]
print("chat messages after 2 turns:", len(at.chat_message))

# Free-problem mode with a given reference
at.radio(key="mode").set_value("free").run()
at.text_area(key="free_problem").set_value("Tom has 3 boxes of 12 eggs. He breaks 5. How many eggs are left?").run()
at.text_input(key="ref_answer").set_value("31").run()
at.button(key="start_free").click().run()
assert not at.exception, [e.value for e in at.exception]
at.chat_input[0].set_value("I think it is 31").run()
assert not at.exception, [e.value for e in at.exception]
last = at.chat_message[-1].markdown[0].value
print("free-problem reply:", last)
assert "correct" in last.lower()
print("APP OK")
