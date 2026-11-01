"""Streamlit entry point (use this as "Main file path" on Streamlit Community Cloud).

Copies optional Streamlit secrets (MTAI_*) into environment variables, then runs app/streamlit_ui.py.
Provider selection (see src/llm/provider.py::provider_mode):
    MTAI_PROVIDER=local  GPU + transformers      MTAI_PROVIDER=api  + MTAI_API_BASE/MTAI_API_KEY
    nothing set on a CPU-only host -> automatic CPU demo mode (clearly labelled in the UI).
"""
import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for p in (ROOT, ROOT / "app", ROOT / "core"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

try:
    import streamlit as st
    for key in ("MTAI_PROVIDER", "MTAI_API_BASE", "MTAI_API_KEY", "MTAI_MODEL_ID", "MTAI_LANG", "HF_TOKEN"):
        if key not in os.environ and key in st.secrets:
            os.environ[key] = str(st.secrets[key])
except Exception:        # no secrets file configured: defaults apply
    pass

runpy.run_path(str(ROOT / "app" / "streamlit_ui.py"), run_name="__main__")
