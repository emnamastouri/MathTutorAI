"""Re-export of the runtime grader (mtai/mathgrade.py) so evaluation scripts and the app share ONE implementation."""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from mtai.mathgrade import *  # noqa: F401,F403,E402
from mtai.mathgrade import _parse_expr, _to_number, _split_top, _with_timeout  # noqa: F401,E402
