"""The baseline answer checker (``coordinator.check_answer``) run in a child process with a hard time limit.

SymPy operations that time out inside a thread keep running (a thread cannot be killed); in a long evaluation they pile up
and starve the process.  Here a call that exceeds ``limit``
seconds kills the child and returns None (indeterminate); the count is reported.
"""
import multiprocessing as mp
import sys
from pathlib import Path

CORE = str(Path(__file__).resolve().parents[1] / "core")


def _worker(conn, core_dir):
    sys.path.insert(0, core_dir)
    from sympy_engine import SymPyVerifier, verify_student_answer
    while True:
        job = conn.recv()
        if job is None:
            return
        expected, checks, complex_mode, msg = job
        try:
            res = verify_student_answer(SymPyVerifier(), msg, expected=expected, checks=checks, complex_mode=complex_mode)
            conn.send(res.get("ok"))
        except Exception:
            conn.send(None)


class BaselineChecker:
    """Same inputs and verdict as ``coordinator.check_answer(record, msg)[0]``."""

    def __init__(self, limit: float = 30.0):
        self.limit, self.proc, self.conn, self.timeouts, self.calls = limit, None, None, 0, 0

    def _start(self):
        self.conn, child = mp.Pipe()
        self.proc = mp.Process(target=_worker, args=(child, CORE), daemon=True)
        self.proc.start()

    def __call__(self, record: dict, msg: str):
        self.calls += 1
        if self.proc is None or not self.proc.is_alive():
            self._start()
        checks = (record.get("mathematical_skeleton", {}) or {}).get("checks") or record.get("checks") or []
        self.conn.send((record.get("ground_truth", ""), checks, record.get("family") == "complex", msg))
        if self.conn.poll(self.limit):
            return self.conn.recv()
        self.proc.kill()
        self.proc.join(5)
        self.proc, self.timeouts = None, self.timeouts + 1
        return None

    def close(self):
        if self.proc is not None and self.proc.is_alive():
            self.conn.send(None)
            self.proc.join(5)
