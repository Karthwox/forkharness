"""Local subprocess sandbox, for machines without Docker (Google Colab) and for harness tests.

Options (all optional):
  run_as:    a user name; when the harness runs as root (Colab), the code runs as this user, so it
             cannot write outside the scratch folder or read root-only files (e.g. a mounted Drive).
  memory_mb: address-space limit for the code, so a runaway answer cannot take the machine down.
  scratch:   folder for the code files (default: <tmp>/forkharness_local).
The whole process group is killed on timeout. There is no network isolation.
"""
from __future__ import annotations

import hashlib
import os
import signal
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

from .base import ExecResult


class LocalSandbox:
    def __init__(self, run_as: str | None = None, memory_mb: int | None = None,
                 scratch: str | None = None, **_):
        self.scratch = Path(scratch) if scratch else Path(tempfile.gettempdir()) / "forkharness_local"
        self.scratch.mkdir(parents=True, exist_ok=True)   # fixed, so paths (and tracebacks) repeat
        self.memory_mb = memory_mb
        self.run_as = run_as
        self._ids = None
        if run_as and os.name == "posix" and os.geteuid() == 0:
            import pwd
            pw = pwd.getpwnam(run_as)
            self._ids = (pw.pw_uid, pw.pw_gid)
            os.chmod(self.scratch, 0o1777)
            for d in [self.scratch.resolve(), *self.scratch.resolve().parents]:
                if not os.stat(d).st_mode & 0o001:
                    raise ValueError(f"sandbox scratch {self.scratch}: {d} is not open to user {run_as}; "
                                     f"use a scratch folder under /tmp")

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass   # the folder is shared by every local sandbox on this machine; files are tiny

    def _preexec(self):
        mem, ids = self.memory_mb, self._ids

        def f():
            os.setsid()
            if mem:
                import resource
                lim = mem * 1024 * 1024
                resource.setrlimit(resource.RLIMIT_AS, (lim, lim))
            if ids:
                os.setgroups([])
                os.setgid(ids[1])
                os.setuid(ids[0])
        return f if os.name == "posix" else None

    def run_python(self, code: str, timeout: int = 30) -> ExecResult:
        # Fixed folder + code-hash file name: same code, same traceback (with source lines).
        fname = hashlib.sha256(code.encode("utf-8")).hexdigest()[:12] + ".py"
        path = self.scratch / fname
        if not path.exists():
            # one temp file per thread: parallel rollouts can submit identical code at the same moment
            tmp = path.with_suffix(f".tmp{os.getpid()}_{threading.get_ident()}")
            tmp.write_text(code, encoding="utf-8")
            os.chmod(tmp, 0o644)
            try:
                tmp.replace(path)
            except PermissionError:           # Windows: another thread is already running the same file
                if not path.exists():
                    raise
                tmp.unlink(missing_ok=True)
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONHASHSEED": "0",
               "HOME": str(self.scratch), "LANG": "C.UTF-8"}
        if os.name != "posix":
            env = {**os.environ, **env}
        p = subprocess.Popen([sys.executable, "-X", "dev", str(path)], stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, cwd=self.scratch, env=env, preexec_fn=self._preexec())
        try:
            out, err = p.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            if os.name == "posix":
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            else:
                p.kill()
            p.communicate()
            return ExecResult(False, "", "TimeoutError: test run exceeded time limit", True)
        dec = lambda b: b.decode("utf-8", errors="replace")
        return ExecResult(p.returncode == 0, dec(out), dec(err))

    def describe(self) -> dict:
        return {"kind": "local", "isolation": f"user {self.run_as}" if self._ids else "none",
                "memory_mb": self.memory_mb, "python": sys.version.split()[0]}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stop()
