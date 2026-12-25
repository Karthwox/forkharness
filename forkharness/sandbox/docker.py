"""Docker sandbox: one long-lived container with no network; each test runs via docker exec."""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import tempfile
import threading
import uuid
from pathlib import Path

from .base import ExecResult


class DockerSandbox:
    """One long-lived container (no network); each test runs via `docker exec`.

    The host scratch folder is bind-mounted at /work. Works with Docker
    Desktop on Windows (WSL2 backend) and with Docker or Podman on Linux.
    """

    def __init__(self, image: str = "python:3.12-slim", memory: str = "1g",
                 docker: str = "docker", scratch: str | Path | None = None, network: bool = False):
        if network:
            raise ValueError("network access in the sandbox is not supported")
        self.docker = docker
        self.image = image
        self.memory = memory
        self.scratch = Path(scratch or tempfile.mkdtemp(prefix="forkharness_sbx_")).resolve()
        self.scratch.mkdir(parents=True, exist_ok=True)
        self.name = f"forkharness-{uuid.uuid4().hex[:8]}"
        self._started = False

    def start(self) -> None:
        cmd = [self.docker, "run", "-d", "--rm", "--init", "--name", self.name,
               "--network", "none", "--memory", self.memory, "--pids-limit", "256",
               "-v", f"{self.scratch}:/work", "-w", "/work", self.image,
               "sleep", "infinity"]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            raise RuntimeError(f"could not start sandbox container: {p.stderr.strip()}")
        self._started = True

    def stop(self) -> None:
        if self._started:
            subprocess.run([self.docker, "rm", "-f", self.name], capture_output=True)
            self._started = False
            shutil.rmtree(self.scratch, ignore_errors=True)

    def run_python(self, code: str, timeout: int = 30) -> ExecResult:
        # The file is named from a hash of its code, so the traceback the model reads is the
        # same every time the same code runs (a random name would leak into the prompt), and
        # Python can still show the failing source line. Files stay until stop(): another run
        # of identical code may be reading the same file.
        fname = hashlib.sha256(code.encode("utf-8")).hexdigest()[:12] + ".py"
        path = self.scratch / fname
        if not path.exists():
            # written under another name first: a parallel run of the same code must not see half a file
            tmp = path.with_suffix(f".tmp{os.getpid()}_{threading.get_ident()}")
            tmp.write_text(code, encoding="utf-8")
            try:
                tmp.replace(path)
            except PermissionError:           # Windows: another thread is already running the same file
                if not path.exists():
                    raise
                tmp.unlink(missing_ok=True)
        try:
            p = subprocess.run(
                [self.docker, "exec", "-e", "PYTHONHASHSEED=0", self.name, "timeout", "-s", "KILL",
                 str(timeout), "python", "-X", "dev", f"/work/{fname}"],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=timeout + 15)
            timed_out = p.returncode in (124, 137)
            return ExecResult(p.returncode == 0, p.stdout, p.stderr if not timed_out else
                              (p.stderr + "\nTimeoutError: test run exceeded time limit").strip(),
                              timed_out)
        except subprocess.TimeoutExpired:
            return ExecResult(False, "", "TimeoutError: test run exceeded time limit", True)

    def describe(self) -> dict:
        return {"kind": "docker", "image": self.image, "memory": self.memory, "network": "none"}

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()
