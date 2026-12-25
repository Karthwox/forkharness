"""Run the agent's code. Docker by default; a plain subprocess for quick local tests."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ExecResult:
    success: bool
    stdout: str
    stderr: str
    timed_out: bool = False


class DockerSandbox:
    """One long-lived container (no network); each test runs via `docker exec`.

    The host scratch folder is bind-mounted at /work. Works with Docker
    Desktop on Windows (WSL2 backend) and with Docker or Podman on Linux.
    """

    def __init__(self, image: str = "python:3.12-slim", memory: str = "1g",
                 docker: str = "docker", scratch: str | Path | None = None):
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

    def run_python(self, code: str, timeout: int = 30) -> ExecResult:
        fname = f"{uuid.uuid4().hex[:10]}.py"
        path = self.scratch / fname
        path.write_text(code, encoding="utf-8")
        try:
            p = subprocess.run(
                [self.docker, "exec", "-e", "PYTHONHASHSEED=0", self.name, "timeout", "-s", "KILL", str(timeout),
                 "python", "-X", "dev", f"/work/{fname}"],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=timeout + 15)
            timed_out = p.returncode in (124, 137)
            return ExecResult(p.returncode == 0, p.stdout, p.stderr if not timed_out else
                              (p.stderr + "\nTimeoutError: test run exceeded time limit").strip(),
                              timed_out)
        except subprocess.TimeoutExpired:
            return ExecResult(False, "", "TimeoutError: test run exceeded time limit", True)
        finally:
            try:
                path.unlink()
            except OSError:
                pass

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()


class LocalSandbox:
    """No isolation: runs code with this Python. For harness tests only."""

    def __init__(self, **_):
        self.scratch = Path(tempfile.mkdtemp(prefix="forkharness_local_"))

    def start(self) -> None:
        pass

    def stop(self) -> None:
        shutil.rmtree(self.scratch, ignore_errors=True)

    def run_python(self, code: str, timeout: int = 30) -> ExecResult:
        path = self.scratch / f"{uuid.uuid4().hex[:10]}.py"
        path.write_text(code, encoding="utf-8")
        try:
            p = subprocess.run([sys.executable, "-X", "dev", str(path)], capture_output=True,
                               text=True, encoding="utf-8", errors="replace", timeout=timeout,
                               cwd=self.scratch, env={**os.environ, "PYTHONHASHSEED": "0"})
            return ExecResult(p.returncode == 0, p.stdout, p.stderr)
        except subprocess.TimeoutExpired:
            return ExecResult(False, "", "TimeoutError: test run exceeded time limit", True)
        finally:
            path.unlink(missing_ok=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stop()


def make_sandbox(kind: str, **kw):
    if kind == "docker":
        return DockerSandbox(**kw)
    if kind == "local":
        return LocalSandbox()
    raise ValueError(f"unknown sandbox kind {kind!r}")
