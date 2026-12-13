"""Run untrusted, model-generated Python in a subprocess with resource limits.

This is a best-effort sandbox (timeouts, memory/CPU/file-size limits, temp dir, scrubbed env).
It does NOT block network or filesystem reads. Run the verify stages inside a container, e.g.
    docker run --rm --network none -v $PWD:/w -w /w python:3.12 ...
"""
import os
import resource
import signal
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path


@dataclass
class RunResult:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out


def _limits(mem_mb: int, cpu_s: int):
    def apply():
        os.setsid()
        resource.setrlimit(resource.RLIMIT_AS, (mem_mb << 20, mem_mb << 20))
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s))
        resource.setrlimit(resource.RLIMIT_FSIZE, (10 << 20, 10 << 20))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    return apply


def run(files: dict[str, str], args: list[str], timeout: float = 10.0,
        mem_mb: int = 1024) -> RunResult:
    """Write `files` into a fresh temp dir and run `python <args>` there."""
    with tempfile.TemporaryDirectory(prefix="sbx_") as tmp:
        for name, content in files.items():
            Path(tmp, name).write_text(content)
        env = {"PATH": "/usr/bin:/bin", "HOME": tmp, "PYTHONHASHSEED": "0",
               "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1"}
        proc = subprocess.Popen(
            [sys.executable, *args], cwd=tmp, env=env,
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            preexec_fn=_limits(mem_mb, int(timeout) + 1), text=True,
        )
        try:
            out, err = proc.communicate(timeout=timeout)
            return RunResult(proc.returncode, out[-20000:], err[-20000:], False)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            out, err = proc.communicate()
            return RunResult(-9, out[-20000:], err[-20000:], True)


def run_program(code: str, timeout: float = 10.0) -> RunResult:
    return run({"main.py": code}, ["main.py"], timeout=timeout)


def run_pytest(solution: str, tests: str, timeout: float = 15.0) -> RunResult:
    return run(
        {"solution.py": solution, "test_solution.py": tests},
        ["-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "test_solution.py"],
        timeout=timeout,
    )
