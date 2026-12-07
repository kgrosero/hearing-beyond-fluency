"""Start a vLLM OpenAI-compatible server as a subprocess inside a GPU job and wait for it.

    with VLLMServer("openai/gpt-oss-120b", ["--tensor-parallel-size", "2"], served_name="gpt-4o") as srv:
        srv.base_url  # http://127.0.0.1:<port>/v1

Server logs go to <log_dir>/vllm_<name>_<port>.log. Each job picks a free port, so several
servers can share a node.
"""
from __future__ import annotations

import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class VLLMServer:
    def __init__(self, model: str, args: list[str] | None = None, served_name: str | None = None,
                 log_dir: str | os.PathLike = "logs", timeout: int = 1500, port: int | None = None,
                 gpus: str | None = None, stall_timeout: int = 420):
        self.model, self.args = model, list(args or [])
        self.served_name = served_name or model
        self.port = port or free_port()
        self.timeout = timeout
        self.gpus = gpus
        self.stall_timeout = stall_timeout
        tag = (self.served_name.replace("/", "_"))
        job = os.environ.get("SLURM_JOB_ID", "local")
        self.log_path = Path(log_dir) / f"vllm_{tag}_{job}_{self.port}.log"
        self.proc = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def start(self):
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        exe = shutil.which("vllm") or str(Path(sys.executable).with_name("vllm"))
        cmd = [exe, "serve", self.model, "--host", "127.0.0.1", "--port", str(self.port),
               "--served-model-name", self.served_name, *self.args]
        env = dict(os.environ)
        if self.gpus is not None:
            env["CUDA_VISIBLE_DEVICES"] = self.gpus
        print(f"[vllm] {' '.join(cmd)}\n[vllm] log: {self.log_path}", flush=True)
        self._log = open(self.log_path, "w")
        self.proc = subprocess.Popen(cmd, stdout=self._log, stderr=subprocess.STDOUT, env=env,
                                     start_new_session=True)
        t0 = time.time()
        last_size, last_change = -1, time.time()
        while time.time() - t0 < self.timeout:
            # TP>1 vLLM can hang silently in NCCL init on some nodes (right after "vLLM is using nccl");
            # fail fast if the log stops growing.
            size = self.log_path.stat().st_size if self.log_path.exists() else 0
            if size != last_size:
                last_size, last_change = size, time.time()
            elif time.time() - last_change > self.stall_timeout:
                self.stop()
                raise TimeoutError(f"vLLM startup stalled for {self.stall_timeout}s (NCCL hang?) on "
                                   f"{os.uname().nodename}; see {self.log_path}")
            if self.proc.poll() is not None:
                raise RuntimeError(f"vLLM server exited with {self.proc.returncode}; see {self.log_path}:\n"
                                   + self.tail())
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=5) as r:
                    if r.status == 200:
                        print(f"[vllm] ready after {time.time() - t0:.0f}s on port {self.port}", flush=True)
                        return self
            except Exception:
                pass
            time.sleep(5)
        self.stop()
        raise TimeoutError(f"vLLM server not ready after {self.timeout}s; see {self.log_path}")

    def tail(self, n: int = 40) -> str:
        try:
            return "".join(open(self.log_path, errors="replace").readlines()[-n:])
        except OSError:
            return ""

    def metric(self, name: str) -> float:
        """Sum of a Prometheus counter on /metrics (e.g. 'vllm:request_success_total')."""
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/metrics", timeout=10) as r:
            text = r.read().decode()
        total = 0.0
        for line in text.splitlines():
            if line.startswith(name) and not line.startswith("#"):
                total += float(line.rsplit(" ", 1)[-1])
        return total

    def stop(self):
        if self.proc and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
                self.proc.wait(timeout=60)
            except Exception:
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except Exception:
                    pass
        if getattr(self, "_log", None):
            self._log.close()

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()
