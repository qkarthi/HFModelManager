"""Runs one MLX model at a time using mlx_lm.server."""
import atexit
import json
import os
import re
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path


class RunError(Exception):
    pass


class ModelRunner:
    def __init__(self, server, port, log_file):
        self.server = Path(server)
        self.port = port
        self.log_file = Path(log_file)
        self.url = f"http://127.0.0.1:{port}"
        self._lock = threading.RLock()
        self._proc = None
        self._state = {"status": "stopped", "path": None, "name": None, "error": None}
        atexit.register(self.stop)

    def state(self):
        with self._lock:
            if self._proc and self._proc.poll() is not None:
                self._fail(self._proc)
            return dict(self._state, api_url=self.url + "/v1")

    def start(self, path, name):
        if not self.server.exists():
            raise RunError("MLX is not installed. Run: python3 -m venv .venv-mlx && .venv-mlx/bin/pip install mlx-lm")
        with self._lock:
            if self._state["path"] == str(path) and self.state()["status"] in ("starting", "running"):
                return
            self.stop()
            with socket.socket() as s:
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                try:
                    s.bind(("127.0.0.1", self.port))
                except OSError:
                    raise RunError(f"Port {self.port} is used by another program. Stop it, or set MLX_PORT.") from None
            with open(self.log_file, "wb") as log:
                self._proc = subprocess.Popen(
                    [self.server, "--model", path, "--host", "127.0.0.1", "--port", str(self.port),
                     "--max-tokens", "2048", "--allowed-origins", self.url],
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                    env={**os.environ, "HF_HUB_OFFLINE": "1"},
                )
            self._state = {"status": "starting", "path": str(path), "name": name, "error": None}
            threading.Thread(target=self._wait_until_ready, args=(self._proc,), daemon=True).start()

    def stop(self):
        with self._lock:
            proc, self._proc = self._proc, None
            self._state = {"status": "stopped", "path": None, "name": None, "error": None}
            if proc and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()

    def chat(self, body, timeout=300):
        """Send a chat request and return the open response."""
        request = urllib.request.Request(
            self.url + "/v1/chat/completions", json.dumps(body).encode(),
            {"Content-Type": "application/json"})
        return urllib.request.urlopen(request, timeout=timeout)

    def _wait_until_ready(self, proc):
        # The server answers before the model has loaded, and stays up if loading
        # fails, so only a real reply shows that it works.
        while proc.poll() is None:
            try:
                with self.chat({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 1}):
                    pass
            except urllib.error.HTTPError:
                break
            except OSError:  # not listening yet
                time.sleep(0.3)
                continue
            with self._lock:
                if self._proc is proc:
                    self._state["status"] = "running"
            return
        with self._lock:
            self._fail(proc)

    def _fail(self, proc):
        if self._proc is not proc:
            return  # stopped or replaced meanwhile
        try:
            log = self.log_file.read_text(errors="replace")
        except OSError:
            log = ""
        reasons = re.findall(r"^[\w.]*(?:Error|Exception): .+", log, re.M)
        name, path = self._state["name"], self._state["path"]
        self.stop()
        self._state = {
            "status": "error", "path": path, "name": name,
            "error": (reasons[-1][:300] if reasons else "The model server stopped.") + f" Details: {self.log_file}",
        }
