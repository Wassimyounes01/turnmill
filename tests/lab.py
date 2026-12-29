"""A scratch Hermes worker for the long-conversation experiment."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import tempfile
import threading

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
from hermes_check import MODEL, URL, install


def environment(home, python):
    # No caller profile, API settings or credentials are inherited.
    env = {k: os.environ[k] for k in ("SystemRoot", "WINDIR", "SystemDrive") if k in os.environ}
    for k in ("USERPROFILE", "HOME", "HERMES_HOME", "HERMES_RUNTIME_DIR", "APPDATA", "LOCALAPPDATA",
              "TEMP", "TMP", "XDG_CONFIG_HOME", "XDG_CACHE_HOME"):
        env[k] = str(home)
    root = Path(os.getenv("SystemRoot", "/usr"))
    env.update(PATH=os.pathsep.join([str(python.parent), str(root / ("System32" if os.name == "nt" else "bin"))]),
               HERMES_DISABLE_LAZY_INSTALLS="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", DO_NOT_TRACK="1", CUDA_VISIBLE_DEVICES="-1", HERMES_QUIET="1")
    return env


class Channel:
    def __init__(self, proc):
        self.proc = proc
        self.responses = queue.SimpleQueue()
        self.pump = threading.Thread(target=self._read, name="test-archive-reader", daemon=True)
        self.pump.start()

    def _read(self):
        try:
            for line in self.proc.stdout:
                if line.startswith("STUDY "):
                    self.responses.put(line[6:])
        finally:
            self.responses.put(None)

    def send(self, message):
        self.proc.stdin.write(json.dumps(message, ensure_ascii=True, allow_nan=False) + "\n")
        self.proc.stdin.flush()

    def get(self, kind):
        try:
            line = self.responses.get(timeout=300 if kind == "input" else 60)
        except queue.Empty:
            raise TimeoutError("The test worker did not respond.") from None
        if line is None:
            raise RuntimeError("Hermes worker stopped. Check the revision and offline integration test.")
        data = json.loads(line)
        if data.pop("kind") != kind:
            raise RuntimeError("Unexpected worker message.")
        return data

    def read(self, name, args):
        self.send({"name": name, "params": args})
        return self.get("answer")


@contextmanager
def worker(source, packages, case, seed, *, python=None, native=False, summary=None):
    if sys.flags.optimize:
        raise RuntimeError("Run the verification suite without Python optimization.")
    python = Path(python or sys.executable).absolute()
    source = Path(source).resolve(strict=True)
    packages = Path(packages).resolve(strict=True)
    config = {"seed": seed, "case": case, "native": native}
    if summary is not None:
        config["summary"] = summary
    with tempfile.TemporaryDirectory(prefix="turnmill-check-") as tmp:
        home = Path(tmp).resolve()
        install.install(home, source, MODEL, URL, fresh=True)
        cmd = [str(python), "-IBS", "-X", "utf8", str(BASE / "hermes_check.py"),
               "--source", str(source), "--packages", str(packages), "--child", "--experiment"]
        with subprocess.Popen(cmd, cwd=home, env=environment(home, python), stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding="utf-8") as proc:
            channel = Channel(proc)
            try:
                channel.send(config)
                data = channel.get("input")
                assert data["originals"] == data["rows"] and data["sid"] == f"sample-{seed}"
                assert bool(data["summary_input"]) == native
                yield data, channel
                channel.send({"close": True})
                if proc.wait(timeout=60):
                    raise RuntimeError("Archive worker failed its shutdown checks.")
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=15)
                channel.pump.join(timeout=5)
        install.verify(home)
        install.remove(home)
        assert not (home / install.RECEIPT).exists()
