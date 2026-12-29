"""Entry for the generated single-file plugin. All Hermes imports are lazy."""

import hashlib
import os
from pathlib import Path

from .pins import FILES
from .pressure import PressureMixin, _line_attach
from .adapter import TurnmillMixin


def compatible(root):
    for relative, expected in FILES.items():
        f = root / relative
        if f.resolve(strict=True) != f or not f.is_file():
            return False
        actual = hashlib.sha256(f.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        if actual != expected:
            return False
    return True


def register(ctx):
    # The loader also scans for exported engine classes. Declining registration
    # must leave none behind, including imported built-in engine classes.
    if os.environ.get("HERMES_SAFE_MODE", "").strip().lower() in ("1", "true", "yes", "on"):
        return
    try:
        from agent import context_compressor as cc
        from agent.context_engine.contract import OwnerRole
        from hermes_cli.plugin_isolation import isolation_mode, ISOLATION_IN_PROCESS
        if os.environ.get("HERMES_PLUGIN_HOST_PROCESS") == "1" or isolation_mode() != ISOLATION_IN_PROCESS:
            return
        if not compatible(Path(cc.__file__).resolve(strict=True).parents[1]):
            return
    except (ImportError, OSError, ValueError, AttributeError, RuntimeError):
        return

    class Turnmill(TurnmillMixin, PressureMixin, cc.ContextCompressor):
        _target_url = TARGET_URL
        _target_model = TARGET_MODEL

        @property
        def name(self):
            return "turnmill"

        def bind_host(self, host):
            stock = host.stock_compressor()
            if type(stock) is not cc.ContextCompressor:
                return
            vars(self).update(vars(stock))
            self._speed_host = host
            self._limit_expansion = self._speed_bound = host.owner().role == OwnerRole.PRIMARY
            self._turnmill_on = bool(self._speed_bound and self.abort_on_summary_failure)
            if INCLUDE_LINES:
                _line_attach(self)

    ctx.register_context_engine(Turnmill(model="", quiet_mode=True, abort_on_summary_failure=True))


# Local configuration is filled only in the installed copy.
TARGET_MODEL = None
TARGET_URL = None
INCLUDE_LINES = False
