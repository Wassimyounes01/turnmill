"""Build, check and reverse a self-contained Hermes profile extension.

This utility never modifies a preexisting configuration. It only creates new
files with exclusive opens and refuses to remove any bytes it cannot reproduce.
"""

from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat

from . import __version__
from .entry import compatible
from .pins import FILES, REVISION

HERE = Path(__file__).resolve().parent
RECEIPT = ".turnmill-install.json"
MANIFEST = b'name: turnmill-lines\nversion: "0.1.0"\ndescription: "Count identical terminal lines with verified recovery."\n'


def route(model, url):
    if type(model) is not str or not re.fullmatch(r"[\w][\w./:+-]{0,126}", model, re.ASCII):
        raise ValueError("use the exact local server model ID without spaces")
    m = re.fullmatch(r"http://127\.0\.0\.1:([1-9][0-9]{0,4})/v1", url)
    if not m or int(m.group(1)) > 65535:
        raise ValueError("use the existing IPv4 loopback endpoint including its port and /v1")


def config(model, url, lines):
    """A complete new local profile, never merged into another profile."""
    route(model, url)
    settings = {
        "model": {"default": model, "base_url": url, "context_length": 98304,
                  "provider": "custom", "api_mode": "chat_completions"},
        "context": {"engine": "turnmill"},
        "compression": {"enabled": True, "tail_mode": "lean", "prepare_ahead": False,
                        "abort_on_summary_failure": True, "checkpoint_required": False,
                        "micro_compact": False, "threshold_tokens": 78000,
                        "protect_first_n": 1, "protect_last_n": 8, "target_ratio": 0.15},
    }
    if lines:
        settings["plugins"] = {"enabled": ["turnmill-lines"]}
    # JSON is a valid YAML document. No serializer, network or extra dependencies.
    return (json.dumps(settings, indent=2) + "\n").encode("utf-8")


def _source(stem):
    return (HERE / (stem + ".py")).read_text("utf-8").strip()


def build(model, url, lines=False):
    route(model, url)
    if type(lines) is not bool:
        raise TypeError("lines must be boolean")
    # Only the single entry file lives beside the plugin. Some hosts execute
    # sibling modules eagerly, including files intended purely as utilities.
    parts = []
    for name in ("entry", "pins", "extract", "directory", "adapter", "pressure"):
        src = "\n".join(x for x in _source(name).splitlines() if not x.startswith("from ."))
        if name == "entry":
            for name_, value, token in (("TARGET_MODEL", model, "None"), ("TARGET_URL", url, "None"),
                                        ("INCLUDE_LINES", lines, "False")):
                key = name_ + " = " + token
                if src.count(key) != 1:
                    raise ValueError("inconsistent bundle source")
                src = src.replace(key, name_ + " = " + repr(value))
        parts.append(src)
    body = ("\n\n\n".join(parts) + "\n").encode("utf-8")
    if b"register_context_engine(" not in body[:8192]:
        raise ValueError("entry exceeds the Hermes discovery window")
    compile(body, "turnmill", "exec")
    files = {"plugins/turnmill/__init__.py": body}
    if lines:
        code = _source("lines")
        pins = "_PINS = {}  # BUNDLE_REVIEWED_HASHES"
        if not FILES or code.count("BUNDLE_ENGINE_SHA") != 1 or code.count(pins) != 1:
            raise ValueError("unverified line plugin source")
        code = code.replace("BUNDLE_ENGINE_SHA", sha256(body).hexdigest()).replace(pins, "_PINS = " + repr(FILES))
        compile(code, "turnmill_lines", "exec")
        files["plugins/turnmill-lines/__init__.py"] = (code + "\n").encode("utf-8")
        files["plugins/turnmill-lines/plugin.yaml"] = MANIFEST
    return files


def _dir(path):
    p = Path(path).expanduser().absolute()
    if not p.is_dir() or p.resolve(strict=True) != p or p.is_symlink() or p.is_junction():
        raise ValueError("use a real directory without links or junctions")
    return p


def check(source):
    if not compatible(_dir(source)):
        raise ValueError("unsupported Hermes sources, expected " + REVISION)
    return len(FILES)


def _receipt(model, url, lines, fresh, new_parent):
    if type(fresh) is not bool or type(new_parent) is not bool:
        raise TypeError("fresh must be boolean")
    return (json.dumps(dict(revision=REVISION, version=__version__, model=model, url=url, lines=lines, fresh=fresh,
                            new_parent=new_parent),
                       sort_keys=True) + "\n").encode()


def _artifacts(model, url, lines, fresh, new_parent):
    files = build(model, url, lines)
    if fresh:
        files["config.yaml"] = config(model, url, lines)
    files[RECEIPT] = _receipt(model, url, lines, fresh, new_parent)
    return files


def _exact(path, data):
    # Never traverse a redirected parent or unlink a changed or multiply-linked file.
    _dir(path.parent)
    info = path.lstat()
    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size != len(data)
            or path.resolve(strict=True) != path or path.read_bytes() != data):
        raise ValueError("file changed, leaving the installation in place")


def install(home, source, model, url, *, lines=False, fresh=False):
    check(source)
    root = _dir(home)
    files = _artifacts(model, url, lines, fresh, not os.path.lexists(root / "plugins"))
    if fresh and any(root.iterdir()):
        raise FileExistsError("an initialized profile must start in an empty directory")
    plugins = root / "plugins"
    if os.path.lexists(plugins):
        _dir(plugins)
    targets = {root / name for name in files}
    folders = {p.parent for p in targets if p.parent != root}
    if any(os.path.lexists(p) for p in targets | folders):
        raise FileExistsError("extension or destination already exists")
    made, created = [], []
    try:
        for folder in (plugins, *sorted(folders)):
            if not (folder == plugins and folder.is_dir()):
                folder.mkdir(mode=0o700)
                made.append(folder)
            _dir(folder)
        for name, data in files.items():
            path = root / name
            _dir(path.parent)
            with path.open("xb") as f:
                created.append((path, data))
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            _exact(path, data)
        return verify(root)
    except Exception:
        for path, data in reversed(created):
            try:
                _exact(path, data)
                path.unlink()
            except (OSError, ValueError):
                pass
        for folder in reversed(made):
            try:
                folder.rmdir()
            except OSError:
                pass
        raise


def verify(home):
    root = _dir(home)
    path = root / RECEIPT
    if (path.is_symlink() or not path.is_file() or path.resolve(strict=True) != path
            or path.stat().st_nlink != 1 or path.stat().st_size > 2048):
        raise ValueError("no intact installation receipt")
    settings = json.loads(path.read_bytes())
    if (type(settings) is not dict or set(settings) != {"revision", "version", "model", "url", "lines", "fresh", "new_parent"}
            or any(type(settings[k]) is not bool for k in ("lines", "fresh", "new_parent"))
            or any(type(settings[k]) is not str for k in ("model", "url"))
            or settings.pop("revision") != REVISION or settings.pop("version") != __version__):
        raise ValueError("use the release that installed this copy")
    files = _artifacts(**settings)
    for name, data in files.items():
        _exact(root / name, data)
    return files


def remove(home):
    root = _dir(home)
    files = verify(root)
    # A pre-existing config is always the operator's. Remove only an opt-in
    # scratch profile config that was created here and still matches exactly.
    names = sorted(files, key=lambda n: (n == RECEIPT, n != "config.yaml", n))
    removed = []
    try:
        for name in names:
            _exact(root / name, files[name])
            (root / name).unlink()
            removed.append(name)
    except Exception:
        unrestored = []
        for name in reversed(removed):
            path = root / name
            try:
                _dir(path.parent)
                with path.open("xb") as f:
                    f.write(files[name])
                    f.flush()
                    os.fsync(f.fileno())
                _exact(path, files[name])
            except (OSError, ValueError):
                unrestored.append(name)
        if unrestored:
            raise RuntimeError("manual recovery required for " + ", ".join(unrestored)) from None
        raise
    for folder in {root / Path(n).parent for n in files if n.startswith("plugins/")}:
        try:
            folder.rmdir()
        except OSError:
            pass  # Never remove extra files or a generated bytecode cache.
    if json.loads(files[RECEIPT])["new_parent"]:
        try:
            (root / "plugins").rmdir()
        except OSError:
            pass
    return len(files)
