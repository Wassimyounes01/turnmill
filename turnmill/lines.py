"""Identity-only hook and a version-pinned commit scope and row builder for a verified primary.
Only new successful local terminal outputs. No writes, HTTP, cross-turn cache or re-execution.
"""
import hashlib
import itertools
import json
import os
import re
import sys
from pathlib import Path

_PINS = {}  # BUNDLE_REVIEWED_HASHES
_ENGINE = "BUNDLE_ENGINE_SHA"
_PREFIX = "[identical line x"
_COUNT = re.compile(r"^\[identical line x([1-9][0-9]{0,4}) total\] $")
_END = "[end of identical lines]"
_REPEAT = "duplicate"
_FORMAT = ("[identical line xN total] represents N consecutive copies including the one shown. "
           "The 'duplicate' placeholders and the end marker keep the original line numbers. "
           "All other lines are literal. Ranges below are one-based and inclusive.")
_MIN_RUN = 4
_MAX = 50_000
_MAX_WIRE = 60_000
_PIECES = re.compile(r"[0-9]{1,3}|[^ 0-9]+")
_MIN_SAVING = 128


def _decode_runs(body):
    """Only accept reference ranges that cover exactly their own continuation lines."""
    rows = body.split("\n")
    if len(rows) > 4000:
        return None
    recovered = []
    runs = []
    i = 0
    size = 0
    while i < len(rows):
        text = rows[i]
        n = 1
        if text.startswith(_PREFIX):
            cut = text.find("] ") + 2
            m = _COUNT.fullmatch(text[:cut])
            if not m:
                return None
            n = int(m[1])
            if (n < _MIN_RUN or i + n > len(rows) or rows[i + n - 1] != _END
                    or any(row != _REPEAT for row in rows[i + 1:i + n - 1])):
                return None
            text = text[cut:]
            if not text.strip():
                return None
            runs.append({"first_line": i + 1, "last_line": i + n, "copies": n})
        if _PREFIX in text or _END in text:
            return None
        size += n * (len(text) + 1)
        if size > _MAX + 1:
            return None
        recovered.extend([text] * n)
        i += n
    if not runs:
        return None
    return "\n".join(recovered), runs


def _dump(body, encoded=False):
    v = {"output": body, "exit_code": 0, "error": None}
    if encoded:
        decoded = _decode_runs(body)
        if not decoded:
            return None
        source, runs = decoded
        v.update(output_format=_FORMAT, original_lines=source.count("\n") + 1, original_characters=len(source),
                 repeated_line_ranges=runs)
    return json.dumps(v, ensure_ascii=False)


def _unpack(value, encoded=False):
    if type(value) is not str or not 1 <= len(value) <= _MAX_WIRE:
        return None
    try:
        doc = json.loads(value)
    except (ValueError, RecursionError):
        return None
    if type(doc) is not dict or type(doc.get("output")) is not str or type(doc.get("exit_code")) is not int:
        return None
    body = doc["output"]
    if len(body) > _MAX or _dump(body, encoded) != value:
        return None
    return body


def expand(value):
    """Restore the canonical JSON exactly. Input and expanded length are bounded independently."""
    body = _unpack(value, True)
    if not body or _PREFIX not in body:
        return None
    restored = _dump(_decode_runs(body)[0])
    return restored if len(restored) <= _MAX_WIRE else None


def _expand_archive(value):
    """Recover only an intact native pageable spill file. Never follow a path in tool text."""
    start = "<tool-result-metadata>\n"
    end = "\n</tool-result-metadata>"
    if len(value) > 24000 or not value.endswith(end + "\n"):
        return None
    _, boundary, rest = value.partition(end + "\n\n")
    body, close, _ = rest.rpartition("\n\n" + start)
    if not boundary or not close or not body or len(body) > 7900:
        return None
    packed = _dump(body, True)
    if not packed or len(packed) > 7900 or len(body) * 2 < len(packed):
        return None
    doc = json.loads(packed)
    doc.pop("output")
    ranges = doc.pop("repeated_line_ranges")
    doc["text_field"] = "output"
    def meta(fields):
        return start + json.dumps(fields, ensure_ascii=False, indent=1, sort_keys=True) + end
    compare = meta(doc) + "\n\n" + body + "\n\n" + meta({"repeated_line_ranges": ranges}) + "\n"
    return expand(packed) if value == compare else None


def expand_stored(value):
    """Recognize the canonical result followed by any native directory hints or live notes."""
    if type(value) is str and value.startswith("<tool-result-metadata>\n"):
        return _expand_archive(value)
    if type(value) is not str or not value.startswith('{"output": ') or len(value) > 1_048_576:
        return None
    try:
        _, end = json.JSONDecoder().raw_decode(value)
    except (ValueError, RecursionError):
        return None
    suffix = value[end:]
    if suffix and not suffix.startswith("\n\n"):
        return None
    restored = expand(value[:end])
    return restored + suffix if restored is not None else None


def _pack(value):
    if (type(value) is not str or not 8192 <= len(value) <= _MAX_WIRE
            or _PREFIX in value or _END in value or "<" in value):
        return None
    # A repeated run of at least four adjacent lines has two identical interior
    # entries even when the envelope shares the first and last lines. This cheap
    # negative check avoids a full JSON round trip for purely distinct logs.
    if not 3 <= value.count("\\n") <= 8000:
        return None
    parts = value.split("\\n")
    if len(set(parts)) == len(parts):
        return None
    try:
        doc = json.loads(value)
    except (ValueError, RecursionError):
        return None
    body = doc.get("output") if type(doc) is dict else None
    if (type(body) is not str or not 8192 <= len(body) <= _MAX or body.count("\n") < 3
            or body.strip() != body or not body.replace("\t", "").replace("\n", "").isprintable()):
        return None
    lines = body.split("\n")
    if len(lines) > 4000 or any(len(line) > 1000 for line in lines):
        return None
    # Even collapsing every duplicate once must be able to meet the wire budget.
    if sum(map(len, set(lines))) > 7900:
        return None
    if _unpack(value) != body:
        return None
    low = body.casefold()
    if any(marker in low for marker in (
        "truncat", "omitted", "redacted", "masked", "full result:", "full output", "cache/pruned/",
        "persisted-output", "untrusted_tool_result", "command interrupted", "sudo", "permission denied",
        "skill_pruned", "command timed out", "traceback (most recent call last)", "password", "secret",
        "authorization:", "api_key", "bearer ", "private key", "-----begin", "access token",
    )):
        return None
    out = []
    size = 0
    removed = 0
    interiors = 0
    for line, run in itertools.groupby(lines):
        n = sum(1 for _ in run)
        if n >= _MIN_RUN and line.strip() and len(line) * (n - 1) > 60:
            # The assumed tokenizer separates fields at ASCII spaces and
            # partitions decimal runs into at most three digits per piece.
            # Discard one field per removed line to allow a join at the edge.
            # Mixed Unicode digits can share a single numeric piece. For any
            # non-ASCII line count space-delimited fields only.
            fields = len(_PIECES.findall(line) if line.isascii() else re.findall(r"[^ ]+", line))
            removed += (n - 1) * max(0, fields - 1)
            interiors += n - 3
            unit = f"{_PREFIX}{n} total] {line}"
            out.append(unit)
            out.extend([_REPEAT] * (n - 2))
            out.append(_END)
            size += len(unit) + len(_END) + n + (n - 2) * len(_REPEAT)
        else:
            out.extend([line] * n)
            size += (len(line) + 1) * n
        if size > 7900:
            return None
    packed = _dump("\n".join(out), True)
    # Hermes applies its canonical repeat stub only to results at or above this length.
    from agent.tool_guardrails import IDENTICAL_RESULT_STUB_MIN_CHARS
    if (not packed or not IDENTICAL_RESULT_STUB_MIN_CHARS <= len(packed) <= 7900
            or len(packed) * 2 > len(value) or len(value) - len(packed) < 4096):
        return None
    # Budget a whole token for each UTF-8 byte, including the range table
    # and every retained line. Only a fixed internal JSON continuation is
    # discounted. The local tokenizer reads its 11 bytes as two tokens.
    # Charge three and leave the first continuation at full byte cost.
    replacement = len(packed.encode("utf-8")) - (len(_REPEAT) + 2 - 3) * interiors
    if removed - replacement < _MIN_SAVING:
        return None
    if expand(packed) != value:
        return None
    return packed


def _files_ok():
    if not _PINS or not re.fullmatch("[0-9a-f]{64}", _ENGINE):
        return False
    from agent import context_compressor
    root = Path(context_compressor.__file__).resolve(strict=True).parents[1]
    target = Path(__file__).resolve(strict=True).parents[1] / "turnmill" / "__init__.py"
    return (target.resolve(strict=True) == target and hashlib.sha256(target.read_bytes()).hexdigest() == _ENGINE
            and all(hashlib.sha256((root / k).read_bytes().replace(b"\r\n", b"\n")).hexdigest() == v for k, v in _PINS.items()))


_ROUTE = None


def _active(session, exact=None):
    from hermes_constants import get_hermes_home
    if _ROUTE is None:
        return False
    home, target, module = _ROUTE
    if Path(get_hermes_home()) != home:
        return False
    mod = sys.modules.get(module)
    return bool(mod and Path(mod.__file__) == target and mod._line_primary(session, exact))


def _select(*, tool_name=None, result=None, args=None, session_id=None, turn_id=None,
          api_request_id=None, tool_call_id=None, task_id=None, status=None, error_type=None, error_message=None, **_):
    if (tool_name != "terminal" or status != "ok" or error_type is not None or error_message is not None
            or type(result) is not str or not 8192 <= len(result) <= _MAX_WIRE
            or type(args) is not dict or not args.keys() <= {"command", "timeout", "workdir", "background"}
            or args.get("background", False) is not False or type(args.get("command")) is not str
            or not args["command"].strip() or len(args["command"]) > 4096
            or not all(type(x) is str and 0 < len(x) <= 512 for x in (session_id, task_id, turn_id, api_request_id, tool_call_id))):
        return None
    try:
        if not _active(session_id):
            return None
        packed = _pack(result)
        if packed is None:
            return None
        from agent.display import edit_runs_on_local_backend
        if not edit_runs_on_local_backend(args, task_id):
            return None
        from agent.redact import redact_terminal_output
        from agent.tool_dispatch_helpers import _redact_secret_source_content
        from tools.context import is_interrupted
        from tools.calls import _tool_result_observer_fields
        from hermes_cli.config import load_config
        cfg = load_config()
        policy = cfg.get("compression", {})
        active = cfg.get("plugins", {})
        if not (cfg.get("terminal", {}).get("backend") == "local"
                and cfg.get("context", {}).get("engine") == "turnmill"
                and "turnmill-lines" in active.get("enabled", []) and "turnmill-lines" not in active.get("disabled", [])
                and policy.get("enabled", True) is True and policy.get("checkpoint_required", False) is False
                and Path(__file__).is_file()):
            return None
        for text in (result, packed):
            body = _unpack(text, text is packed)
            if (not body or _redact_secret_source_content(text) != text
                    or _redact_secret_source_content(body) != body
                    or redact_terminal_output(body, args["command"]) != body
                    or _tool_result_observer_fields("terminal", text) != ("ok", None, None)):
                return None
        if not is_interrupted() and _active(session_id):
            return packed
    except Exception:
        # A changed host, malformed result or missing scope always leaves the raw tool result alone.
        return None
    return None


# The official transform hook runs BEFORE repeat detection. Observe without
# replacing its value. A proof lives for up to ten seconds, contains no text
# and cannot authorize a different call. The mapping and wrapper belong to
# this single plugin registration, including on unload.
from collections import OrderedDict
from contextvars import ContextVar
from threading import RLock
from time import monotonic

_pending = OrderedDict()
_gate = RLock()
_adapter = None
_commit_adapter = None
_permit = ContextVar("turnmill_single_terminal_commit", default=None)


def _key(task_id, session_id, turn_id, api_request_id, tool_call_id, **_):
    parts = [task_id, session_id, turn_id, api_request_id, tool_call_id]
    if not all(type(x) is str and 0 < len(x) <= 512 for x in parts):
        return None
    return hashlib.sha256(json.dumps(parts, ensure_ascii=True).encode()).digest()


def _proof(result, args, selected):
    # No reference to a result, session, command, or packed content escapes the call.
    return id(result), hashlib.sha256(json.dumps(
        [args, result, selected], sort_keys=True, allow_nan=False, ensure_ascii=True).encode()).digest()


def _expire():
    now = monotonic()
    while _pending and next(iter(_pending.values()))[0] <= now:
        _pending.popitem(last=False)


def _hook(**fields):
    if fields.get("tool_name") != "terminal":
        return None
    try:
        k = _key(**fields)
        if k is None:
            return None
        with _gate:
            _expire()
            _pending.pop(k, None)
            current = _adapter
        if current is None:
            return None
        selected = _select(**fields)
        if selected is not None:
            proof = _proof(fields["result"], fields["args"], selected)
            with _gate:
                if _adapter is current:
                    _pending.pop(k, None)
                    _pending[k] = monotonic() + 10, proof
                    while len(_pending) > 64:
                        _pending.popitem(last=False)
    except Exception:
        pass
    return None


def _single_call(messages, ref, info):
    """The flushed assistant row contains the whole batch, including skipped calls."""
    if (type(messages) is not list or not messages or type(messages[-1]) is not dict
            or messages[-1].get("role") != "assistant" or ref.name != "terminal"
            or info.get("blocked") is not False or info.get("is_error") is not False
            or info.get("observed") is not True or info.get("effect_disposition") is not None
            or info.get("land") is not None or info.get("guardrail") is not None):
        return False
    calls = messages[-1].get("tool_calls")
    if type(calls) is not list or len(calls) != 1 or type(calls[0]) is not dict:
        return False
    fn = calls[0].get("function")
    return (calls[0].get("id") == ref.call_id and type(fn) is dict
            and fn.get("name") == "terminal" and calls[0].get("type") == "function")


def _within_commit(native, agent, messages, ref, raw, **info):
    """Bind three integer identities for this call only. Always run the original exactly once."""
    if not _pending and _permit.get() is None:
        return native(agent, messages, ref, raw, **info)
    ticket = None
    try:
        if _single_call(messages, ref, info):
            ticket = (id(agent), id(ref), id(raw))
    except Exception:
        pass
    token = _permit.set(ticket)
    try:
        return native(agent, messages, ref, raw, **info)
    finally:
        _permit.reset(token)


def _new_row(te, adapter, agent, ref, raw, hints, facts, effect, normal):
    if type(ref) is not te._ToolCallRef or ref.name != "terminal" or not _pending:
        return normal
    from agent.inline_tool_executors import tool_hook_ids
    ids = tool_hook_ids(agent, ref.task_id, ref.call_id)
    key = _key(**ids)
    with _gate:
        _expire()
        item = _pending.pop(key, None)
        if (item is None or _adapter is not adapter or _commit_adapter is None
                or te._commit_tool_result is not _commit_adapter
                or _permit.get() != (id(agent), id(ref), id(raw))):
            return normal
    # Any spill, redaction, untrusted wrapping, effect marker, notice, guard
    # stub, copied or substituted result invalidates the authorization.
    expiry, proof = item
    text, row = normal
    if (type(raw) is not str or id(raw) != proof[0] or type(hints) is not str
            or type(facts) is not te.DispatchFacts or facts != te.DispatchFacts()
            or effect is not None or type(text) is not str or text != raw + hints
            or (hints and not hints.startswith("\n\n"))
            or type(row) is not dict or row.get("content") != text
            or row.get("tool_call_id") != ref.call_id or row.get("role") != "tool"
            or row.get("name") != "terminal" or row.get("tool_name") != "terminal"
            or not _active(ids["session_id"], agent.context_compressor)):
        return normal
    selected = _select(tool_name="terminal", args=ref.args, result=raw, status="ok", **ids)
    if selected is None or _proof(raw, ref.args, selected) != proof:
        return normal
    from agent.tool_dispatch_helpers import _redact_secret_source_content
    replacement = selected + hints
    if (_redact_secret_source_content(replacement) != replacement
            or expand_stored(replacement) != text
            or not _active(ids["session_id"], agent.context_compressor)
            or monotonic() >= expiry or _adapter is not adapter or te._tool_result_row is not adapter
            or te._commit_tool_result is not _commit_adapter):
        return normal
    # Keep the native display/spill value. Never change a held observation.
    return text, dict(row, content=replacement)


def register(ctx):
    global _ROUTE, _adapter, _commit_adapter
    try:
        if (_adapter is not None or os.environ.get("HERMES_PLUGIN_HOST_PROCESS") == "1"
                or os.environ.get("HERMES_SAFE_MODE", "").strip().lower() in ("1", "true", "yes", "on")
                or not _files_ok()):
            return
        from hermes_cli.plugin_isolation import isolation_mode, ISOLATION_IN_PROCESS
        if isolation_mode() != ISOLATION_IN_PROCESS:
            return
        from plugins import plugin_loader
        from plugins.context_engine import _USER_NAMESPACE
        from agent import tool_executor as te
        from agent import context_compressor
        root = Path(__file__).resolve(strict=True).parents[1]
        folder = root / "turnmill"
        module = plugin_loader.user_namespace(_USER_NAMESPACE, folder) + ".turnmill"
        original = te._tool_result_row
        native_commit = te._commit_tool_result
        expected = Path(context_compressor.__file__).resolve(strict=True).with_name("tool_executor.py")
        if (original.__module__ != te.__name__ or original.__name__ != "_tool_result_row"
                or original.__globals__ is not vars(te) or original.__code__.co_name != original.__name__
                or Path(original.__code__.co_filename).resolve(strict=True) != expected
                or hasattr(original, "__wrapped__")):
            return
        if (native_commit.__module__ != te.__name__ or native_commit.__name__ != "_commit_tool_result"
                or native_commit.__globals__ is not vars(te)
                or native_commit.__code__.co_name != native_commit.__name__
                or Path(native_commit.__code__.co_filename).resolve(strict=True) != expected
                or hasattr(native_commit, "__wrapped__")):
            return

        def commit(agent, messages, ref, function_result, **kwargs):
            return _within_commit(native_commit, agent, messages, ref, function_result, **kwargs)

        def row(agent, ref, spilled, subdir_hints, facts, effect_disposition=None):
            normal = original(agent, ref, spilled, subdir_hints, facts, effect_disposition)
            try:
                return _new_row(te, row, agent, ref, spilled, subdir_hints, facts, effect_disposition, normal)
            except Exception:
                return normal

        def unload():
            global _ROUTE, _adapter, _commit_adapter
            with _gate:
                if _adapter is row:
                    if te._tool_result_row is row:
                        te._tool_result_row = original
                    if te._commit_tool_result is commit:
                        te._commit_tool_result = native_commit
                    _adapter = _commit_adapter = _ROUTE = None
                    _pending.clear()

        row.__wrapped__ = original
        commit.__wrapped__ = native_commit
        ctx.on_unload(unload)
        ctx.register_hook("transform_tool_result", _hook)
        with _gate:
            if te._tool_result_row is original and te._commit_tool_result is native_commit and _adapter is None:
                _ROUTE = root.parent, folder / "__init__.py", module
                _adapter = row
                _commit_adapter = commit
                te._commit_tool_result = commit
                te._tool_result_row = row
    except (AttributeError, OSError, ValueError, ImportError, TypeError):
        return


if __name__ == "__main__":
    # Operator utility. No profile discovery or access to a Hermes database.
    if sys.argv[1:] != ["expand"]:
        raise SystemExit("Use expand with a single stored tool content string on standard input.")
    wire = sys.stdin.buffer.read(4_194_305)
    if len(wire) > 4_194_304:
        raise SystemExit("Input is too long.")
    try:
        payload = wire.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise SystemExit("Expected one UTF-8 record.") from None
    # Permit a single newline from a command-line transport, outside the JSON.
    if payload.endswith("\r\n"):
        payload = payload[:-2]
    elif payload.endswith("\n"):
        payload = payload[:-1]
    result = expand_stored(payload)
    if result is None:
        raise SystemExit("Unrecognized encoding or inconsistent line ranges.")
    sys.stdout.buffer.write(result.encode("utf-8"))
