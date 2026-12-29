"""Offline integration check with genuine Hermes preflight, local storage and recovery.

Use the Hermes environment's Python with -IBS. The parent and child run without
site initialization. Only synthetic input ever enters this temporary profile.
"""

import argparse
from contextlib import closing, ExitStack
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from turnmill import install
from turnmill import recall
from turnmill.exhibition import exhibit
from turnmill.shifts import shifts
from turnmill.fixtures import ledger

MODEL = "example-local"
URL = "http://127.0.0.1:8080/v1"


def line_roundtrip(hook, agent, sid, raw, packed):
    from agent import tool_executor as te
    from tools.calls import _apply_transform_tool_result_hook, _tool_result_observer_fields
    from tools.context import CallIds
    from tools.results import budget_for_context_window, maybe_persist_tool_result

    # Synthetic call metadata only. No terminal process is started.
    ids = CallIds(session_id=sid, task_id=sid, tool_call_id="test-id", turn_id="turn-id",
                  api_request_id="request-id", conversation_id=sid)
    args = {"command": "cat build.log"}
    before = _tool_result_observer_fields("terminal", raw)
    result = _apply_transform_tool_result_hook("terminal", args, raw, 1, ids)
    assert result is raw
    passed = maybe_persist_tool_result(result, "terminal", ids.tool_call_id,
                                       config=budget_for_context_window(98304))
    assert passed is raw
    ref = te._ToolCallRef("terminal", args, sid, ids.tool_call_id, [])
    turns = [{"role": "assistant", "tool_calls": [{"id": ids.tool_call_id, "type": "function",
              "function": {"name": "terminal", "arguments": json.dumps(args)}}]}]

    def make_row(owner, messages, item, body, **kwargs):
        return te._tool_result_row(owner, item, body, "", te.DispatchFacts())

    with patch.object(agent, "_current_turn_id", ids.turn_id, create=True), \
         patch.object(agent, "_current_api_request_id", ids.api_request_id, create=True):
        shown, row = hook._within_commit(make_row, agent, turns, ref, passed, observed=True,
                                         is_error=False, blocked=False, effect_disposition=None)
        assert shown == raw and row["tool_call_id"] == ids.tool_call_id
        assert row["content"] == packed and hook.expand(row["content"]) == raw
        assert before == _tool_result_observer_fields("terminal", row["content"])
        _, repeated = hook._within_commit(make_row, agent, turns, ref, passed, observed=True,
                                           is_error=False, blocked=False, effect_disposition=None)
        assert repeated["content"] == raw


def _publish(kind, **packet):
    print("STUDY " + json.dumps(dict(kind=kind, **packet), ensure_ascii=True, allow_nan=False), flush=True)


def _packet():
    request = sys.stdin.readline(24001)
    if not request or len(request) > 24000:
        raise ValueError("Missing or oversized experiment message.")
    value = json.loads(request)
    if type(value) is not dict:
        raise ValueError("Expected one object.")
    return value


def _wire(items):
    result = []
    index = {}
    badge = re.compile(r"~[/\\]cache[/\\]pruned[/\\][\w.-]+_inspect_batch_[\w.-]+\.json")
    for row in items:
        if row["role"] == "tool" and re.fullmatch(r"job_[1-9][0-9]?", row.get("tool_call_id", "")):
            label = row["tool_call_id"].replace("_", "-") + ".json"
            for path in badge.findall(row.get("content") or ""):
                index[path] = label
    for item in items:
        row = {k: item[k] for k in ("role", "content", "name", "tool_calls", "tool_call_id") if k in item}
        if item.get("tool_name"):
            row["name"] = item["tool_name"]
        if row.get("content"):
            row["content"] = badge.sub(lambda m: index.get(m.group(0), "use session_search"), row["content"])
            row["content"] = re.sub(r"~[/\\]cache[/\\]pruned[/\\][\w.-]+_read_register_[\w.-]+\.txt",
                                    recall.FILE, row["content"])
        result.append(row)
    return result


def check_archive(items, rows, out, summary, sid, home, dispatch, *, mapped):
    """Verify the actual tool entry and every original job against a reopened store."""
    pointers = {(int(a), int(b)) for a, b in re.findall(r"(\d+) → (\d+)", summary)}
    expected = {(items[i-1][2], items[i][2]) for i in range(2, len(rows), 2) if rows[i]["role"] == "tool"}
    if mapped:
        assert pointers == expected, (len(pointers), len(expected))
    counts = dict(archived=0, visible=0, files=0)
    for (role, text, rid, archived, calls, ref), src in zip(items, rows):
        if not (calls or role == "tool"):
            continue
        if archived:
            args = {"session_id": sid, "around_message_id": rid, "window": 1}
            data = dispatch("session_search", args, db=None, current_session_id=sid)
            page = json.loads(data) if type(data) is str else data
            assert page.get("session_id") == sid and page.get("around_message_id") == rid, (rid, list(page))
            anchor, = (row for row in page["messages"] if row["id"] == rid and row.get("anchor") is True)
            assert anchor["role"] == role and (anchor.get("content") or "") == (text or "")
            assert not anchor.get("content_truncated") and not anchor.get("tool_calls_truncated")
            if calls:
                assert anchor["tool_calls"] == src["tool_calls"]
            else:
                assert anchor["tool_call_id"] == ref
            counts["archived"] += 1
        elif calls:
            matching = [r for r in out if r.get("tool_calls") == src["tool_calls"]]
            assert len(matching) == 1 and (matching[0].get("content") or "") == (text or ""), rid
            counts["visible"] += 1
        else:
            result, = (r for r in out if r.get("tool_call_id") == ref)
            if result.get("content") == text:
                counts["visible"] += 1
            else:
                names = re.findall(r"~[/\\]cache[/\\]pruned[/\\]([\w.-]+_inspect_batch_[\w.-]+\.json)", result["content"])
                assert names and any((home / "cache/pruned" / name).read_bytes() == text.encode() for name in names), rid
                counts["files"] += 1
    assert counts["archived"] and sum(counts.values()) == 2 * len(expected)
    return counts


def child(source, packages, lines, experiment=False):
    home = Path.cwd().resolve()
    if not (home.name.startswith("turnmill-check-") and Path.home() == home
            and Path(os.environ["HERMES_HOME"]) == home):
        raise RuntimeError("requires the test's temporary profile")
    sys.path[:0] = [str(source), str(packages)]
    attempts = []

    def audit(event, args):
        if event == "socket.bind" and sys._getframe(1).f_code.co_name == "_has_ipv6":
            raise OSError("offline")
        if event in ("socket.connect", "socket.bind", "socket.getaddrinfo", "socket.sendto",
                     "subprocess.Popen", "os.system", "os.startfile", "os.symlink", "os.link"):
            attempts.append(event)
            raise PermissionError("offline integration")
        if event in ("os.mkdir", "os.remove", "os.truncate", "os.rmdir", "os.rename", "os.chmod", "os.utime"):
            paths = args[:2] if event == "os.rename" else args[:1]
        elif event == "open" and args[2] & (os.O_CREAT | os.O_RDWR | os.O_WRONLY | os.O_TRUNC):
            paths = args[:1]
        elif event == "sqlite3.connect" and args[0] != ":memory:":
            paths = args[:1]
        else:
            return
        for path in paths:
            if not isinstance(path, int) and not Path(os.fsdecode(path)).resolve().is_relative_to(home):
                attempts.append(event)
                raise PermissionError("outside scratch home")

    sys.addaudithook(audit)
    if sys.platform == "win32":
        import platform
        # Windows can fall back to launching a shell when its OS query times
        # out. Use the stdlib's native version fallback inside the test.
        with patch.object(platform, "_syscmd_ver", return_value=("", "", "")):
            platform.uname()
    import logging
    logging.disable(logging.CRITICAL)
    import httpx

    def offline_metadata(self, request):
        if request.method not in ("GET", "HEAD"):
            attempts.append("HTTP")
            raise PermissionError("no inference allowed")
        return httpx.Response(404, json={}, request=request)

    httpx.HTTPTransport.handle_request = offline_metadata
    # The isolated worker has no Git executable. Avoid an optional version
    # lookup when Hermes is run directly from a Git checkout. Source integrity
    # is verified separately by the installer and the plugin on every load.
    from hermes_cli import version_info
    version_info._git_unusable = lambda cwd=None: True
    from agent import environment_probe
    environment_probe._build_probe_line = lambda: ""
    import hermes_constants
    hermes_constants._prune_scratch_dir_once = lambda folder: None
    from agent import context_compressor as cc
    from agent.agent_init import _select_context_engine
    from agent.turn_context_compaction import run_turn_start_compaction
    from agent.turn_context import _stage_turn_user_message
    from agent.turn_facade_lease import admit_durable_turn_lease
    from agent.usage_anchor import capture_usage_anchor, set_usage_anchor
    from agent.message_metadata import begin_turn_token, turn_token_scope, append_message
    from hermes_cli import plugins
    from run_agent import AIAgent
    from persistence_assembly import open_persistence, open_persistence_reader, profile_scope
    from persistence.conversation.sessions import NewSession
    from persistence.conversation.messages import ConversationRequest, NewMessage, TranscriptView
    from tools.session_search_tool import session_search
    from tools.registry import registry

    cfg = json.loads((home / "config.yaml").read_text("utf-8"))
    mgr = plugins.get_plugin_manager()
    mgr.discover_and_load()
    hooks = [f for f in plugins.iter_hook_callbacks("transform_tool_result")
             if Path(f.__code__.co_filename).resolve() == home / "plugins/turnmill-lines/__init__.py"]
    assert len(hooks) == int(lines), "unexpected line hook count"
    assert _select_context_engine({}) is None
    a, b = _select_context_engine(cfg), _select_context_engine(cfg)
    assert a is not b and a.name == b.name == "turnmill"
    assert not a._turnmill_on and not b._turnmill_on
    # Never access an external store or the operator's actual profile.
    setup = _packet() if experiment else {"case": "ledger", "seed": 7351}
    seed, variant = setup["seed"], setup["case"]
    assert type(seed) is int and 0 <= seed < 2**128
    mid = variant == "inflight"
    assert variant in ("ledger", "registry", "archive", "recent", "jobs", "followup", "inflight")
    if variant in ("ledger", "registry"):
        rows, question, key = ledger(seed, 96, 38, variant=int(variant == "registry"))
    elif variant in ("jobs", "followup", "inflight"):
        rows, question, key = shifts(seed, variant)
    else:
        rows, question, key = exhibit(seed, variant, 10)
    sid = f"sample-{seed}" if experiment else "fixture-notebook"
    native = experiment and setup.get("native") is True
    supplied = setup.get("summary", "An offline summary fixture. Review the source for missing details.")
    assert type(supplied) is str and 0 < len(supplied) <= 16000
    files = [r["content"] for r in rows if r["role"] == "tool" and r.get("name") == "read_register"]
    assert len(files) <= 1
    jobs = {r["tool_call_id"].replace("_", "-") + ".json": r["content"] for r in rows
            if r["role"] == "tool" and r.get("name") == "inspect_batch"}
    tools = recall.schemas(False if mid else "jobs" if jobs else bool(files))
    with open_persistence(profile_scope(home=home), eager=True) as db, turn_token_scope():
        db.sessions.create(NewSession(session_id=sid, source="cli", model=MODEL))
        request = ConversationRequest(view=TranscriptView.ACTIVE, include_row_ids=True)

        def visible_history():
            return [m.as_openai_message() for m in db.messages.read_conversation(sid, request)]

        agent = AIAgent(api_key="offline", provider="custom", api_mode="chat_completions",
                        base_url=URL, model=MODEL, quiet_mode=True, enabled_toolsets=[],
                        persistence=db, session_id=sid, skip_context_files=True,
                        skip_memory=True, skip_background_review=True, cwd=str(home))
        with closing(agent), ExitStack() as lease:
            if mid:
                admission = admit_durable_turn_lease(
                    agent, session_id=sid, relay_turn_id="offline-turn",
                    task_context={"session_id": sid, "platform": "cli"}, conversation_history=[])
                assert admission.lease is not None and admission.early_result is None
                lease.callback(admission.lease.release)
                assert agent._active_session_turn_lease_holder
            if experiment:
                # These are the very same two read-only capabilities supplied
                # to the model by the comparison driver. No other tools.
                agent.tools = tools
                agent.valid_tool_names = {t["function"]["name"] for t in tools}
            engine = agent.context_compressor
            assert engine.name == "turnmill" and engine._turnmill_on and engine._speed_ok()
            assert engine.context_length == 98304 and engine.threshold_tokens >= 64000
            assert not getattr(engine, "prepared_compaction", None)
            if lines:
                hook = sys.modules[hooks[0].__module__]
                assert hook._active(sid, engine) and not hook._active("other")
                text = "Starting\n" + ("Checking a long synthetic line of field evidence in the inventory.\n" * 270)
                raw = json.dumps({"output": text + "Finish", "exit_code": 0, "error": None})
                packed = hook._pack(raw)
                assert packed and hook.expand(packed) == raw
                line_roundtrip(hook, agent, sid, raw, packed)
            agent._current_turn_timestamp = time.time()
            begin_turn_token(agent)
            if mid:
                from agent.tool_dispatch_helpers import make_tool_result_message
                from agent.turn_preflight import compress_after_tool_results
                assert question is None and rows[-1]["role"] == "tool"
                question = rows[0]["content"]
                message, _ = _stage_turn_user_message(agent, question, None, None, None, None, None, None)
                history = []
                append_message(history, message)
                agent._persist_user_message_idx = 0
                for record in rows[1:]:
                    if record is rows[-1]:
                        engine.update_from_response({"prompt_tokens": 80000, "completion_tokens": 800})
                        set_usage_anchor(agent, capture_usage_anchor(80000, 800, history))
                    if record["role"] == "tool":
                        item = make_tool_result_message(record["name"], record["content"], record["tool_call_id"])
                        assert item["name"] == item["tool_name"] == record["name"]
                    else:
                        item = dict(record)
                    append_message(history, item)
                assert agent._flush_messages_to_session_db(history, conversation_history=[]) is not False
                assert len(visible_history()) == len(history)
            else:
                for record in rows[:-1]:
                    fields = dict(record)
                    if "name" in fields:
                        fields["tool_name"] = fields.pop("name")
                    db.messages.append(sid, NewMessage.from_live(fields))
                prior = visible_history()
                engine.update_from_response({"prompt_tokens": 80000, "completion_tokens": 800})
                set_usage_anchor(agent, capture_usage_anchor(80000, 800, prior))
                db.messages.append(sid, NewMessage.from_live(rows[-1]))
                history = visible_history()
                message, _ = _stage_turn_user_message(agent, question, None, None, None, None, None, None)
                append_message(history, message)
                agent._persist_user_message_idx = len(history) - 1
            uid = message["message_uid"]
            # Both the deterministic sentinel and an explicit route belong
            # to the native compressor and must be observed without consuming.
            from turnmill.adapter import _eligible
            assert _eligible(engine, history, 80800)
            for pin in (cc.DETERMINISTIC_SUMMARY_ROUTE, {"model": "pinned-example"}):
                token = cc._SUMMARY_ROUTE_PIN.set(pin)
                try:
                    assert not _eligible(engine, history, 80800)
                    assert cc._SUMMARY_ROUTE_PIN.get() is pin
                finally:
                    cc._SUMMARY_ROUTE_PIN.reset(token)
            calls = []
            def forbidden(self, messages, *args, **kwargs):
                calls.append(messages)
                if native and self is engine and len(calls) == 1:
                    return supplied
                raise AssertionError("unexpected summary call")
            if native:
                engine._turnmill_on = False
            with patch.object(cc.ContextCompressor, "_call_summary_llm", new=forbidden):
                t = time.perf_counter_ns()
                if mid:
                    outcome = compress_after_tool_results(
                        agent, messages=history, system_message="Field notebook.", active_system_prompt="Field notebook.",
                        conversation_history=[], current_turn_user_idx=0, compression_attempts=0,
                        max_compression_attempts=2, user_message=question, effective_task_id=sid,
                        final_response=None, turn_exit_reason=None)
                else:
                    outcome = run_turn_start_compaction(
                        agent, messages=history, system_message="Field notebook.", active_system_prompt="Field notebook.",
                        conversation_history=history[:-1], current_turn_user_idx=len(history)-1,
                        user_message=question, effective_task_id=sid)
                elapsed = (time.perf_counter_ns() - t) / 1e6
            assert len(calls) == int(native)
            if mid:
                assert outcome.compression_attempts == 1 and not outcome.end_turn and outcome.messages is not history
            else:
                assert outcome.compressed and not outcome.blocked
            out = outcome.messages
            active = out[outcome.current_turn_user_idx]
            if mid:
                # Hermes may move the current request after the handoff, or
                # merge it into a user carrier after the summary end marker.
                # Require both the original identity and its exact typed ask.
                owners = [r for r in out if r.get("message_uid") == uid
                          or uid in (r.get("_absorbed_message_uids") or [])]
                assert len(owners) == 1 and owners[0] is active and active["role"] == "user", (
                    len(owners), outcome.current_turn_user_idx, list(active.keys()))
                content = active["content"]
                replay = cc._INFLIGHT_TASK_REPLAY_HEADER + "\n" + question
                assert content == question or content == replay or (
                    active.get("_compressed_summary") and content.endswith("\n\n" + replay)
                    and cc._SUMMARY_END_MARKER in content[:-len(replay)])
                assert sum((r.get("content") or "").count(question) for r in out) == 1
            else:
                assert sum(m.get("message_uid") == uid for m in out) == 1
                assert active["content"] == question
            view = "\n".join(m.get("content") or "" for m in out)
            if not native:
                values = key.split(",") if type(key) is str else list(key.values())
                if variant in ("jobs", "inflight"):
                    assert "## Tool archive" in view, "missing archive directory"
                    values = [key[k] for k in ("desk", "bay", "counter")]
                assert all(re.search(r"(?<!\w)" + re.escape(v) + r"(?!\w)", view) for v in values), "missing field"

    with closing(sqlite3.connect((home / "state.db").as_uri() + "?mode=ro", uri=True)) as db:
        items = db.execute("select role, content, id, compacted, tool_calls, tool_call_id from messages where session_id=? order by id limit ?",
                           (sid, len(rows))).fetchall()
        assert len(items) == len(rows)
        assert all(role == r["role"] and (text or "") == r["content"]
                   and (json.loads(calls_raw) if calls_raw else None) == (r.get("tool_calls") or None)
                   and (ref or None) == (r.get("tool_call_id") or None)
                   for (role, text, _, _, calls_raw, ref), r in zip(items, rows))
        assert db.execute("select count(*) from messages where session_id=? and compacted=1",
                          (sid,)).fetchone()[0] > 0
    if experiment:
        archive = None if mid else files[0] if files else jobs
        audit_counts = {}
        if variant in ("jobs", "followup", "inflight"):
            audit_counts = check_archive(items, rows, out, view, sid, home, registry.dispatch,
                                         mapped=not native and variant != "followup")
        with open_persistence_reader(home / "state.db", record_init_error=False) as reader:
            reader.ready()
            assert reader.read_only and not attempts
            if mid:
                # Verify the two halves of the very first call independently.
                # The result has to be retrievable even without any file tool.
                for j in (1, 2):
                    rowid, saved = items[j][2:4]
                    assert saved and (native or str(rowid) in view)
                    data = recall.dispatch(reader, sid, None, "session_search", {
                        "session_id": sid, "around_message_id": rowid, "window": 1}, session_search)
                    response = json.loads(data)
                    anchor, = (v for v in response["messages"] if v["id"] == rowid)
                    assert anchor["role"] == rows[j]["role"] and (anchor.get("content") or "") == rows[j]["content"]
                    if j == 1:
                        assert anchor["tool_calls"] == rows[j]["tool_calls"]
                    else:
                        assert anchor["tool_call_id"] == rows[j]["tool_call_id"]
            _publish("input", messages=_wire(out), sid=sid, summary_input=(_wire(calls[0]) if calls else None),
                     ms=elapsed, rows=len(rows), originals=len(items), tools=tools, recovery=audit_counts)
            # Only the CPU worker serves as the fixed read-only archive across arms.
            for _ in range(32):
                packet = _packet()
                if packet == {"close": True}:
                    break
                if native:
                    raise ValueError("Use the shared archive.")
                start = time.perf_counter_ns()
                result = recall.dispatch(reader, sid, archive, packet["name"], packet["params"], session_search)
                _publish("answer", result=result, ms=(time.perf_counter_ns() - start) / 1e6)
            else:
                raise ValueError("Too many archive reads.")
        assert not attempts
        return
    # Find an omitted identifier, then require exact content at the returned anchor.
    victim = rows[49]["content"]
    needle = next(k for k in re.findall(r"\b\d{7}\b", victim) if k not in view)
    with open_persistence_reader(home / "state.db") as reader:
        def search(**kwargs):
            return json.loads(session_search(persistence=reader, current_session_id=sid, session_id=sid, **kwargs))
        hits = search(query=needle, limit=5, detail="full")["results"]
        mid = next(r["match_message_id"] for r in hits if r["session_id"] == sid)
        scroll = search(around_message_id=mid, window=1)
        assert scroll["session_id"] == sid and scroll["around_message_id"] == mid
        assert any(m["id"] == mid and m["content"] == victim for m in scroll["messages"])
    assert not attempts, attempts[:2]
    print("RESULT " + json.dumps(dict(rows=len(rows), after=len(out), fields=8, exact_originals=len(items),
          exact_recall=True, model_calls=len(calls), hook=lines, wall_ms=round(elapsed, 2))))


def main():
    if not (sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode and not sys.flags.optimize):
        raise SystemExit("Run with python -IBS and no optimization")
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--packages", type=Path, required=True, help="Hermes environment site-packages")
    parser.add_argument("--lines", action="store_true")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--experiment", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    source, packages = args.source.resolve(strict=True), args.packages.resolve(strict=True)
    if args.child:
        return child(source, packages, args.lines, args.experiment)
    with tempfile.TemporaryDirectory(prefix="turnmill-check-") as tmp:
        home = Path(tmp).resolve()
        install.install(home, source, MODEL, URL, lines=args.lines, fresh=True)
        env = {k: os.environ[k] for k in ("SystemRoot", "WINDIR", "SystemDrive") if k in os.environ}
        for k in ("USERPROFILE", "HOME", "HERMES_HOME", "HERMES_RUNTIME_DIR", "APPDATA", "LOCALAPPDATA",
                  "TEMP", "TMP", "XDG_CONFIG_HOME", "XDG_CACHE_HOME"):
            env[k] = str(home)
        env.update(PATH=os.pathsep.join([str(Path(sys.executable).parent), str(Path(sys.base_prefix)),
                                         str(Path(os.getenv("SystemRoot", "/usr")) / ("System32" if os.name == "nt" else "bin"))]),
                   HERMES_DISABLE_LAZY_INSTALLS="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                   MKL_NUM_THREADS="1", DO_NOT_TRACK="1", CUDA_VISIBLE_DEVICES="-1", HERMES_QUIET="1")
        cmd = [sys.executable, "-IBS", "-X", "utf8", str(Path(__file__).resolve()), "--source", str(source),
               "--packages", str(packages), "--child"]
        if args.lines:
            cmd.append("--lines")
        p = subprocess.run(cmd, cwd=home, env=env, timeout=300, check=False,
                           text=True, encoding="utf-8", capture_output=True)
        if p.returncode:
            raise RuntimeError("Offline integration failed. Review the pinned checkout and its environment.")
        reports = [line for line in p.stdout.splitlines() if line.startswith("RESULT ")]
        assert len(reports) == 1
        install.verify(home)
        install.remove(home)
        assert not (home / install.RECEIPT).exists()
        print(reports[0])


if __name__ == "__main__":
    main()
