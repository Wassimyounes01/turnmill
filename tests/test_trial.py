from io import BytesIO
import json
from types import SimpleNamespace
import time
import unittest
from unittest.mock import Mock

from turnmill import recall, trial


def answer(parts, reason):
    output = b""
    for part in [*parts, None]:
        chunk = {"choices": [{"index": 0, "delta": part or {}, "finish_reason": None if part else reason}]}
        output += b"data: " + trial.encode(chunk) + b"\n\n"
    return trial.collect(BytesIO(output + b"data: [DONE]\n"), time.monotonic())


class Archive(unittest.TestCase):
    def run_call(self, args, result="{}", *, ro=True, name="session_search", archive=None, scoped=True):
        self.reader = SimpleNamespace(read_only=ro)
        self.spy = Mock(return_value=result)
        if name == "session_search" and scoped:
            args = {"session_id": "sample-16", **args}
        return json.loads(recall.dispatch(self.reader, "sample-16", archive, name, args, self.spy))

    def test_require_explicit_session_and_real_search_defaults(self):
        for params in ({"query": "term"}, {"around_message_id": 6}):
            self.assertFalse(self.run_call(params, scoped=False)["success"])
            self.spy.assert_not_called()
        got = self.run_call({"query": "term"}, json.dumps(dict(success=True, session_id="sample-16", results=[])))
        self.assertIn("preview", got["notice"])
        k = self.spy.call_args.kwargs
        self.assertEqual((k["role_filter"], k["window"], k["detail"], k["limit"]), ("user,assistant", 5, "adaptive", 3))

    def test_never_select_other_sources(self):
        for args in ({"profile": "other"}, {"session_id": "other"}, {"session_id": "x/sample-16"},
                     {"current_session_id": "sample-16"}, {"db": "file"}, {"window": True}, {"limit": 9},
                     {"query": ""}, {"query": "x\nx"}, {"around_message_id": 7, "query": "x"},
                     {"role_filter": "system"}, {"role_filter": []}):
            result = self.run_call({"query": "x", **args})
            self.assertFalse(result["success"])
            self.spy.assert_not_called()
        with self.assertRaises(RuntimeError):
            self.run_call({"query": "gate"}, ro=False)
        for reply in ({"results": [{"session_id": "foreign"}], "session_id": "sample-16"},
                      {"results": []}, {"results": [{}], "session_id": "sample-16"}):
            with self.assertRaises(RuntimeError):
                self.run_call({"query": "gate"}, json.dumps(dict(success=True, **reply)))

    def test_failed_search_never_forwards_raw_diagnostics(self):
        for raw in ('{"error":"private-exception"}', 'not-json-private-exception',
                    '{"success":false,"error":"private-exception"}'):
            data = self.run_call({"query": "gate"}, raw)
            self.assertFalse(data["success"])
            self.assertNotIn("private-exception", str(data))

    def test_exact_row_only(self):
        for mid in (True, 0, -3, 2.0, 2**63):
            self.assertFalse(self.run_call({"around_message_id": mid})["success"])
            self.spy.assert_not_called()
        for actual in (6, 7):
            output = json.dumps({"around_message_id": actual, "mode": "scroll", "messages": [
                                     {"id": actual, "anchor": True, "role": "tool", "content": "Result"}],
                                 "session_id": "sample-16", "success": True})
            self.assertEqual(self.run_call({"around_message_id": 7}, output)["success"], actual == 7)
            kwargs = self.spy.call_args.kwargs
            self.assertIs(self.reader, kwargs["persistence"])
            self.assertEqual(kwargs["session_id"], kwargs["current_session_id"])
            self.assertEqual("sample-16", kwargs["session_id"])
        for actual, echoed in ((1, True), (True, 1)):
            payload = dict(around_message_id=echoed, messages=[{"id": actual}], session_id="sample-16", success=True)
            self.assertFalse(self.run_call({"around_message_id": 1}, json.dumps(payload))["success"])

    def test_anchor_is_complete_and_unique(self):
        item = dict(id=12077, role="tool", content="result 44", anchor=True)
        def read(rows, **delta):
            data = dict(around_message_id=12077, session_id="sample-16", messages=rows, success=True, mode="scroll")
            return self.run_call({"around_message_id": 12077}, json.dumps({**data, **delta}))
        self.assertEqual(read([item])["messages"], [item])
        for rows in ([item, item], [dict(item, content_truncated=True)], [dict(item, anchor=False)],
                     [dict(item, original_content_chars=58)], [dict(item, content=None)],
                     [dict(item, role=None)], [{k: v for k, v in item.items() if k != "content"}]):
            self.assertFalse(read(rows)["success"])
        self.assertFalse(read([item], mode="search")["success"])
        near = dict(id=12076, role="assistant", content="n" * 19000)
        data = read([near, item, dict(near, id=12078)])
        self.assertEqual(data["messages"], [item])
        self.assertIn("omitted", data["notice"])
        self.assertFalse(read([dict(item, content="n" * 24000)])["success"])
        call = dict(item, role="assistant", content="", tool_calls=[{"function": {"arguments": "{}"}}])
        self.assertEqual(read([call])["messages"], [call])

    def test_virtual_name_never_becomes_a_real_path(self):
        for name in ("other", "../archive-result.txt", "./archive-result.txt", "/archive-result.txt", 8):
            self.assertFalse(self.run_call({"path": name}, name="read_file", archive="abc")["success"])
            self.spy.assert_not_called()
        data = self.run_call({"path": recall.FILE, "offset": 2}, name="read_file", archive="abc\ndef")
        self.assertEqual(data["content"], "2|def")
        self.spy.assert_not_called()

    def test_batch_archive_only_exposes_named_results(self):
        archive = {"job-1.json": "alpha", "job-21.json": "beta", "../job-1.json": "outside"}
        for path in ("../job-1.json", "job-0.json", "job-99.json", "job-021.json", "job-1.json "):
            self.assertFalse(self.run_call({"path": path}, name="read_file", archive=archive)["success"])
        data = self.run_call({"path": "job-21.json"}, name="read_file", archive=archive)
        self.assertEqual("1|beta", data["content"])

    def test_no_partial_records(self):
        items = [{"name": str(i), "session_id": "sample-16", "value": "e" * 14000} for i in range(2)]
        result = self.run_call({"query": "gate"}, json.dumps({"results": items, "success": True,
                                                               "session_id": "sample-16"}))
        self.assertEqual(result["results"], items[:1])
        self.assertIn("notice", result)
        self.assertEqual(result["count"], 1)
        self.assertEqual(result["available_count"], 2)
        items[0]["value"] = "z" * 24001
        result = self.run_call({"query": "gate"}, json.dumps({"results": items[:1], "success": True,
                                                               "session_id": "sample-16"}))
        self.assertFalse(result["success"])

    def test_one_tool_round_trip(self):
        a = answer([{"tool_calls": [{"index": 0, "id": "tool_9", "type": "function",
                                     "function": {"name": "session_search", "arguments": '{"query":'}}]},
                    {"tool_calls": [{"index": 0, "function": {"arguments": '"food"}'}}]}], "tool_calls")
        b = answer([{"reasoning_content": "short"}, {"content": '{"fruit":"pear"}'}], "stop")

        def invoke(history, tools, number):
            if number == 0:
                return a
            self.assertEqual(history[-1]["role"], "tool")
            self.assertEqual(history[-1]["tool_call_id"], "tool_9")
            return b

        reader = Mock(return_value={"result": '{"name":"pear"}', "ms": 1})
        c = trial.solve([dict(role="user", content="Which fruit?")], recall.schemas(False),
                        {"fruit": "pear"}, invoke, reader)
        reader.assert_called_once_with("session_search", {"query": "food"})
        self.assertTrue(c["exact"])
        self.assertGreaterEqual(c["answer_first_ms"], 1)

    def test_unknown_tool_not_invoked(self):
        reader = Mock()
        for name, arg in (("terminal", "{}"), ("session_search", '{"query":"a","query":"b"}')):
            item = {"id": "a", "index": 0, "function": {"name": name, "arguments": arg}}
            a = answer([{"tool_calls": [item]}], "tool_calls")
            with self.assertRaises(ValueError):
                trial.solve([], recall.schemas(False), {}, lambda *args: a, reader)
            reader.assert_not_called()

    def test_ledger_grading(self):
        key = "11223,33445,55667,77889,99001,12345,54321,54300"
        self.assertEqual([True]*8, trial.assess(key, key))
        self.assertEqual([False]*8, trial.assess(key + "extra", key))
        self.assertEqual(7, sum(trial.assess(key.replace("11223", "11224"), key)))

    def test_incomplete_or_error(self):
        with self.assertRaises(ValueError):
            answer([{"content": "partial"}], "length")
        for raw in (b'data: {"error":"failed"}\n', b'data: {"choices":[]}\n', b'data: [DONE]\n'):
            with self.assertRaises(ValueError):
                trial.collect(BytesIO(raw), time.monotonic())


if __name__ == "__main__":
    unittest.main()
