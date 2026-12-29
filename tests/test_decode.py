import io
import time
import unittest

from turnmill import decode


class Benchmark(unittest.TestCase):
    finished = (b'data: {"choices":[{"index":0,"delta":{"content":"Exact"}}]}\n\n'
                b'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}],'
                b'"timings":{"cache_n":0,"prompt_n":27,"predicted_n":3,"predicted_ms":20,"predicted_per_second":100}}\n\n'
                b'data: [DONE]\n')

    def test_prediction_clock(self):
        r = decode.observe(io.BytesIO(self.finished), time.monotonic(), "Exact")
        self.assertEqual(r["tokens"], 2)
        self.assertTrue(r["matches"])
        self.assertEqual(decode.compare([[r, r]])["stock"]["paired_tps"], 100)

    def test_do_not_compare_unmatched_work(self):
        r = decode.observe(io.BytesIO(self.finished), time.monotonic(), "Exact")
        for key, other in (("tokens", 3), ("prompt", 28), ("cached", 9),
                           ("response", b"changed"), ("trace", b"new")):
            result = decode.compare([[r, dict(r, **{key: other})]])
            self.assertEqual(result["comparable"], 0)
            self.assertIsNone(result["challenger"]["paired_tps"])
        self.assertEqual(decode.compare([[r, dict(r, matches=False)]])["lost"], 1)
        warm = dict(r, cached=9)
        self.assertEqual(decode.compare([[warm, warm]])["comparable"], 0)

    def test_aborted_response(self):
        for data in (self.finished[:-14], self.finished.replace(b"stop", b"length"),
                     self.finished.replace(b'"content"', b'"refusal"'),
                     self.finished.replace(b'"content"', b'"tool_calls"'),
                     self.finished.replace(b":100}", b":150}"),
                     self.finished.replace(b'"cache_n":0', b'"cache_n":-1'),
                     self.finished.replace(b'"predicted_ms":20', b'"predicted_ms":NaN'),
                     self.finished.replace(b'"prompt_n":27', b'"prompt_n":27.5')):
            with self.assertRaises(ValueError):
                decode.observe(io.BytesIO(data), time.monotonic(), "Exact")

    def test_extended_isolates_the_requested_backend(self):
        for i in (0, 1):
            control, key = decode.request("trial", 401, i, "direct", extended=True)
            device, other = decode.request("trial", 401, i, "device", extended=True)
            self.assertEqual(len(key.splitlines()), 72)
            self.assertEqual(key, other)
            self.assertTrue(device.pop("backend_sampling"))
            self.assertEqual(control, device)
            self.assertEqual(control["max_tokens"], 1536)
            self.assertFalse(control["cache_prompt"])
            self.assertEqual("pending" in control["messages"][-1]["content"], bool(i))
        r = decode.observe(io.BytesIO(self.finished), time.monotonic(), "Exact")
        self.assertEqual(decode.compare([[r, dict(r, draft=4)]])["comparable"], 0)

    def test_challengers_leave_prompt_unchanged(self):
        for i in range(6):
            baseline, answer = decode.request("example", 19, i, "stock")
            self.assertTrue(answer)
            for key, delta in decode.ARMS.items():
                body, expected = decode.request("example", 19, i, key)
                self.assertEqual(answer, expected)
                self.assertEqual({**baseline, **delta}, body)
                self.assertEqual(body["temperature"], 0)
                self.assertIs(body["cache_prompt"], False)
                self.assertNotIn("tools", body)


if __name__ == "__main__":
    unittest.main()
