"""Keep failed selections observable when comparing synthetic seeds."""

from contextlib import redirect_stdout
import io
import json
import unittest
from unittest.mock import patch

from turnmill import __main__ as cli


class Demo(unittest.TestCase):
    def run_demo(self, seed):
        out = io.StringIO()
        with redirect_stdout(out):
            code = cli.main(["demo", "--seed", str(seed)])
        return code, json.loads(out.getvalue())

    def test_complete(self):
        code, result = self.run_demo(7351)
        self.assertEqual((code, result["status"], result["selected_fields"]), (0, "complete", 8))
        self.assertTrue(result["source_unchanged"])

    def test_decline_keeps_source(self):
        with patch.object(cli, "checkpoint", return_value=None):
            code, result = self.run_demo(1)
        self.assertEqual((code, result["status"], result["seed"]), (1, "declined", 1))
        self.assertTrue(result["source_unchanged"])
        self.assertNotIn("selected_fields", result)

    def test_incomplete(self):
        with patch.object(cli, "checkpoint", return_value="No recovered tool evidence"):
            code, result = self.run_demo(7351)
        self.assertEqual((code, result["status"]), (1, "incomplete"))
        self.assertLess(result["selected_fields"], result["fields"])

    def test_source_mutation_is_an_error_even_when_declined(self):
        def mutate(rows, _question):
            rows[0]["content"] = "changed"
            return None

        with patch.object(cli, "checkpoint", side_effect=mutate):
            with self.assertRaisesRegex(RuntimeError, "changed its input"):
                self.run_demo(7351)
