import ast
from pathlib import Path
import json
import os
import sys
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from turnmill import install
from turnmill import lines


class Install(unittest.TestCase):
    endpoint = "http://127.0.0.1:8080/v1"

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="turnmill-unit-")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.source = self.root / "source"
        self.home = self.root / "profile"
        for folder in (self.source, self.home):
            folder.mkdir()

    def create(self, **kwargs):
        with patch.object(install, "compatible", return_value=True):
            return install.install(self.home, self.source, "local-example", self.endpoint, **kwargs)

    def test_missing_sources_write_nothing(self):
        with self.assertRaises((OSError, ValueError)):
            install.install(self.home, self.source, "local-example", self.endpoint)
        self.assertFalse(list(self.home.iterdir()))

    def test_uninitialized_lines_are_inert(self):
        self.assertFalse(lines._files_ok())
        source = install._source
        for marker in ('BUNDLE_ENGINE_SHA', '_PINS = {}  # BUNDLE_REVIEWED_HASHES'):
            for replacement in ("", marker + marker):
                def changed(name):
                    text = source(name)
                    return text.replace(marker, replacement) if name == "lines" else text
                with patch.object(install, "_source", side_effect=changed), self.assertRaises(ValueError):
                    install.build("local-example", self.endpoint, True)
        with patch.object(install, "FILES", {}), self.assertRaises(ValueError):
            install.build("local-example", self.endpoint, True)

    def test_release_is_bound(self):
        self.create(fresh=True)
        path = self.home / install.RECEIPT
        self.assertEqual(install.__version__, json.loads(path.read_bytes())["version"])
        with patch.object(install, "__version__", "different"), self.assertRaises(ValueError):
            install.remove(self.home)
        self.assertTrue(path.exists())
        install.remove(self.home)

    def test_strict_loopback(self):
        for value in ("http://localhost:80/v1", "https://127.0.0.1:80/v1", "http://127.0.0.1:99999/v1",
                      "http://127.0.0.1:8080/v1?", "http://127.0.0.1.invalid:8080/v1",
                      "http://127.0.0.1/v1", "http://user@127.0.0.1:8080/v1"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                install.route("demo", value)
        with self.assertRaises(ValueError):
            install.route("line\nbreak", self.endpoint)

    def test_determinism_and_loader_contract(self):
        first = install.build("local-example", self.endpoint, True)
        self.assertEqual(first, install.build("local-example", self.endpoint, True))
        source = first["plugins/turnmill/__init__.py"]
        self.assertIn(b"register_context_engine(", source[:8192])
        root = ast.parse(source)
        self.assertFalse(any(isinstance(n, ast.ImportFrom) and n.level for n in ast.walk(root)))
        self.assertFalse(any(isinstance(n, ast.ClassDef) and n.name == "Turnmill" for n in root.body))

    def test_existing_settings(self):
        (self.home / "plugins").mkdir()
        settings = self.home / "config.yaml"
        settings.write_text("other: yes\n", "utf-8")
        self.create()
        self.assertEqual(2, install.remove(self.home))
        self.assertEqual("other: yes\n", settings.read_text("utf-8"))
        self.assertTrue((self.home / "plugins").is_dir())

    def test_round_trip(self):
        made = self.create(lines=True, fresh=True)
        self.assertEqual(made, install.verify(self.home))
        self.assertEqual(5, install.remove(self.home))
        self.assertFalse(list(self.home.iterdir()))

    def test_refuse_collisions(self):
        (self.home / "plugins/turnmill").mkdir(parents=True)
        with self.assertRaises(FileExistsError):
            self.create()
        with self.assertRaises(FileExistsError):
            self.create(fresh=True)
        self.assertFalse((self.home / install.RECEIPT).exists())

    def test_settings_drift(self):
        made = self.create(fresh=True)
        cfg = self.home / "config.yaml"
        cfg.write_bytes(made["config.yaml"] + b"\n")
        with self.assertRaises(ValueError):
            install.remove(self.home)
        self.assertTrue((self.home / install.RECEIPT).is_file())
        self.assertEqual(made["config.yaml"] + b"\n", cfg.read_bytes())
        self.assertTrue((self.home / "plugins/turnmill/__init__.py").is_file())

    def test_preserve_extra_files(self):
        self.create()
        note = self.home / "plugins/turnmill/notes.txt"
        note.write_text("preserve", "utf-8")
        install.remove(self.home)
        self.assertEqual("preserve", note.read_text("utf-8"))

    def test_hard_link_refused(self):
        self.create()
        src = self.home / "plugins/turnmill/__init__.py"
        dst = self.root / "also.py"
        try:
            os.link(src, dst)
        except OSError:
            self.skipTest("no filesystem link support")
        with self.assertRaises(ValueError):
            install.remove(self.home)
        self.assertTrue(src.is_file() and dst.is_file())

    def test_directory_replacement_refused(self):
        self.create()
        receipt = self.home / install.RECEIPT
        receipt.write_text('{"revision":"other"}', "utf-8")
        with self.assertRaises(ValueError):
            install.remove(self.home)
        self.assertTrue(receipt.exists())

    def test_malformed_receipt_never_removes(self):
        self.create()
        receipt = self.home / install.RECEIPT
        for bad in ("null", "42", "[]", "{}", '{"revision":42}'):
            receipt.write_text(bad, "utf-8")
            with self.assertRaises(ValueError):
                install.remove(self.home)
            self.assertTrue((self.home / "plugins/turnmill/__init__.py").is_file())

    def test_bytecode_folder_protected_across_reinstall(self):
        self.create(fresh=True)
        folder = self.home / "plugins/turnmill"
        cache = folder / "__pycache__"
        cache.mkdir()
        bytecode = cache / "foreign.pyc"
        bytecode.write_bytes(b"untouched")
        install.remove(self.home)
        with self.assertRaises(FileExistsError):
            self.create()
        self.assertEqual(bytecode.read_bytes(), b"untouched")
        self.assertFalse((self.home / install.RECEIPT).exists())
        folder.rename(self.root / "parked")
        self.create()
        self.assertEqual((self.root / "parked/__pycache__/foreign.pyc").read_bytes(), b"untouched")
        self.assertTrue(install.verify(self.home))

    def test_verified_rollback(self):
        with patch.object(install, "verify", side_effect=ValueError("interrupted check")):
            with self.assertRaises(ValueError):
                self.create(fresh=True, lines=True)
        self.assertFalse(list(self.home.iterdir()))

    def test_locked_plugin_restores_config_and_all_removed_files(self):
        initial = self.create(fresh=True, lines=True)
        unlink = Path.unlink
        def deny(path):
            if path == self.home / "plugins/turnmill/__init__.py":
                raise PermissionError("file is in use")
            return unlink(path)
        with patch.object(Path, "unlink", deny), self.assertRaises(PermissionError):
            install.remove(self.home)
        self.assertEqual(initial, install.verify(self.home))
        self.assertEqual(5, install.remove(self.home))


class LineCodec(unittest.TestCase):
    def setUp(self):
        # Only the guard threshold is substituted here. hermes_check.py uses the real module.
        fixture = SimpleNamespace(IDENTICAL_RESULT_STUB_MIN_CHARS=512)
        fake = patch.dict(sys.modules, {"agent.tool_guardrails": fixture})
        fake.start()
        self.addCleanup(fake.stop)

    @staticmethod
    def build(text, code=0):
        return json.dumps({"output": text, "exit_code": code, "error": None}, ensure_ascii=False)

    def test_expansion(self):
        text = "Start\n" + "The inspection line has not changed since the last observation.\n" * 300 + "End 14588"
        raw = self.build(text)
        packed = lines._pack(raw)
        self.assertTrue(packed)
        self.assertEqual(raw, lines.expand(packed))
        self.assertLess(len(packed), len(raw))

    def test_decline(self):
        text = "An identical record without a final answer during this operation.\n" * 250
        for x in (self.build(text, 1), self.build("short"), self.build(text + "[end of identical lines]"),
                  self.build("".join(f"Every entry {j} in the report is unique.\n" for j in range(410)))):
            self.assertIsNone(lines._pack(x))


if __name__ == "__main__":
    unittest.main()
