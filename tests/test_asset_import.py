"""Local asset import checks use tiny fixtures and require no external assets."""

from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import import_assets


class AssetImportTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "source"
        self.source.mkdir()
        self.destination = self.root / "destination"

    def asset(self, name, content):
        path = self.source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        return {"file": name, "bytes": len(content),
                "sha256": hashlib.sha256(content).hexdigest()}

    def test_matching_assets_copy_once_and_repeat_is_idempotent(self):
        entries = [self.asset("d1/flat.onnx", b"fixture-policy"),
                   self.asset("d1/urdf/robot.urdf", b"<robot />")]
        first = import_assets.import_group(self.source, self.destination, entries)
        self.assertEqual(first, {"verified": 2, "copied": 2})
        for item in entries:
            self.assertEqual((self.destination / item["file"]).read_bytes(),
                             (self.source / item["file"]).read_bytes())
        second = import_assets.import_group(self.source, self.destination, entries)
        self.assertEqual(second, {"verified": 2, "copied": 0})

    def test_wrong_source_hash_leaves_all_destinations_unwritten(self):
        entries = [self.asset("first.bin", b"first"),
                   self.asset("nested/second.bin", b"second")]
        # Keep the byte count unchanged so this specifically exercises hashing.
        (self.source / "nested/second.bin").write_bytes(b"broken")
        with self.assertRaisesRegex(ValueError, "mismatched source"):
            import_assets.import_group(self.source, self.destination, entries)
        self.assertFalse(self.destination.exists())

    def test_conflicting_destination_is_preserved_before_any_copy(self):
        entries = [self.asset("first.bin", b"first"),
                   self.asset("nested/second.bin", b"second")]
        conflicting = self.destination / "nested/second.bin"
        conflicting.parent.mkdir(parents=True)
        conflicting.write_bytes(b"local-change")
        with self.assertRaisesRegex(ValueError, "destination differs"):
            import_assets.import_group(self.source, self.destination, entries)
        self.assertEqual(conflicting.read_bytes(), b"local-change")
        self.assertFalse((self.destination / "first.bin").exists())

    def test_traversal_absolute_and_symlink_escape_are_rejected(self):
        item = self.asset("valid.bin", b"fixture")
        for name in ("../escape.bin", "nested/../../escape.bin",
                     str(self.root / "absolute.bin")):
            with self.subTest(path=name):
                with self.assertRaisesRegex(ValueError, "relative"):
                    import_assets.import_group(
                        self.source, self.destination, [{**item, "file": name}])
        outside = self.root / "outside"
        outside.mkdir()
        (outside / "valid.bin").write_bytes(b"fixture")
        (self.source / "escape").symlink_to(outside, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "outside"):
            import_assets.import_group(self.source, self.destination,
                                       [{**item, "file": "escape/valid.bin"}])
        self.assertFalse(self.destination.exists())

    def test_check_only_cli_validates_without_writing_assets(self):
        entries = [self.asset("d1/flat.onnx", b"fixture-policy")]
        package = self.root / "package"
        policies = package / "assets/policies"
        policies.mkdir(parents=True)
        manifest = policies / "manifest.json"
        manifest.write_text(json.dumps({"policies": entries}), encoding="utf-8")
        before = manifest.read_bytes()
        output = io.StringIO()
        with patch.object(import_assets, "ROOT", package), redirect_stdout(output):
            status = import_assets.main(["--policies-root", str(self.source), "--check-only"])
        self.assertEqual(status, 0)
        self.assertEqual(json.loads(output.getvalue()),
                         {"status": "VERIFIED", "groups": {
                             "policies": {"verified": 1, "copied": 0}}})
        self.assertEqual(manifest.read_bytes(), before)
        self.assertEqual(list(policies.iterdir()), [manifest])


if __name__ == "__main__":
    unittest.main()
