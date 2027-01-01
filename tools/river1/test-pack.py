"""Small file tests for the streaming packer. No model or network required."""
import base64
import hashlib
from pathlib import Path
import tempfile
import unittest
import zlib

from pack import pack, shard_name, use_numbered_source


class PackTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / "source"
        self.src.mkdir()
        sources = []
        self.expected = b"packed header"
        self.part = {"name":"demo.gguf", "sources":sources,
                     "header":base64.b64encode(zlib.compress(self.expected)).decode()}
        for i in range(3):
            prefix = bytes([i])*16
            data = bytes([91+i])*(333+i)
            path = self.src/str(i)
            path.write_bytes(prefix+data)
            sources.append(dict(path=path.name,size=len(prefix+data),skip=len(prefix),
                                sha256=hashlib.sha256(prefix+data).hexdigest()))
            self.expected += data
        self.part["size"] = len(self.expected)
        self.dst = self.root/self.part["name"]

    def run_pack(self):
        pack(self.src, self.root, None, self.part)

    def test_completed(self):
        self.run_pack()
        self.assertEqual(self.dst.read_bytes(),self.expected)
        self.run_pack()
        self.dst.write_bytes(b"0"*len(self.expected))
        with self.assertRaises(ValueError):
            self.run_pack()

    def test_numbered_source(self):
        entries = [dict(path=str(i), sha256=f"{i:064x}") for i in range(1,131)]
        recipe = {"parts":[{"sources":entries}]}
        use_numbered_source(self.src, recipe)
        self.assertEqual(entries[0]["path"], "1")
        for i in range(1,131):
            (self.src/shard_name(i)).touch()
        lines = [f"{i:064x}  {shard_name(131-i)}\n" for i in range(1,131)]
        sums = self.src/"SHA256SUMS"
        sums.write_text("".join(lines[:-1]))
        with self.assertRaises(ValueError):
            use_numbered_source(self.src, recipe)
        sums.write_text("".join(lines))
        use_numbered_source(self.src, recipe)
        self.assertEqual(entries[0]["path"], shard_name(130))
        self.assertEqual(entries[-1]["path"], shard_name(1))
        (self.src/shard_name(66)).unlink()
        with self.assertRaises(ValueError):
            use_numbered_source(self.src, recipe)

    def test_resume(self):
        p = self.src/"1"
        original = p.read_bytes()
        p.write_bytes(b"!"*len(original))
        with self.assertRaises(ValueError):
            self.run_pack()
        self.assertFalse(self.dst.exists())
        p.write_bytes(original)
        (self.src/"0").unlink()
        self.run_pack()
        self.assertEqual(self.dst.read_bytes(),self.expected)

    def test_partial_corruption(self):
        (self.src/"1").unlink()
        with self.assertRaises(FileNotFoundError):
            self.run_pack()
        with self.dst.with_suffix(".partial").open("r+b") as f:
            f.seek(-1,2)
            f.write(b"!")
        with self.assertRaises(ValueError):
            self.run_pack()


if __name__ == "__main__":
    unittest.main()
