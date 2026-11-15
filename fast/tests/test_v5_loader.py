"""V5 mode of fast.data_official: composition against V4 and refusal on dev/val leakage."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from fast.data_official import PATHS, V5_PATH, load_official

ROOT = Path(__file__).resolve().parents[2]


def fake_root(v5_rows):
    tmp = Path(tempfile.mkdtemp())
    for rel in list(PATHS.values()) + ["docs/data/case_metrics.py"]:
        (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, tmp / rel)
    (tmp / V5_PATH).parent.mkdir(parents=True, exist_ok=True)
    (tmp / V5_PATH).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in v5_rows), encoding="utf-8")
    return tmp


def rows(rel):
    return [json.loads(l) for l in (ROOT / rel).read_text(encoding="utf-8").splitlines() if l.strip()]


class V5Loader(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v4 = rows(PATHS["v4"])
        cls.dev = rows(PATHS["dev"])

    def test_composition_against_v4(self):
        v5 = [dict(r) for r in self.v4[:-10]]           # drop 10 V4 rows
        v5[0]["target"] = "[]"                          # same call, changed answer
        extra = dict(self.v4[-1], call_id="state_syn_v5_test_0001")  # new synthetic row (V4 prompt, new id)
        root = fake_root(v5 + [extra])
        try:
            data, manifest = load_official(root, "v5")
        finally:
            shutil.rmtree(root)
        c = manifest["v5_composition"]
        self.assertEqual(c["rows"], len(self.v4) - 10 + 1)
        self.assertEqual(c["same_call_changed_vs_v4"], 1)
        self.assertEqual(c["new_vs_v4"], 1)
        self.assertEqual(c["v4_rows_dropped"], 10)
        self.assertEqual(manifest["train_version"], "v5")
        self.assertEqual(len(data["v5"]), c["rows"])

    def test_refuses_dev_call(self):
        root = fake_root(self.v4 + [self.dev[0]])
        try:
            with self.assertRaisesRegex(ValueError, "dev/val"):
                load_official(root, "v5")
        finally:
            shutil.rmtree(root)

    def test_missing_file(self):
        root = fake_root([])
        (root / V5_PATH).unlink()
        try:
            with self.assertRaises(FileNotFoundError):
                load_official(root, "v5")
        finally:
            shutil.rmtree(root)


if __name__ == "__main__":
    unittest.main()
