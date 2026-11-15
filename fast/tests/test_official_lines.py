"""Official v2.1 mode: data checks and a lossless lines round trip on the official gold (CPU, no weights)."""
import json
import unittest

from fast.lines import from_lines, to_lines
from training.data import ROOT, assemble, score, without_gold


@unittest.skipUnless((ROOT / "docs/data/official_v2_1/val.jsonl").exists() and (ROOT / "data_v4/train_fit.jsonl").exists(),
                     "official package or data_v4 missing")
class OfficialLines(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from fast.data_official import load_official
        cls.data, cls.manifest = load_official(ROOT)

    def test_counts_and_oracle(self):
        self.assertEqual(self.manifest["v4_real_rows"], 3732)
        self.assertEqual(self.manifest["v4_synthetic_rows"], 316)
        o = self.manifest["oracle"]["official"]
        self.assertEqual((o["fact_precision"], o["fact_recall"], o["grounding_turn"]), (1.0, 1.0, 1.0))

    def test_lines_round_trip_is_lossless(self):
        gold = {c["call_id"]: c for c in self.data["gold_val"]}
        json_pred, lines_pred = [], []
        for row in self.data["val"]:
            call = without_gold(gold[row["call_id"]])
            a = assemble(call, row["target"])
            fixed, bad = from_lines(to_lines(row["target"]))
            b = assemble(call, fixed)
            self.assertEqual(bad, 0)
            self.assertEqual(json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))
            json_pred.append(a); lines_pred.append(b)
        self.assertEqual(score(self.data["gold_val"], json_pred)["official"], score(self.data["gold_val"], lines_pred)["official"])

    def test_v4_targets_convert(self):
        for row in self.data["v4"]:
            from_lines(to_lines(row["target"]))  # raises on separators / line breaks in any field


if __name__ == "__main__":
    unittest.main()
