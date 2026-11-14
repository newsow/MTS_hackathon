import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from fast.generate import generate
from fast.lines import SYSTEM_LINES

LINE = "7|client|Анна|action|замена батареек|1|now|"


class Tokenizer:
    eos_token_id, pad_token_id = 2, 0

    def apply_chat_template(self, messages, **kwargs):
        self.system = messages[0]["content"]
        return [1, 5]

    def decode(self, tokens, **kwargs):
        if tokens == [2]:
            return ""
        if tokens == [3, 2]:
            return LINE + "\nbroken"
        return LINE + "\n" + LINE


class Model:
    def __init__(self):
        self.training = True
        self.config = SimpleNamespace(use_cache=False)

    def eval(self):
        self.training = False

    def train(self, mode):
        self.training = mode

    def generate(self, input_ids, **kwargs):
        return torch.cat((input_ids, torch.tensor([[2, 0], [3, 2], [4, 4]])), dim=1)


class LinesGeneration(unittest.TestCase):
    def test_eos_bad_line_limit_and_resume(self):
        rows = [{"call_id": str(i), "prompt": "call"} for i in range(3)]
        calls = {row["call_id"]: {
            "call_id": row["call_id"], "started_at": "2026-05-19T10:00:00",
            "turns": [{"idx": 7, "speaker": "client", "text": "замена батареек"}],
        } for row in rows}
        model, tokenizer = Model(), Tokenizer()
        with tempfile.TemporaryDirectory() as tmp:
            kwargs = dict(device=torch.device("cpu"), max_new_tokens=2,
                          fp16=False, fmt="lines")
            preds, records = generate(model, tokenizer, rows, calls, tmp, "val", **kwargs)
            self.assertEqual(tokenizer.system, SYSTEM_LINES)
            self.assertEqual([len(p["facts"]) for p in preds], [0, 1, 1])
            self.assertEqual([r["bad_lines"] for r in records], [0, 1, 0])
            self.assertEqual([r["hit_token_limit"] for r in records], [False, False, True])
            self.assertIsNone(records[0]["parse_error"])
            self.assertTrue(model.training)
            self.assertFalse(model.config.use_cache)
            self.assertEqual(generate(model, tokenizer, rows, calls, tmp, "val", **kwargs),
                             (preds, records))
            with self.assertRaisesRegex(ValueError, "another response format"):
                generate(model, tokenizer, rows, calls, Path(tmp), "val",
                         device=torch.device("cpu"), fmt="json")


if __name__ == "__main__":
    unittest.main()
