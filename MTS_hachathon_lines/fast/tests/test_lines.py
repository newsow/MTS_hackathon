import json
import unittest

from fast.data import encode, prefix_ids, system_for
from fast.lines import from_lines, to_lines
from training.data import encode as json_encode


class Tokenizer:
    eos_token_id = 99

    def apply_chat_template(self, messages, **kwargs):
        self.messages, self.options = messages, kwargs
        return [ord(c) for c in str(messages)]

    def encode(self, text, **kwargs):
        return [ord(c) for c in text]


class Lines(unittest.TestCase):
    line = "7|client|-|action|x|1|d-1|"

    def test_round_trip_order_duplicates_and_null(self):
        text, bad = from_lines(self.line)
        facts = json.loads(text) * 2
        lines = to_lines(json.dumps(facts))
        self.assertEqual(lines, self.line + "\n" + self.line)
        self.assertEqual(json.loads(from_lines(lines)[0]), facts)
        self.assertEqual(bad, 0)
        self.assertIsNone(facts[0]["to"])

    def test_truncation_discards_even_a_valid_final_line(self):
        self.assertEqual(json.loads(from_lines(self.line, drop_last=True)[0]), [])
        self.assertEqual(len(json.loads(from_lines(self.line)[0])), 1)
        self.assertEqual(len(json.loads(from_lines(self.line + "\n" + self.line, True)[0])), 1)

    def test_bad_lines_are_local(self):
        text = "\n".join([self.line, "7|client|-|action|x|1|now",
                          "7|client|-|action|x|2|now|", "7|client|-|action|x|1||",
                          "x|client|-|action|x|1|now|", self.line])
        fixed, bad = from_lines(text)
        self.assertEqual(bad, 4)
        self.assertEqual(len(json.loads(fixed)), 2)

    def test_empty_and_spaces(self):
        self.assertEqual(to_lines("[]"), "")
        self.assertEqual(from_lines("\n \n"), ("[]", 0))
        self.assertEqual(from_lines(" " + self.line.replace("|", " | ") + " "),
                         from_lines(self.line))

    def test_source_separator_fails_instead_of_changing_target(self):
        facts = json.loads(from_lines(self.line)[0])
        for value in ("x|y", "x\ny", " x"):
            facts[0]["v"] = value
            with self.assertRaises(ValueError):
                to_lines(json.dumps(facts))

    def test_shared_prompt_and_eos_for_empty_answer(self):
        tokenizer = Tokenizer()
        row = {"call_id": "a", "prompt": "DATE: x", "target": "", "weight": .3}
        system = system_for("lines")
        encoded = encode(tokenizer, row, system)
        prefix = prefix_ids(tokenizer, row["prompt"], system)
        self.assertEqual(encoded["input_ids"], prefix + [99])
        self.assertEqual(encoded["labels"], [-100] * len(prefix) + [99])
        self.assertEqual(tokenizer.messages[0]["content"], system)
        self.assertEqual(tokenizer.options, dict(tokenize=True, add_generation_prompt=True,
                                                enable_thinking=False))

    def test_json_encoding_unchanged(self):
        tokenizer = Tokenizer()
        row = {"call_id": "a", "prompt": "DATE: x", "target": "[]", "weight": 1.0}
        self.assertEqual(encode(tokenizer, row, system_for("json")), json_encode(tokenizer, row))


if __name__ == "__main__":
    unittest.main()
