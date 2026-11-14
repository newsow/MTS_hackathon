"""CPU tests, no downloaded model weights: python -m unittest discover -s tests -v."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import Qwen3Config, Qwen3ForCausalLM

from src.rules.dates import label_to_date
from training.data import encode, preflight, read_jsonl, score
from training.train_lora import adapter_hash, predict, response_loss, train


class TinyTokenizer:
    eos_token_id, pad_token_id = 2, 0

    def apply_chat_template(self, messages, **kwargs):
        if kwargs != dict(tokenize=True, add_generation_prompt=True, enable_thinking=False):
            raise AssertionError(kwargs)
        return [1, 4, 5, 6]

    def encode(self, text, **kwargs):
        return [3 + ord(c) % 100 for c in text]

    def decode(self, tokens, **kwargs):
        # The fixture decoder returns a valid empty prediction; actual generation still runs.
        return "[]"


def tiny_base():
    torch.manual_seed(42)
    return Qwen3ForCausalLM(Qwen3Config(
        vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        max_position_embeddings=128, eos_token_id=2, pad_token_id=0,
        attention_dropout=0, tie_word_embeddings=True, use_sliding_window=False))


def tiny_model():
    base = tiny_base()
    return get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", r=2, lora_alpha=4,
                                         lora_dropout=0, target_modules=["q_proj", "v_proj"]))


class CorpusChecks(unittest.TestCase):
    def test_oracle_and_pair(self):
        data, manifest, oracle = preflight()
        self.assertEqual(len(data["v1"]), 3732)
        self.assertEqual(len(manifest["changed_target_ids"]), 16)
        self.assertEqual(len(oracle), 383)
        self.assertEqual(manifest["oracle"]["official"]["grounding_turn"], 1.0)

    def test_calendar_boundaries(self):
        self.assertTrue(label_to_date("m-1", "2024-03-31T12:00:00").startswith("2024-02-29"))
        self.assertTrue(label_to_date("wd-:вт", "2026-05-19T12:00:00").startswith("2026-05-12"))
        self.assertTrue(label_to_date("d+1", "2025-12-31T12:00:00").startswith("2026-01-01"))

    def test_duplicate_predictions_rejected(self):
        with self.assertRaises(ValueError):
            score([{"call_id": "a", "facts": []}],
                  [{"call_id": "a", "facts": []}] * 2)


class LossAndTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.tokenizer = TinyTokenizer()

    def example(self, target="[]", weight=1.0):
        return encode(self.tokenizer, {"call_id": "a", "prompt": "source", "target": target,
                                       "weight": weight})

    def test_mask_and_eos(self):
        ex = self.example()
        start = ex["response_start"]
        self.assertEqual(ex["labels"][:start], [-100] * start)
        self.assertEqual(ex["labels"][start:], self.tokenizer.encode("[]") + [2])
        self.assertEqual(len(ex["input_ids"]), len(ex["labels"]))

    def test_response_loss_matches_full_masked_causal_loss(self):
        model = tiny_model().eval()
        ex = self.example('[{"t":1}]')
        actual = response_loss(model, ex, torch.device("cpu"))
        expected = model(input_ids=torch.tensor([ex["input_ids"]]),
                         labels=torch.tensor([ex["labels"]]), use_cache=False).loss
        torch.testing.assert_close(actual, expected)

    def test_weight_scales_gradient(self):
        model = tiny_model().eval()
        gradients = []
        for weight in (1.0, .3):
            model.zero_grad(set_to_none=True)
            (response_loss(model, self.example(), torch.device("cpu")) * weight).backward()
            gradients.append(torch.cat([p.grad.flatten().clone() for p in model.parameters()
                                        if p.requires_grad]))
        self.assertGreater(gradients[0].norm().item(), 0)
        torch.testing.assert_close(gradients[1], gradients[0] * .3)

    def test_accumulation_matches_effective_batch(self):
        model = tiny_model().eval()
        examples = [self.example("[]", .3), self.example('[{"t":1}]', 1.0)]
        model.zero_grad(set_to_none=True)
        sum(response_loss(model, ex, torch.device("cpu")) * ex["weight"] / len(examples)
            for ex in examples).backward()
        combined = [p.grad.clone() for p in model.parameters() if p.requires_grad]
        model.zero_grad(set_to_none=True)
        for ex in examples:
            (response_loss(model, ex, torch.device("cpu")) * ex["weight"] / len(examples)).backward()
        for expected, p in zip(combined, [p for p in model.parameters() if p.requires_grad]):
            torch.testing.assert_close(p.grad, expected)

    def test_train_save_reload_and_prediction_journal(self):
        model = tiny_model()
        initial = adapter_hash(model)
        row = {"call_id": "a", "prompt": "source", "target": "[]", "weight": 1.0}
        call = {"call_id": "a", "started_at": "2026-05-19T12:00:00", "turns": []}
        args = SimpleNamespace(lr=.01, effective_batch=2, epochs=1, seed=42, max_new_tokens=4)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            train(model, self.tokenizer, [self.example(), self.example(weight=.3)], [row],
                  [call | {"facts": []}], {"a": call}, args, out, torch.device("cpu"))
            self.assertNotEqual(adapter_hash(model), initial)
            self.assertTrue((out/"adapter_best/adapter_model.safetensors").exists())
            self.assertTrue((out/"adapter_last/adapter_model.safetensors").exists())
            restored = PeftModel.from_pretrained(tiny_base(), out/"adapter_best")
            self.assertEqual(adapter_hash(model), adapter_hash(restored))
            result = predict(restored, self.tokenizer, [row], {"a": call}, out, "val", 4,
                             torch.device("cpu"))
            self.assertEqual(result[0]["facts"], [])
            # Re-entering inference reuses complete rows instead of duplicating them.
            predict(restored, self.tokenizer, [row], {"a": call}, out, "val", 4, torch.device("cpu"))
            self.assertEqual(len(read_jsonl(out/"val_raw_predictions.jsonl")), 1)
            with (out/"val_raw_predictions.jsonl").open("a") as stream:
                stream.write('{"partial":')
            predict(restored, self.tokenizer, [row], {"a": call}, out, "val", 4, torch.device("cpu"))
            self.assertEqual(len(read_jsonl(out/"val_predictions.jsonl")), 1)
            self.assertIn("official", score([call | {"facts": []}], result))


if __name__ == "__main__":
    unittest.main()
