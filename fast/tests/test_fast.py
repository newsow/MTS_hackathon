"""CPU tests without downloaded weights: python -m unittest discover -s fast/tests -t ."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from peft import LoraConfig, get_peft_model
from transformers import Qwen3Config, Qwen3ForCausalLM

from fast.generate import generate, make_batches
from fast.salvage import salvage
import fast.train as fast_train
from fast.train import backward_window, microbatch_loss, split_window
from training.train_lora import response_loss


def tiny_model(lora=True):
    torch.manual_seed(0)
    base = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=256,
        eos_token_id=2, pad_token_id=0, attention_dropout=0, tie_word_embeddings=True,
        use_sliding_window=False))
    if not lora:
        return base
    return get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", r=4, lora_alpha=8,
                                           lora_dropout=0, target_modules=["q_proj", "v_proj"]))


def example(call_id, prompt_len, response_len, weight, seed):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(3, 120, (prompt_len + response_len,), generator=g).tolist()
    ids[-1] = 2
    return {"call_id": call_id, "input_ids": ids, "labels": None,
            "response_start": prompt_len, "weight": weight}


class Salvage(unittest.TestCase):
    def test_valid_untouched(self):
        self.assertEqual(salvage('[{"t":1}]'), ('[{"t":1}]', "ok"))

    def test_truncated_keeps_complete_facts(self):
        text, status = salvage('[{"t":1,"v":"a}b"},{"t":2,"v":"x"},{"t":3,"v":"ob')
        self.assertEqual(status, "salvaged")
        self.assertEqual(json.loads(text), [{"t": 1, "v": "a}b"}, {"t": 2, "v": "x"}])

    def test_garbage(self):
        self.assertEqual(salvage("не json"), ("[]", "empty"))


class MicrobatchEquivalence(unittest.TestCase):
    """Left-padded micro-batches must give the same gradients as Emil's one-by-one loss."""

    def grads(self, model):
        return {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}

    def check(self, lora, checkpointing=False):
        examples = [example("a", 9, 4, 1.0, 1), example("b", 20, 7, 0.3, 2),
                    example("c", 5, 3, 1.0, 3), example("d", 14, 9, 0.3, 4),
                    example("e", 11, 2, 1.0, 5)]
        window = list(range(len(examples)))
        device = torch.device("cpu")

        model = tiny_model(lora)
        model.train()
        for e in examples:  # Emil: one call at a time, weight / len(window)
            (response_loss(model, e, device) * e["weight"] / len(window)).backward()
        reference = self.grads(model)

        model = tiny_model(lora)
        if checkpointing:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.train()
        for chunk in split_window(window, examples, 2):
            loss, _ = microbatch_loss(model, [examples[i] for i in chunk], len(window), 0, device, False)
            loss.backward()
        batched = self.grads(model)

        self.assertEqual(reference.keys(), batched.keys())
        for name in reference:
            torch.testing.assert_close(batched[name], reference[name], rtol=1e-4, atol=1e-6, msg=name)

    def test_lora(self):
        self.check(lora=True)

    def test_full(self):
        self.check(lora=False)

    def test_lora_checkpointing(self):
        self.check(lora=True, checkpointing=True)

    def test_window_unchanged(self):
        examples = [example(str(i), 3 + i % 5, 2, 1.0, i) for i in range(16)]
        chunks = split_window(list(range(16)), examples, 4)
        self.assertEqual(sorted(i for c in chunks for i in c), list(range(16)))
        self.assertTrue(all(len(c) <= 4 for c in chunks))


class TokenBudgetAndFallback(unittest.TestCase):
    def test_budget(self):
        examples = [example(str(i), 3 + (i * 7) % 40, 2, 1.0, i) for i in range(16)]
        chunks = split_window(list(range(16)), examples, 16, 60)
        self.assertEqual(sorted(i for c in chunks for i in c), list(range(16)))
        for c in chunks:
            longest = max(len(examples[i]["input_ids"]) for i in c)
            self.assertTrue(len(c) == 1 or len(c) * longest <= 60)
        self.assertGreater(max(len(c) for c in chunks), 1)  # short calls are packed together

    def test_oom_fallback_gives_same_gradients(self):
        examples = [example("a", 9, 4, 1.0, 1), example("b", 20, 7, 0.3, 2),
                    example("c", 5, 3, 1.0, 3), example("d", 14, 9, 0.3, 4)]
        window, device = list(range(4)), torch.device("cpu")
        args = SimpleNamespace(microbatch=4, microbatch_tokens=0, checkpointing=False)
        scaler = torch.amp.GradScaler("cuda", enabled=False)

        def run(fail):
            model = tiny_model(True)
            model.train()
            optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0)
            real = fast_train.microbatch_loss
            def flaky(m, exs, *a):
                loss, losses = real(m, exs, *a)
                if fail and len(exs) > 1:
                    loss.backward(retain_graph=True)  # leave partial gradients behind
                    raise torch.cuda.OutOfMemoryError("simulated")
                return loss, losses
            fast_train.microbatch_loss = flaky
            try:
                loss, fell_back = backward_window(model, optimizer, window, examples, args, 0,
                                                  device, False, scaler)
            finally:
                fast_train.microbatch_loss = real
            grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
            return loss, fell_back, grads

        loss_ref, fb_ref, ref = run(False)
        loss_fb, fb, got = run(True)
        self.assertFalse(fb_ref)
        self.assertTrue(fb)
        self.assertAlmostEqual(loss_ref, loss_fb, places=5)
        for name in ref:
            torch.testing.assert_close(got[name], ref[name], rtol=1e-4, atol=1e-6, msg=name)


class DataV3(unittest.TestCase):
    def test_empty_names_become_placeholder(self):
        from fast.data_v3 import fix_target
        fixed = json.loads(fix_target('[{"t":1,"o":"ticket","on":"","a":"ticket_status","v":"x","p":1,"from":"now","to":null},'
                                      '{"t":2,"o":"client","on":"Анна","a":"tariff","v":"y","p":1,"from":"far","to":null}]'))
        self.assertEqual([f["on"] for f in fixed], ["-", "Анна"])


class Batching(unittest.TestCase):
    def test_token_budget(self):
        batches = make_batches([100, 90, 80, 10, 10, 10], max_batch=4, token_budget=200)
        self.assertEqual(sorted(i for b in batches for i in b), list(range(6)))
        self.assertTrue(all(len(b) * max([100, 90, 80, 10, 10, 10][i] for i in b) <= 200 or len(b) == 1
                            for b in batches))


class TinyTokenizer:
    eos_token_id, pad_token_id = 2, 0

    def apply_chat_template(self, messages, **kwargs):
        return [1, 4, 5, 6] + [7] * (len(messages[1]["content"]) % 5)

    def decode(self, tokens, **kwargs):
        return "[]"


class Generation(unittest.TestCase):
    def test_order_resume_and_files(self):
        model = tiny_model(lora=True)
        rows = [{"call_id": f"c{i}", "prompt": "x" * i} for i in range(7)]
        calls = {r["call_id"]: {"call_id": r["call_id"], "started_at": "2026-05-19T10:00:00",
                                "turns": [{"idx": 0, "speaker": "client", "text": "t"}]} for r in rows}
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            preds, records = generate(model, TinyTokenizer(), rows[:3], calls, out, "val",
                                      device=torch.device("cpu"), max_new_tokens=3, max_batch=2,
                                      fp16=False)
            raw = out / "val_raw_predictions.jsonl"
            first = raw.read_text(encoding="utf-8")
            raw.write_text(first + '{"call_id": "c5", "tex', encoding="utf-8")  # partial line
            preds, records = generate(model, TinyTokenizer(), rows, calls, out, "val",
                                      device=torch.device("cpu"), max_new_tokens=3, max_batch=2,
                                      fp16=False)
            self.assertEqual([r["call_id"] for r in records], [r["call_id"] for r in rows])
            self.assertEqual(len(raw.read_text(encoding="utf-8").splitlines()), 7)
            self.assertTrue((out / "val_predictions.jsonl").exists())
            self.assertTrue(all(r["salvage"] == "ok" for r in records))


if __name__ == "__main__":
    unittest.main()
