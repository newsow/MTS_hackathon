"""Offline real-ML integration test. RANDOM tiny Qwen3: results are NOT baseline quality."""
from __future__ import annotations
import argparse
import math
from pathlib import Path
from .common import fresh_dir, load_json, provenance, read_jsonl, save_json, write_jsonl
from .codec import encode
from .prepare import prepare
from .predict import run_prediction
from .prompts import messages
from .train import CompletionCollator, run_training
from .tests.test_core import sample


def run(output):
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers, decoders
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM, Trainer, TrainerCallback
    from unittest.mock import patch
    from peft import PeftModel
    torch.manual_seed(42)
    torch.set_num_threads(2)
    out = fresh_dir(output)
    calls = [sample(f"test{i}:call1") for i in range(10)]
    source = out / "fixture.jsonl"
    write_jsonl(source, calls)
    prepare(source, out / "prepared", dev_fraction=.2)
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=1200, special_tokens=["<unk>", "<|im_start|>", "<|im_end|>", "<pad>"])
    corpus = [m["content"] for c in calls for mode in ("sft", "fewshot") for m in messages(c, mode)]
    tokenizer.train_from_iterator(corpus + [encode(c) for c in calls], trainer=trainer)
    tok = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="<unk>", eos_token="<|im_end|>", pad_token="<pad>")
    tok.chat_template = "{% for m in messages %}{{ '<|im_start|>' + m['role'] + '\n' + m['content'] + '<|im_end|>\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% if enable_thinking is defined and not enable_thinking %}{{ '<think>\n\n</think>\n\n' }}{% endif %}{% endif %}"
    base = out / "tiny-base"
    config = Qwen3Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                        num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=2048,
                        eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id, tie_word_embeddings=True)
    model = Qwen3ForCausalLM(config)
    model.save_pretrained(base)
    tok.save_pretrained(base)
    initial = {n: p.detach().clone() for n,p in model.named_parameters()}
    batch = CompletionCollator(tok.eos_token_id)([
        {"input_ids": [4,tok.eos_token_id], "attention_mask": [1,1], "labels": [-100,tok.eos_token_id]},
        {"input_ids": [4], "attention_mask": [1], "labels": [4]}])
    assert batch["labels"][0,-1].item() == tok.eos_token_id
    assert batch["labels"][1,-1].item() == -100
    report = {"kind": "random_tiny_Qwen3_pipeline_smoke_NOT_model_quality", "parameters": sum(p.numel() for p in model.parameters()),
              "environment": provenance(), "runs": {}, "assertions": ["collator preserves EOS and masks padding"]}
    b0 = load_json(Path(__file__).parent / "B0" / "config.json")
    b0.update(model_name=str(base), max_length=2048, max_new_tokens=8, warmup_calls=1, cpu_threads=2)
    report["runs"]["B0"] = run_prediction(b0, source, out / "B0-pred", device="cpu", limit=2)
    for label in ("B1", "B2"):
        cfg = load_json(Path(__file__).parent / label / "config.json")
        cfg.update(max_length=2048, max_new_tokens=8, batch_size=1, gradient_accumulation_steps=1,
                   lora_rank=4, lora_alpha=8, cpu_threads=2, warmup_calls=0, warmup_ratio=0.0)
        resume = None
        if label == "B1":
            class SimulatedInterruption(Exception):
                pass
            class InterruptAfterSave(TrainerCallback):
                def on_save(self, args, state, control, **kwargs):
                    raise SimulatedInterruption("Checkpoint fully saved; simulate interrupted process")
            original_train = Trainer.train
            def interrupted_train(self, *args, **kwargs):
                self.add_callback(InterruptAfterSave())
                return original_train(self, *args, **kwargs)
            with patch.object(Trainer, "train", interrupted_train):
                try:
                    run_training(cfg, out / "prepared", out / label, "cpu", str(base),
                                 max_steps=2, train_limit=2, eval_limit=1, eval_steps=1)
                except SimulatedInterruption:
                    pass
                else:
                    raise AssertionError("Interruption callback was not invoked")
            resume = str(out / label / "checkpoint-1")
        result = run_training(cfg, out / "prepared", out / label, "cpu", str(base),
                              max_steps=2 if label == "B1" else 3, train_limit=2, eval_limit=1,
                              eval_steps=1 if label == "B1" else 2, resume=resume)
        assert math.isfinite(result["trainer_metrics"]["train_loss"])
        final = Path(result["final"])
        if label == "B1":
            loaded = PeftModel.from_pretrained(Qwen3ForCausalLM.from_pretrained(base), final)
            assert any(torch.count_nonzero(p).item() for n,p in loaded.named_parameters() if "lora_B" in n)
            base_params = dict(loaded.get_base_model().named_parameters())
            for n,p in initial.items():
                target = n if n in base_params else n.replace(".weight", ".base_layer.weight")
                assert torch.equal(p, base_params[target].detach()), f"Frozen weight changed: {n}"
            loaded.eval()
            ids = torch.tensor([[4,5,6]])
            with torch.no_grad():
                logits = loaded(ids).logits
                merged = loaded.merge_and_unload()
                merged_logits = merged(ids).logits
            assert torch.allclose(logits, merged_logits, atol=1e-5, rtol=1e-4)
            report["assertions"].append("B1 LoRA updated; base unchanged; merge logits equivalent within tolerance")
            report["assertions"].append("B1 resumed optimizer, scheduler and RNG state after simulated interruption at checkpoint-1")
        else:
            loaded = Qwen3ForCausalLM.from_pretrained(final)
            assert any(not torch.equal(p, dict(loaded.named_parameters())[n].detach()) for n,p in initial.items())
            assert result["trainable_parameters"] == result["parameters"]
            assert loaded.get_input_embeddings().weight.data_ptr() == loaded.get_output_embeddings().weight.data_ptr()
            assert (out / label / "dev_evaluations" / "step-3" / "metrics.json").is_file()
            report["assertions"].append("B2 final step evaluated and saved even outside the regular save interval; tied output weights preserved")
            report["assertions"].append("B2 all parameters trainable; full checkpoint weights changed")
        speed = run_prediction(cfg, source, out / (label+"-pred"), str(final), "cpu", limit=2)
        assert len(read_jsonl(out / (label+"-pred") / "predictions.jsonl")) == 2
        report["runs"][label] = {"train": result, "predict": speed}
    report["assertions"].append("B0/B1/B2 inference; generation evaluation; checkpoint selection and save/reload completed")
    save_json(out / "smoke_report.json", report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True)
    p.add_argument("--report", help="Optional copy of machine report outside ignored artifacts")
    a = p.parse_args()
    result = run(a.output)
    if a.report:
        save_json(a.report, result)
    print("PASS: real tiny-model smoke test. No production model quality was measured.")


if __name__ == "__main__":
    main()
