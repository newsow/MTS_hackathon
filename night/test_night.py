"""CPU integration: real tiny Qwen3, full FT, each optimizer, exact resume, traces."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from .common import rows, verify, write_json
from .protocol import metrics
from .train import run

BASE=Path(__file__).resolve().parent/'work/tiny-test-base'


def make_tiny_base():
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast,Qwen3Config,Qwen3ForCausalLM
    torch.manual_seed(7)
    words=['[UNK]','[BOS]','[EOS]','[PAD]','DATE','C','интернет','работает','t','o','on','a','v','p','from','to','service','service_state','now','null','0','1','{','}','[',']',':',',','"']
    tokenizer=Tokenizer(WordLevel({w:i for i,w in enumerate(words)},unk_token='[UNK]'));tokenizer.pre_tokenizer=Whitespace()
    tok=PreTrainedTokenizerFast(tokenizer_object=tokenizer,unk_token='[UNK]',bos_token='[BOS]',eos_token='[EOS]',pad_token='[PAD]')
    tok.chat_template="{% for message in messages %}{{ message['role'] + ': ' + message['content'] + '\\n' }}{% endfor %}{% if add_generation_prompt %}assistant: {% endif %}"
    config=Qwen3Config(vocab_size=len(words),hidden_size=32,intermediate_size=64,num_hidden_layers=1,
        num_attention_heads=4,num_key_value_heads=2,head_dim=8,max_position_embeddings=2048,bos_token_id=1,eos_token_id=2,pad_token_id=3,tie_word_embeddings=True)
    BASE.mkdir(parents=True,exist_ok=True);tok.save_pretrained(BASE);Qwen3ForCausalLM(config).save_pretrained(BASE)


class Integration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):make_tiny_base()
    def test_official_runtime_fix(self):
        import importlib.util
        from datetime import date
        spec=importlib.util.spec_from_file_location('scorer',Path(__file__).parent/'vendor/case_metrics_v2_1_runtimefix.py')
        m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
        self.assertEqual(m.VERSION,'2.1')
        self.assertEqual(m.recover_dates('через две недели',date(2026,1,1)),{date(2026,1,14),date(2026,1,15),date(2026,1,16)})
        self.assertEqual(m.recover_dates('позапрошлый день',date(2026,1,10)),{date(2026,1,7),date(2026,1,6)})

    def test_missing_predictions_rejected(self):
        with self.assertRaises(ValueError):metrics([{}],[])

    def setup_root(self,root):
        for split,count in [('train',3),('dev',1),('val',1)]:
            entries=[{'call_id':f'{split}{i}:call0000','prompt':'DATE: 2026-01-01 (чт)\n[0] C: интернет работает',
                'target':json.dumps([dict(t=0,o='service',on='',a='service_state',v='работает',p=1,**{'from':'now','to':None})],ensure_ascii=False),
                'weight':.3 if i==1 else 1.0} for i in range(count)]
            (root/f'{split}.jsonl').write_text('\n'.join(json.dumps(x,ensure_ascii=False) for x in entries),encoding='utf8')
        return dict(id='test',model_path=str(BASE),train='train.jsonl',dev='dev.jsonl',val='val.jsonl',
            seed=42,method='lora',optimizer='adamw',lr=1e-4,batch=2,microbatch=1,token_budget=2000,
            max_length=2048,max_new_tokens=3,steps=3,warmup=1,save_every=1,eval_every=2,gen_batch=1,checkpointing=False)

    def test_resume_and_optimizers(self):
        from safetensors.torch import load_file
        import torch
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);cfg=self.setup_root(root)
            self.assertEqual(metrics(rows(root/'dev.jsonl'),[rows(root/'dev.jsonl')[0]['target']])['temporal_f1'],1)
            run(cfg,root,'cpu')
            resumed=dict(cfg,id='resumed')
            run(resumed,root,'cpu',stop_after=1);run(resumed,root,'cpu')
            a=load_file(root/'runs/test/checkpoint-000003/model/adapter_model.safetensors')
            b=load_file(root/'runs/resumed/checkpoint-000003/model/adapter_model.safetensors')
            for k in a:self.assertTrue(torch.equal(a[k],b[k]),k)
            del a,b
            for opt in ['radam','adafactor','loraplus']:
                run(dict(cfg,id=opt,optimizer=opt,steps=1),root,'cpu')
            run(dict(cfg,id='full',method='full',steps=1),root,'cpu')
            run(dict(cfg,id='warm',steps=1,initial_adapter=str(root/'runs/test/checkpoint-000003/model')),root,'cpu')
            check=root/'runs/full/checkpoint-000001';verify(check)
            (check/'config.json').write_text('corrupted',encoding='utf8')
            with self.assertRaises(ValueError):verify(check)
            for p in (root/'runs').glob('*/evaluations/*/complete.json'):
                meta=json.loads(p.read_text());self.assertEqual(meta['calls'],1)
                self.assertEqual(len(rows(p.parent/meta['trace_file'])),1)


if __name__=='__main__':unittest.main()
