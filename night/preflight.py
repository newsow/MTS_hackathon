"""GPU fit/resume checks on longest real examples, separate from experiments."""
import argparse
import json
from pathlib import Path
from transformers import AutoTokenizer
from .common import rows, read_json, write_json, verify
from .protocol import encode
from .train import run


def main(root,job):
    root=Path(root);cfg=next(x for x in read_json(root/'jobs.json')['jobs'] if x['id']==job)
    tok=AutoTokenizer.from_pretrained(cfg['model_path'])
    data=rows(root/cfg['train']);lengths=[len(encode(tok,r,cfg['max_length'])['input_ids']) for r in data]
    longest=sorted(range(len(data)),key=lambda i:lengths[i],reverse=True)[:2]
    out=root/'preflight'/job;out.mkdir(parents=True,exist_ok=True)
    for split,values in [('train',[data[i] for i in longest]),('dev',rows(root/cfg['dev'])[:1]),('val',rows(root/cfg['val'])[:1])]:
        (out/f'{split}.jsonl').write_text('\n'.join(json.dumps(r,ensure_ascii=False) for r in values),encoding='utf8')
    cfg=dict(cfg,train='train.jsonl',dev='dev.jsonl',val='val.jsonl',steps=2,warmup=1,save_every=1,eval_every=2,batch=1,microbatch=1,max_new_tokens=8,gen_batch=1)
    write_json(out/'lengths.json',{'max_tokens':max(lengths),'calls':len(data),'longest_ids':[data[i]['call_id'] for i in longest]})
    run(cfg,out,stop_after=1);run(cfg,out)
    verify(out/'runs'/job/'checkpoint-000002')
    write_json(out/'passed.json',{'fit':True,'resume':True,'full_eval_trace':True,'max_tokens':max(lengths)})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--job',required=True);a=p.parse_args();main(a.root,a.job)
