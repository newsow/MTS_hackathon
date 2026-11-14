"""Prepare immutable inputs and pinned model snapshots inside a NEW run root."""
import argparse
import platform
import shutil
from pathlib import Path
from .common import digest, file_manifest, write_json


def prepare(root):
    import torch, transformers, peft
    from huggingface_hub import HfApi, snapshot_download
    root=Path(root)
    if (root/'jobs.json').exists():raise FileExistsError('Already prepared; refuse to replace jobs')
    base=Path('/srv/mlteam/shared/hf/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca')
    models={}
    for name,repo in [('small','Qwen/Qwen3-0.6B'),('large','Qwen/Qwen2.5-1.5B-Instruct')]:
        sha='c1899de289a04d12100db370d81485cdf75e47ca' if name=='small' else HfApi().model_info(repo).sha
        path=str(base) if name=='small' else snapshot_download(repo,revision=sha,cache_dir=str(root/'hf'),
            allow_patterns=['*.json','*.safetensors','*.jinja','*.txt','*.model','LICENSE','README.md'])
        models[name]={'repo':repo,'revision':sha,'path':path,'files':file_manifest(path)}
        write_json(root/'models.json',models)
    initial=root/'initial_adapter'
    shutil.copytree('/srv/mlteam/artifacts/R3f_lora_v3_fast/model_best',initial)
    write_json(root/'initial_adapter_manifest.json',{'files':file_manifest(initial)})
    common=dict(official_root=str(root),vram_fraction=.88,seed=42,steps=300,batch=16,warmup=15,save_every=50,eval_every=150,max_length=16384,
        max_new_tokens=1024,microbatch=8,token_budget=7500,gen_batch=2,checkpointing=False,
        method='lora',optimizer='adamw',lr=1e-4,train='inputs/train_v3.jsonl',dev='inputs/dev_v3.jsonl',val='inputs/val_v3.jsonl',
        model_path=models['small']['path'],model_revision=models['small']['revision'])
    jobs=[]
    for ident,changes in [
        ('N01',dict(lr=5e-5,initial_adapter=str(initial))),
        ('N02',dict(lr=5e-5,initial_adapter=str(initial),train='inputs/train_v4.jsonl')),
        ('N03',{}),('N04',dict(optimizer='radam')),('N05',dict(optimizer='adafactor')),
        ('N06',dict(method='full',lr=2e-5,microbatch=1,token_budget=4000,checkpointing=True)),
        ('N07',dict(model_path=models['large']['path'],model_revision=models['large']['revision'],microbatch=1,token_budget=4000,checkpointing=True,gen_batch=1)),
        ('N08',dict(optimizer='loraplus'))]:
        jobs.append(dict(common,**{'id':ident},**changes))
    write_json(root/'jobs.json',{'jobs':jobs,'order':['N01','N02','N06','N07','N03','N04','N05','N08'],
        'optional':['N05','N08'],'soft_deadline_utc':'2026-11-15T07:00:00+00:00','min_disk_gib':60})
    write_json(root/'inputs_manifest.json',{'files':file_manifest(root/'inputs')})
    write_json(root/'environment.json',{'python':platform.python_version(),'torch':torch.__version__,
        'transformers':transformers.__version__,'peft':peft.__version__,'cuda':torch.version.cuda})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);a=p.parse_args();prepare(a.root)
