"""CPU/read-only launch gate: hashes, data isolation, exact experiment design, GPU capacity."""
import argparse
import json
import shutil
import subprocess
from pathlib import Path
from .common import digest, read_json, rows, verify, write_json
from .protocol import parse
from .progress import progress


def validate(root,hardware=True):
    root=Path(root);release=read_json(root/'release_manifest.json')
    for rel,info in progress(release['files'].items(),desc='Verify release',unit='file'):
        p=root/rel
        if not p.is_file() or digest(p)!=info['sha256']:raise ValueError('Release file changed: '+rel)
    models=read_json(root/'models.json')
    for model in models.values():
        for rel,info in progress(model['files'].items(),desc='Verify '+model['repo'],unit='file'):
            p=Path(model['path'])/rel
            if not p.is_file() or p.stat().st_size!=info['bytes'] or digest(p)!=info['sha256']:raise ValueError('Model changed: '+str(p))
    for rel,info in read_json(root/'initial_adapter_manifest.json')['files'].items():
        if digest(root/'initial_adapter'/rel)!=info['sha256']:raise ValueError('Warm-start adapter changed')
    spec=read_json(root/'jobs.json');jobs=spec['jobs'];byid={j['id']:j for j in jobs}
    if set(byid)!={f'N{i:02d}' for i in range(1,9)} or len(jobs)!=8:raise ValueError('Expected exactly 8 unique jobs')
    if set(spec['order'])!=set(byid) or len(spec['order'])!=8:raise ValueError('Queue order mismatch')
    if [j['id'] for j in jobs if 'v4' in j['train']]!=['N02']:raise ValueError('V4 must be N02 only')
    if [j['id'] for j in jobs if j['method']=='full']!=['N06']:raise ValueError('Full FT must be N06 only')
    if {j['id'] for j in jobs if j.get('initial_adapter')}!={'N01','N02'}:raise ValueError('Warm starts differ')
    if byid['N01']['initial_adapter']!=byid['N02']['initial_adapter']:raise ValueError('Different paired initialization')
    if byid['N07']['microbatch']!=1 or not byid['N07']['checkpointing'] or byid['N07']['gen_batch']!=1:raise ValueError('Unsafe 1.5B settings')
    if any(j['batch']!=16 or j['steps']!=300 or j['seed']!=42 or j['save_every']!=50 or j['eval_every']!=150 for j in jobs):raise ValueError('Unexpected experiment budget')
    datasets={name:rows(root/name) for name in {j[k] for j in jobs for k in ('train','dev','val')}}
    for name,data in datasets.items():
        if not data:raise ValueError('Empty dataset '+name)
        for row in data:
            if row['weight'] not in (.3,1.) or parse(row['target'],row)[1]:raise ValueError('Invalid data '+row['call_id'])
    for j in jobs:
        sets=[{r['call_id'].split(':call')[0] for r in datasets[j[k]]} for k in ('train','dev','val')]
        if any(sets[a]&sets[b] for a,b in ((0,1),(0,2),(1,2))):raise ValueError('Account leakage')
        if not j.get('official_root'):raise ValueError('Missing v2.1 scorer')
        if not 0<j.get('vram_fraction',.88)<=.88:raise ValueError('VRAM reserve missing')
    for split,key in [('dev','dev'),('val','val')]:
        g=rows(root/'inputs/official'/f'gold_{split}.jsonl')
        if {x['call_id'] for x in g}!={x['call_id'] for x in datasets[jobs[0][key]]}:raise ValueError('Gold IDs mismatch')
    if hardware:
        if shutil.disk_usage(root).free<60*1024**3:raise OSError('Server free space <60GiB')
        raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.total,memory.used','--format=csv,noheader,nounits'],text=True)
        gpu=[r.split(', ') for r in raw.strip().splitlines()]
        if len(gpu)!=2 or any(int(r[2])<32000 or int(r[3])>500 for r in gpu):raise RuntimeError('Need two idle GPUs >=32000MiB')
    return {'passed':True,'jobs':len(jobs),'dataset_rows':{n:len(r) for n,r in datasets.items()},'release_sha256':digest(root/'release_manifest.json')}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--no-hardware',action='store_true');a=p.parse_args()
    result=validate(a.root,not a.no_hardware);write_json(Path(a.root)/'launch_validation.json',result);print(json.dumps(result))
