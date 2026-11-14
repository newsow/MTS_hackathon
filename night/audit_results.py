"""Read-only final audit; distinguishes completed training from verified external backup."""
import argparse
import json
from pathlib import Path
from .common import digest, read_json, rows, verify


def audit(root):
    root=Path(root);result={}
    for cfg in read_json(root/'jobs.json')['jobs']:
        out=root/'runs'/cfg['id'];status=read_json(out/'status.json') if (out/'status.json').exists() else {'status':'NOT_STARTED'}
        checkpoints=[]
        for path in sorted(out.glob('checkpoint-*')):
            if not path.is_dir():continue
            verify(path);checkpoints.append(int(path.name.split('-')[-1]))
        stages=[]
        for complete in out.glob('evaluations/*/complete.json'):
            c=read_json(complete);trace=complete.parent/c['trace_file'];r=rows(trace)
            split=complete.parent.name.split('-')[0];expected=rows(root/cfg[split])
            if digest(trace)!=c['sha256'] or c['calls']!=len(expected) or {x['call_id'] for x in r}!={x['call_id'] for x in expected}:raise ValueError('Incomplete trace '+str(trace))
            if cfg.get('official_root'):
                score=read_json(complete.parent/'metrics_official_v2_1.json')
                if score['metrics_version']!='2.1' or score['n_calls']!=len(expected):raise ValueError('Incomplete official metrics')
            stages.append(complete.parent.name)
        if status['status']=='COMPLETE':
            final=read_json(out/'final.json');best=final['best']['step']
            if checkpoints!=list(range(cfg['save_every'],cfg['steps']+1,cfg['save_every'])):raise ValueError('Missing training snapshots')
            if not {'dev-000150','dev-000300',f'val-{best:06d}'}<=set(stages):raise ValueError('Missing required evaluation stages')
            committed={read_json(p)['step'] for p in (out/'steps').glob('*.json')}
            if committed!=set(range(1,cfg['steps']+1)):raise ValueError('Missing per-step metrics')
        result[cfg['id']]={'status':status['status'],'verified_checkpoint_steps':checkpoints,'verified_stages':stages}
    ack=read_json(root/'backup_ack.json') if (root/'backup_ack.json').exists() else None
    return {'runs':result,'external_backup_receipt':ack,'note':'A receipt covers its recorded inventory, not future files.'}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);a=p.parse_args();print(json.dumps(audit(a.root),indent=2))
