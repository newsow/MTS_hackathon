"""Read-only artifact inventory and streaming archive endpoint for laptop backup."""
import argparse
import json
import sys
import tarfile
from pathlib import Path
from .common import digest, read_json


def inventory(root):
    root=Path(root);files={}
    def add(p,name,info=None):
        files[name]={'source':str(p),**(info or {'bytes':p.stat().st_size,'sha256':digest(p)})}
    for p in root.rglob('*'):
        rel=p.relative_to(root)
        if not p.is_file() or any(x.startswith('.') or x in ('hf','__pycache__','preflight','work') for x in rel.parts):continue
        if p.name in ('backup_ack.json','queue.lock','server.lock','server_status.json') or p.suffix in ('.tmp','.incoming','.gz'):continue
        if len(rel.parts)>2 and rel.parts[0]=='runs' and rel.parts[2].startswith('checkpoint-'):continue
        add(p,rel.as_posix())
    for run in (root/'runs').glob('*'):
        latest=read_json(run/'latest.json')['checkpoint'] if (run/'latest.json').exists() else None
        for manifest in run.glob('checkpoint-*/manifest.json'):
            check=manifest.parent
            add(manifest,manifest.relative_to(root).as_posix())
            for name,info in read_json(manifest)['files'].items():
                if name=='resume.pt' and check.name!=latest:continue
                p=check/name;add(p,p.relative_to(root).as_posix(),info)
    if (root/'models.json').exists():
        for name,model in read_json(root/'models.json').items():
            for rel,info in model['files'].items():add(Path(model['path'])/rel,'base_models/'+name+'/'+rel,info)
    return files


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--archive',action='store_true');a=p.parse_args()
    items=inventory(a.root)
    if not a.archive:print(json.dumps(items));return
    requested=json.load(sys.stdin)
    with tarfile.open(fileobj=sys.stdout.buffer,mode='w|',dereference=True) as tar:
        for name in requested:
            if name not in items:raise ValueError('Not an exportable artifact: '+name)
            tar.add(items[name]['source'],arcname=name,recursive=False)


if __name__=='__main__':main()
