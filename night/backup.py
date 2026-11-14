"""Run on laptop. All weights/traces + latest optimizer per run; verified SHA receipts."""
import argparse
import hashlib
import json
import shutil
import subprocess
import tarfile
import time
from pathlib import Path
from .common import digest, read_json, write_json, journal

PY='/srv/mlteam/git/MTS_hachathon_fast/.venv/bin/python'


def verify_receipt(local):
    path=local/'receipt.json'
    if not path.exists():return {'verified_files':0}
    receipt=read_json(path)
    for name,info in receipt['files'].items():
        target=(local/name).resolve()
        if not target.is_relative_to(local.resolve()) or not target.is_file() or digest(target)!=info['sha256']:
            raise ValueError('Local backup integrity failed: '+name)
    return {'verified_files':len(receipt['files'])}


def once(root,local):
    if root!='/srv/mlteam/night_20261115_codex_01':raise ValueError('Unexpected remote root')
    command=f'cd {root} && {PY} -m night.backup_inventory --root {root}'
    ssh=['ssh','-T','-o','BatchMode=yes','-o','ClearAllForwardings=yes','-o','ConnectTimeout=20','lan-server-h2-ger']
    files=json.loads(subprocess.check_output(ssh+[command],timeout=240))
    receipt=read_json(local/'receipt.json') if (local/'receipt.json').exists() else {'files':{}}
    need=[]
    for name,info in files.items():
        target=local/name
        if not target.resolve().is_relative_to(local.resolve()):raise ValueError('Invalid backup path')
        saved=receipt['files'].get(name)
        if saved and saved['sha256']==info['sha256'] and target.is_file() and target.stat().st_size==info['bytes']:continue
        need.append(name)
    # Remove only obsolete local optimizer states; all historical weights are retained.
    for name in list(receipt['files']):
        if name.endswith('/resume.pt') and name not in files:
            job=name.split('/')[1]
            new=[n for n in files if n.startswith('runs/'+job+'/') and n.endswith('/resume.pt')]
            if new and all(n in receipt['files'] and receipt['files'][n]['sha256']==files[n]['sha256'] for n in new):
                target=(local/name).resolve()
                if not target.is_relative_to(local.resolve()):raise ValueError('Unsafe removal')
                target.unlink(missing_ok=True);del receipt['files'][name]
    if need:
        proc=subprocess.Popen(ssh+[command+' --archive'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        proc.stdin.write(json.dumps(need).encode());proc.stdin.close()
        try:
            with tarfile.open(fileobj=proc.stdout,mode='r|') as archive:
                for member in archive:
                    name=member.name
                    if name not in need or not member.isfile():raise ValueError('Unexpected archive member')
                    info=files[name];target=local/name;target.parent.mkdir(parents=True,exist_ok=True)
                    temp=target.with_name(target.name+'.incoming')
                    if temp.exists():temp.unlink()  # Only this transfer's incomplete temporary file.
                    if shutil.disk_usage(local).free<member.size+10*1024**3:raise OSError('Laptop reserve <10GiB; backup stopped')
                    h=hashlib.sha256();count=0
                    with archive.extractfile(member) as src,temp.open('wb') as dst:
                        for block in iter(lambda:src.read(4*1024**2),b''):dst.write(block);h.update(block);count+=len(block)
                        dst.flush()
                        import os
                        os.fsync(dst.fileno())
                    if count==info['bytes'] and h.hexdigest()==info['sha256']:
                        temp.replace(target);receipt['files'][name]={'sha256':h.hexdigest(),'bytes':count,'verified_at':time.time()}
                        write_json(local/'receipt.json',receipt)
                    else:temp.unlink();journal(local/'backup_events.jsonl',{'event':'changed_during_copy_retry','file':name,'time':time.time()})
            if proc.wait(timeout=60):raise RuntimeError(proc.stderr.read().decode(errors='replace'))
        finally:
            if proc.poll() is None:proc.kill();proc.wait()
    write_json(local/'receipt.json',receipt)
    complete=all(n in receipt['files'] and receipt['files'][n]['sha256']==i['sha256'] for n,i in files.items())
    ack={'inventory_time':time.time(),'complete_for_inventory':complete,'files_verified':len(receipt['files']),
         'policy':'all checkpoint weights and traces; latest resume state per run; historical resume states server only',
         'pending':[n for n in files if n not in receipt['files'] or receipt['files'][n]['sha256']!=files[n]['sha256']]}
    write_json(local/'backup_ack.json',ack)
    subprocess.run(['scp','-o','BatchMode=yes','-o','ClearAllForwardings=yes',str(local/'backup_ack.json'),
                    'lan-server-h2-ger:'+root+'/backup_ack.json.incoming'],check=True,timeout=60)
    subprocess.run(ssh+[f'mv {root}/backup_ack.json.incoming {root}/backup_ack.json'],check=True,timeout=60)
    return ack


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--local',required=True);p.add_argument('--once',action='store_true');p.add_argument('--verify-only',action='store_true');a=p.parse_args()
    local=Path(a.local).resolve();local.mkdir(parents=True,exist_ok=True)
    if a.verify_only:print(json.dumps(verify_receipt(local)));return
    lock=(local/'backup.lock').open('a+b')
    if __import__('os').name=='nt':
        import msvcrt
        lock.write(b'0');lock.flush();lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    else:
        import fcntl
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if a.once:verify_receipt(local)
    while True:
        try:
            ack=once(a.root,local);print(json.dumps(ack),flush=True)
            if a.once and not ack['complete_for_inventory']:raise RuntimeError('Initial copy changed: repeat before starting queue')
        except Exception as exc:
            journal(local/'backup_events.jsonl',{'event':'backup_failed','error':repr(exc),'time':time.time()})
            print(repr(exc),flush=True)
            if a.once:raise
        if a.once:return
        time.sleep(60)


if __name__=='__main__':main()
