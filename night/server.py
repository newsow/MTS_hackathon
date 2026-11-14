"""Manual, detached server-only orchestration. A same-disk mirror is NOT offsite backup."""
import argparse
import hashlib
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from .backup_inventory import inventory
from .common import digest, read_json, write_json, journal
from .progress import progress


def mirror_once(root,destination,reserve_gib=60):
    root=Path(root).resolve();destination=Path(destination).resolve()
    if destination==root or destination.is_relative_to(root) or root.is_relative_to(destination):
        raise ValueError('Mirror must be outside the experiment root')
    destination.mkdir(parents=True,exist_ok=True)
    same_disk=root.stat().st_dev==destination.stat().st_dev
    files=inventory(root)
    receipt=read_json(destination/'receipt.json') if (destination/'receipt.json').exists() else {'files':{}}
    for name,info in progress(files.items(),desc='Server mirror',unit='file'):
        target=destination/name
        if not target.resolve().is_relative_to(destination):raise ValueError('Unsafe mirror path')
        saved=receipt['files'].get(name)
        if saved and saved['sha256']==info['sha256'] and target.is_file() and target.stat().st_size==info['bytes']:continue
        target.parent.mkdir(parents=True,exist_ok=True);temp=target.with_name(target.name+'.incoming')
        if temp.exists():temp.unlink()
        if shutil.disk_usage(destination).free<info['bytes']+reserve_gib*1024**3:raise OSError('Server mirror disk reserve reached')
        h=hashlib.sha256();size=0
        with Path(info['source']).open('rb') as src,temp.open('wb') as dst,progress(total=info['bytes'],desc=target.name[:32],unit='B',unit_scale=True,leave=False) as bar:
            # Copy the inventoried prefix: live tqdm logs may append during this transfer.
            for block in iter(lambda:src.read(min(4*1024**2,max(0,info['bytes']-size))),b''):
                dst.write(block);h.update(block);size+=len(block);bar.update(len(block))
            dst.flush();os.fsync(dst.fileno())
        if size!=info['bytes'] or h.hexdigest()!=info['sha256']:
            temp.unlink();continue  # A live log changed: retry in the next inventory.
        temp.replace(target)
        if digest(target)!=info['sha256']:raise ValueError('Mirror readback failed: '+name)
        receipt['files'][name]={'sha256':info['sha256'],'bytes':size,'verified_at':time.time()}
        write_json(destination/'receipt.json',receipt)
    # Keep every historical weight; remove only old optimizer mirrors after new state is verified.
    for name in list(receipt['files']):
        if name.endswith('/resume.pt') and name not in files:
            job=name.split('/')[1]
            latest=[n for n in files if n.startswith('runs/'+job+'/') and n.endswith('/resume.pt')]
            if latest and all(receipt['files'].get(n,{}).get('sha256')==files[n]['sha256'] for n in latest):
                target=(destination/name).resolve()
                if not target.is_relative_to(destination):raise ValueError('Unsafe mirror cleanup')
                target.unlink(missing_ok=True);del receipt['files'][name]
    write_json(destination/'receipt.json',receipt)
    pending=[n for n,i in files.items() if receipt['files'].get(n,{}).get('sha256')!=i['sha256']]
    ack={'inventory_time':time.time(),'mode':'server_mirror','same_disk':same_disk,'off_server':False,
         'complete_for_inventory':not pending,'files_verified':len(receipt['files']),'pending':pending,
         'destination':str(destination),'policy':'all weights/traces; latest optimizer; same disk is not hardware fault protection'}
    write_json(root/'backup_ack.json',ack)
    return ack


def run(root):
    import fcntl
    from .validate import validate
    root=Path(root).resolve();lock=(root/'server.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    spec=read_json(root/'jobs.json')
    if spec.get('backup_mode')!='server_mirror':raise ValueError('Select server_mirror in jobs before server launch')
    destination=Path(spec['mirror_destination'])
    write_json(root/'server_status.json',{'stage':'VALIDATING','time':time.time()})
    validate(root)
    write_json(root/'server_status.json',{'stage':'INITIAL_MIRROR','time':time.time()})
    # Verify any prior mirror bytes, rather than trusting an old receipt on manual restart.
    from .backup import verify_receipt
    verify_receipt(destination)
    ack=mirror_once(root,destination)
    if not ack['complete_for_inventory']:raise RuntimeError('Initial mirror incomplete; inspect pending files before restart')
    stream=(root/'queue.log').open('a')
    child=subprocess.Popen([sys.executable,'-u','-m','night.queue','--root',str(root)],cwd=root,stdout=stream,stderr=subprocess.STDOUT)
    try:
        while child.poll() is None:
            try:
                ack=mirror_once(root,destination)
                write_json(root/'server_status.json',{'stage':'RUNNING','queue_pid':child.pid,'time':time.time(),'mirror':ack})
            except Exception as exc:
                journal(root/'server_events.jsonl',{'event':'mirror_failed','error':repr(exc),'time':time.time()})
                write_json(root/'server_status.json',{'stage':'MIRROR_ERROR','queue_pid':child.pid,'error':repr(exc),'time':time.time()})
            time.sleep(60)
        stream.close()
        # Queue is stopped; final audit and outputs must also reach the mirror.
        ack=mirror_once(root,destination)
        done=read_json(root/'queue_status.json').get('done',{}) if (root/'queue_status.json').exists() else {}
        good=child.returncode==0 and ack['complete_for_inventory'] and not any(v=='FAILED' for v in done.values())
        stage=('COMPLETE_WITH_DEFERRED' if any(v.startswith('DEFERRED') for v in done.values()) else 'COMPLETE') if good else 'FAILED_OR_INCOMPLETE'
        write_json(root/'server_status.json',{'stage':stage,
            'queue_exit':child.returncode,'mirror':ack,'time':time.time()})
        return child.returncode
    finally:
        stream.close()


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('action',choices=['start','run','status']);a=p.parse_args()
    root=Path(a.root).resolve()
    if a.action=='start':
        command=shlex.join([sys.executable,'-u','-m','night.server','--root',str(root),'run'])+' >> server.log 2>&1'
        subprocess.run(['tmux','new-session','-d','-s','codex-night-server','-c',str(root),command],check=True)
        print('Server session created. Check server_status.json; this does not mean training has finished.')
    elif a.action=='status':
        for name in ('server_status.json','queue_status.json','backup_ack.json'):
            print(name,read_json(root/name) if (root/name).exists() else 'NOT_STARTED')
    else:
        try:sys.exit(run(root))
        except Exception as exc:
            write_json(root/'server_status.json',{'stage':'FAILED','error':repr(exc),'time':time.time()});raise


if __name__=='__main__':main()
