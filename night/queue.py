"""Two independent GPU workers, append-only attempts, no hard time cutoff."""
import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from .common import read_json, write_json, journal
from .audit_results import audit
from .progress import progress


def main(root):
    import fcntl
    root=Path(root);lock=(root/'queue.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    audit(root)  # Never silently skip a COMPLETE run whose saved artifacts are incomplete.
    spec=read_json(root/'jobs.json');pending=list(spec['order']);active={};done={};durations=[];retries={}
    logs=root/'logs';logs.mkdir(exist_ok=True)
    for job in pending[:]:
        status=root/'runs'/job/'status.json'
        if status.exists() and read_json(status)['status']=='COMPLETE':pending.remove(job);done[job]='COMPLETE'
    bar=progress(total=len(spec['order']),initial=len(done),desc='Baselines finished',unit='run')
    while pending or active:
        for gpu,(job,proc,stream,started) in list(active.items()):
            if proc.poll() is not None:
                stream.close();done[job]='COMPLETE' if proc.returncode==0 else 'FAILED'
                if proc.returncode==0:durations.append(time.time()-started)
                elif retries.get(job,0)<1:
                    retries[job]=retries.get(job,0)+1;pending.append(job);done[job]='RETRY_PENDING'
                if done[job]!='RETRY_PENDING':bar.update(1)
                journal(root/'queue_events.jsonl',{'event':'exit','job':job,'gpu':gpu,'code':proc.returncode,'time':time.time()})
                del active[gpu]
        try:
            raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,temperature.gpu,utilization.gpu,clocks.sm','--format=csv,noheader,nounits'],text=True)
            telemetry=[line.split(', ') for line in raw.strip().splitlines()]
            journal(root/'gpu.jsonl',{'time':time.time(),'gpus':telemetry,'free_bytes':shutil.disk_usage(root).free})
            free={int(r[0]):int(r[1])<500 for r in telemetry}
        except Exception as exc:
            free={};journal(root/'queue_events.jsonl',{'event':'gpu_query_failed','error':repr(exc),'time':time.time()})
        for gpu in (0,1):
            if gpu in active or not pending or not free.get(gpu):continue
            ackpath=root/'backup_ack.json'
            ack=read_json(ackpath) if ackpath.exists() else {}
            if time.time()-ack.get('inventory_time',0)>1800 or (spec.get('backup_mode')=='server_mirror' and ack.get('mode')!='server_mirror'):
                write_json(root/'queue_blocked.json',{'reason':'backup_receipt_missing_or_older_than_30min','time':time.time()});continue
            if shutil.disk_usage(root).free<spec['min_disk_gib']*1024**3:
                write_json(root/'queue_blocked.json',{'reason':'disk_reserve','time':time.time()});continue
            job=pending[0]
            pending.pop(0);stream=(logs/f'{job}-{time.time_ns()}.log').open('w')
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='6',TOKENIZERS_PARALLELISM='false',PYTHONUNBUFFERED='1')
            proc=subprocess.Popen([sys.executable,'-m','night.train','--root',str(root),'--job',job],cwd=root,env=env,stdout=stream,stderr=subprocess.STDOUT)
            active[gpu]=(job,proc,stream,time.time())
            journal(root/'queue_events.jsonl',{'event':'start','job':job,'gpu':gpu,'pid':proc.pid,'time':time.time()})
        write_json(root/'queue_status.json',{'time':time.time(),'pending':pending,'active':{g:x[0] for g,x in active.items()},'done':done})
        bar.set_postfix(active=','.join(x[0] for x in active.values()),waiting=len(pending),refresh=False)
        if pending or active:time.sleep(15)
    bar.close()
    write_json(root/'final_audit.json',audit(root))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);main(p.parse_args().root)
