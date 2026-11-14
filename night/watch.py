"""Read-only live tqdm dashboard. Ctrl+C stops only the dashboard."""
import argparse
import time
from pathlib import Path
from .common import read_json
from .progress import progress


def main(root):
    root=Path(root);jobs=read_json(root/'jobs.json')['jobs']
    bars=[progress(total=j['steps'],desc=j['id'],position=i,unit='update',mininterval=1) for i,j in enumerate(jobs)]
    try:
        while True:
            for j,b in zip(jobs,bars):
                out=root/'runs'/j['id']
                state=read_json(out/'progress.json') if (out/'progress.json').exists() else {'phase':'WAITING'}
                status=read_json(out/'status.json') if (out/'status.json').exists() else {}
                b.n=state.get('step',0)
                b.set_postfix(phase=state.get('phase'),status=status.get('status','WAITING'),calls=f"{state.get('completed_calls','-')}/{state.get('total_calls','-')}",refresh=False)
                b.refresh()
            time.sleep(2)
    except KeyboardInterrupt:pass
    finally:
        for b in bars:b.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);main(p.parse_args().root)
