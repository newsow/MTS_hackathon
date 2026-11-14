"""Freeze the already prepared root. Does not train or start services."""
import argparse
from pathlib import Path
from .common import digest, write_json


def build(root):
    root=Path(root)
    paths=list((root/'night').glob('*.py'))+list((root/'night/vendor').glob('*.py'))+list((root/'night').glob('*.ps1'))
    paths+=list((root/'inputs').rglob('*'))+list((root/'initial_adapter').rglob('*'))
    paths+=[root/n for n in ('jobs.json','models.json','environment.json','initial_adapter_manifest.json','inputs_manifest.json')]
    result={'files':{p.relative_to(root).as_posix():{'sha256':digest(p),'bytes':p.stat().st_size} for p in paths if p.is_file()}}
    write_json(root/'release_manifest.json',result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);build(p.parse_args().root)
