"""No network/GPU: backup inventory, corruption detection, original scorer isolation."""
import importlib.util
import json
import tempfile
import unittest
from unittest.mock import patch
import time
import types
from pathlib import Path
from .common import file_manifest, write_json
from .backup_inventory import inventory
from .official import convert


class Operations(unittest.TestCase):
    def test_server_mirror_copies_bytes_and_refuses_recursive_destination(self):
        from .server import mirror_once
        from .common import digest
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)/'source';root.mkdir();dest=Path(folder)/'mirror'
            (root/'example.json').write_text('{"data":42}')
            ack=mirror_once(root,dest,reserve_gib=0)
            self.assertTrue(ack['complete_for_inventory']);self.assertFalse(ack['off_server'])
            self.assertEqual(digest(root/'example.json'),digest(dest/'example.json'))
            self.assertEqual(ack['mode'],'server_mirror')
            with self.assertRaises(ValueError):mirror_once(root,root/'nested',reserve_gib=0)

    def test_queue_two_slots_and_one_retry_without_running_processes(self):
        from .queue import main
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            write_json(root/'jobs.json',{'order':[f'N{i:02d}' for i in range(1,9)],'optional':['N05','N08'],
                'soft_deadline_utc':'2099-01-01T00:00:00+00:00','min_disk_gib':0})
            write_json(root/'backup_ack.json',{'inventory_time':time.time()})
            live=0;peak=0;counts={}
            class Process:
                def __init__(self,args,**kwargs):
                    nonlocal live,peak
                    self.job=args[-1];counts[self.job]=counts.get(self.job,0)+1
                    live+=1;peak=max(peak,live);self.pid=1;self.returncode=None
                def poll(self):
                    nonlocal live
                    if self.returncode is None:
                        live-=1;self.returncode=1 if self.job=='N04' and counts[self.job]==1 else 0
                    return self.returncode
            fcntl=types.SimpleNamespace(flock=lambda *a:None,LOCK_EX=1,LOCK_NB=2)
            with patch.dict('sys.modules',{'fcntl':fcntl}),patch('night.queue.audit',return_value={'test':'mock'}),patch('night.queue.subprocess.Popen',Process),patch('night.queue.subprocess.check_output',return_value='0, 0, 30, 0, 1000\n1, 0, 30, 0, 1000'),patch('night.queue.time.sleep',lambda _:None):main(root)
            from .common import read_json
            status=read_json(root/'queue_status.json')
            self.assertEqual(peak,2);self.assertEqual(counts['N04'],2)
            self.assertEqual(set(status['done'].values()),{'COMPLETE'})
            self.assertFalse(status['active']);self.assertFalse(status['pending'])

    def test_backup_keeps_all_weights_only_latest_resume(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);run=root/'runs/N01'
            for step in (50,100):
                check=run/f'checkpoint-{step:06d}';(check/'model').mkdir(parents=True)
                (check/'model/adapter_model.safetensors').write_bytes(b'weights')
                (check/'resume.pt').write_bytes(b'optimizer')
                write_json(check/'manifest.json',{'files':file_manifest(check)})
            write_json(run/'latest.json',{'checkpoint':'checkpoint-000100'})
            (run/'.checkpoint-000150-1.tmp').mkdir();(run/'.checkpoint-000150-1.tmp/partial').write_bytes(b'bad')
            write_json(root/'preflight/ignored.json',{})
            write_json(root/'backup_ack.json',{})
            data=inventory(root)
            self.assertIn('runs/N01/checkpoint-000050/model/adapter_model.safetensors',data)
            self.assertIn('runs/N01/checkpoint-000100/model/adapter_model.safetensors',data)
            self.assertNotIn('runs/N01/checkpoint-000050/resume.pt',data)
            self.assertIn('runs/N01/checkpoint-000100/resume.pt',data)
            self.assertFalse(any('partial' in n or 'preflight' in n or 'backup_ack' in n for n in data))

    def test_converter_does_not_read_targets_or_drop_empty_names(self):
        row={'call_id':'x','prompt':'DATE: 2026-01-01 (чт)\n[0] C: работает','target':'DO NOT READ ME'}
        text=json.dumps([dict(t=0,o='service',on='',a='service_state',v='работает',p=1,**{'from':'now','to':None})])
        result=convert(row,text,'2026-01-01T00:00:00')
        self.assertEqual(len(result['facts']),1)
        self.assertEqual(result['facts'][0]['object']['name'],'')
        self.assertIsNone(result['facts'][0]['source']['span'])

    def test_vendor_difference_exactly_two_runtime_fixes(self):
        root=Path(__file__).parent/'vendor'
        original=(root/'case_metrics_v2_1.py').read_text(encoding='utf8').splitlines()
        fixed=(root/'case_metrics_v2_1_runtimefix.py').read_text(encoding='utf8').splitlines()
        self.assertEqual(len(original),len(fixed))
        changes=[(a.strip(),b.strip()) for a,b in zip(original,fixed) if a!=b]
        self.assertEqual(len(changes),2)
        for a,b in changes:self.assertEqual(b,a.replace('out.update(','out.update((',1)+')')


if __name__=='__main__':unittest.main()
