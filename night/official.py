"""Unmodified user-provided v2.1 evaluator; inference-safe compact JSON converter."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from .common import rows, digest, write_json
from .dates import label_to_date
from .protocol import parse


def convert(row,text,started_at):
    facts,errors=parse(text,row);out=[]
    for f in facts:
        identity=json.dumps([f['o'],f['on']],ensure_ascii=False)
        out.append({'object':{'id':'pred:'+hashlib.sha256(identity.encode()).hexdigest()[:16],
            'type':f['o'],'name':f['on']},'attribute':f['a'],'value':f['v'],'polarity':f['p'],
            'valid_from':label_to_date(f['from'],started_at) if f['from'] is not None else None,
            'valid_to':label_to_date(f['to'],started_at) if f['to'] is not None else None,
            'source':{'turn_idx':f['t'],'span':None,'quote':None}})
    return {'call_id':row['call_id'],'facts':out}


def score(root,split,data,texts,folder):
    script=Path(__file__).parent/'vendor/case_metrics_v2_1_runtimefix.py'
    spec=importlib.util.spec_from_file_location('official_case_metrics_v21',script)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    goldpath=Path(root)/'inputs/official'/f'gold_{split}.jsonl'
    allgold={r['call_id']:r for r in rows(goldpath)}
    gold={r['call_id']:allgold[r['call_id']] for r in data}
    pred={r['call_id']:convert(r,text,gold[r['call_id']]['started_at']) for r,text in zip(data,texts)}
    path=folder/'predictions_official.jsonl';temp=path.with_suffix('.tmp')
    with temp.open('w',encoding='utf8') as f:
        for r in pred.values():f.write(json.dumps(r,ensure_ascii=False)+'\n')
        f.flush();os.fsync(f.fileno())
    temp.replace(path)
    module.load_catalog(str(goldpath));result=module.evaluate(gold,pred)
    result['provenance']={'scorer_sha256':digest(script),'gold_sha256':digest(goldpath),
        'catalog_sha256':digest(goldpath.parent/'catalog.json'),'scorer_modified':True,
        'original_scorer_sha256':digest(script.with_name('case_metrics_v2_1.py')),
        'patch':'two set.update(date,...) -> set.update((date,...)) runtime fixes; formulas unchanged',
        'gold':'original full case gold, subset by V3 call IDs; NOT reconstructed from compact targets',
        'far_conversion':'legacy label mapping: anchor minus 235 days; not an inferred precise date',
        'grounding_span':'not predicted; unavailable rather than fabricated'}
    write_json(folder/'metrics_official_v2_1.json',result)
    return result


def selection(score):
    if 'official_v2_1' in score:
        s=score['official_v2_1'];return (s['temporal_recall'] or 0)+(s['state_accuracy'] or 0)
    return score['temporal_f1']
