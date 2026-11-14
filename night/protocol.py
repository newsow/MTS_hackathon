"""Original prompt contract, explicit V3/V4 inputs, internal metrics (NOT official v2.1)."""
import json
import re
from collections import Counter
from .dates import label_to_date

SYSTEM = (
    'Извлеки подтвержденные факты из звонка. Ответь только JSON-массивом. '
    'Ключи факта: t (номер реплики), o (service/device/ticket/client/other), '
    'on (имя объекта), a (service_state/tariff/ticket_status/action/agreement), '
    'v (значение), p (1 или -1), from и to (метки дат). '
    'Метки: now, d-N, d+N, wd-:пн…вс, wd+:пн…вс, w-1, m-1, far. '
    'to=null для незакрытого факта. Не включай неподтвержденные предложения '
    'и отвергнутые догадки. Если фактов нет, ответь [].'
)


def prefix(tokenizer, row):
    return tokenizer.apply_chat_template([{'role':'system','content':SYSTEM},
        {'role':'user','content':row['prompt']}], tokenize=True, add_generation_prompt=True, enable_thinking=False)


def encode(tokenizer, row, limit):
    p = prefix(tokenizer, row)
    answer = tokenizer.encode(row['target'], add_special_tokens=False)+[tokenizer.eos_token_id]
    if len(p)+len(answer)>limit:
        raise ValueError(f"Whole prompt+target exceeds context: {row['call_id']} {len(p)+len(answer)}>{limit}; no truncation")
    return {'call_id':row['call_id'],'input_ids':p+answer,'response_start':len(p),'weight':row['weight']}


def parse(text, row):
    errors = []
    try:
        facts = json.loads(text)
        if not isinstance(facts,list):
            raise ValueError('Expected array')
    except (ValueError,TypeError) as exc:
        return [], [str(exc)]
    good=[]
    turns={int(t) for t in re.findall(r'^\[(\d+)\]',row['prompt'],re.M)}
    anchor=re.match(r'DATE:\s*(\d{4}-\d{2}-\d{2})',row['prompt'])
    if not anchor:
        raise ValueError('Missing DATE anchor')
    anchor=anchor[1]+'T00:00:00'
    for f in facts:
        try:
            if not isinstance(f,dict) or not {'t','o','on','a','v','p','from','to'} <= f.keys():
                raise ValueError('Missing fields')
            if type(f['t']) is not int or f['t'] not in turns:
                raise ValueError('Invalid source turn')
            if f['o'] not in ('client','service','device','ticket','other') or f['a'] not in ('service_state','tariff','ticket_status','action','agreement'):
                raise ValueError('Invalid object type/attribute')
            if not isinstance(f['on'],str) or not isinstance(f['v'],str) or not f['v'].strip():
                raise ValueError('Invalid name/value')
            if type(f['p']) is not int or f['p'] not in (-1,1):
                raise ValueError('Invalid polarity')
            dates=[]
            for k in ('from','to'):
                v=f[k]
                dates.append(v if v is None or v=='far' else label_to_date(v,anchor)[:10])
            if all(v and v!='far' for v in dates) and dates[1]<dates[0]:
                raise ValueError('Reversed interval')
            good.append({**f,'normalized_dates':dates})
        except (ValueError,TypeError,KeyError,OverflowError) as exc:
            errors.append(str(exc))
    return good,errors


def metrics(rows, texts):
    if len(rows)!=len(texts):raise ValueError('Missing prediction rows')
    # All gold facts remain in the recall denominator; far is an unknown-date label.
    def norm(s): return ' '.join(s.casefold().replace('ё','е').split())
    def key(f, level):
        k=(f['o'],norm(f['on']),f['a'],norm(f['v']),f['p'])
        if level!='fact': k+=tuple(f['normalized_dates'])
        if level=='grounded': k+=(f['t'],)
        return k
    total_g=total_p=0; hits=Counter(); errors=0; state_hits=state_total=0
    def state(facts,row):
        anchor=row['prompt'][6:16]; current={}
        for f in sorted(facts,key=lambda f:f['t']):
            start,end=f['normalized_dates']
            if f['a'] not in ('service_state','tariff','ticket_status'):continue
            if start and start!='far' and start>anchor:continue
            if end and end!='far' and end<=anchor:continue
            current[(f['o'],norm(f['on']),f['a'])]=(norm(f['v']),f['p'])
        return current
    for row,text in zip(rows,texts):
        gold,ge=parse(row['target'],row);pred,pe=parse(text,row)
        if ge: raise ValueError(f"Invalid gold: {row['call_id']} {ge}")
        total_g+=len(gold)
        try:
            raw=json.loads(text); total_p+=len(raw) if isinstance(raw,list) else 1
        except ValueError: total_p+=1
        errors+=bool(pe)
        gs,ps=state(gold,row),state(pred,row)
        state_total+=len(gs);state_hits+=sum(ps.get(k)==v for k,v in gs.items())
        for level in ('fact','temporal','grounded'):
            hits[level]+=sum((Counter(key(f,level) for f in gold)&Counter(key(f,level) for f in pred)).values())
    out={'kind':'internal_V3_exact_diagnostic_NOT_official_v2.1','calls':len(rows),'gold_facts':total_g,
         'predicted_facts_including_invalid':total_p,'calls_with_errors':errors,
         'state_accuracy_internal':state_hits/state_total if state_total else 0,'state_gold_objects':state_total,
         'state_policy':'object+name+attribute; active intervals [from,to); latest source turn; symbolic far treated unknown-past'}
    for level in ('fact','temporal','grounded'):
        p=hits[level]/total_p if total_p else 0; r=hits[level]/total_g if total_g else 0
        out.update({level+'_precision':p,level+'_recall':r,level+'_f1':2*p*r/(p+r) if p+r else 0})
    return out
