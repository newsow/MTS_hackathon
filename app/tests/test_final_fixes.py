"""Regression tests for the isolated final fixes. No weights or Gold in inference."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from app.service.backend import Generation
from app.service.config import Settings
from app.service.engine import postprocess
from app.service.main import create_app
from app.service.object_types import normalize_facts, UnresolvedObjectType
from app.service.rules import extract_rules
from app.service.vendor.lines import to_lines


def call(text='Я проверила телевидение, каналы работают.', speaker='client'):
    return {'call_id':'unit:1','started_at':'2026-02-22T15:00:00',
            'turns':[{'idx':0,'speaker':speaker,'text':text}]}


def compact(**kwargs):
    return dict({'t':0,'o':'device','on':'','a':'service_state','v':'работает нормально','p':1,'from':'now','to':None},**kwargs)


def fact(kind='other', name='-', oid='unit:pred:opaque'):
    return {'object':{'id':oid,'type':kind,'name':name},'attribute':'action',
            'value':'клиент проверила работу телевидения, каналы работают','polarity':1,'speaker':'client',
            'valid_from':'2026-02-22T15:00:00','valid_to':None,'source':{'turn_idx':0,'quote':None,'span':None}}


class FixedBackend:
    def __init__(self, text):self.text=text
    def load(self):pass
    def generate(self, data):
        assert 'facts' not in data
        return Generation(self.text)


@pytest.mark.parametrize('fmt',['json','lines'])
@pytest.mark.parametrize('kind',['service','device','ticket','client'])
def test_empty_name_survives_full_http(fmt,kind):
    raw=json.dumps([compact(o=kind)],ensure_ascii=False)
    if fmt=='lines':raw=to_lines(raw)
    with TestClient(create_app(Settings(response_format=fmt,hybrid=False),FixedBackend(raw))) as http:
        response=http.post('/v1/extract',json=call())
        assert response.status_code==200
        f=response.json()['facts'][0]
        assert f['object']['name']=='' and f['object']['type']==kind
        identity=json.dumps([kind,''],ensure_ascii=False,separators=(',',':'))
        assert f['object']['id']=='unit:1:pred:'+hashlib.sha256(identity.encode()).hexdigest()[:16]


@pytest.mark.parametrize('suffix,kind',[('client','client'),('svc1','service'),('dev0','device'),('ticket2','ticket')])
def test_explicit_namespace_only_changes_type(suffix,kind):
    f=fact(oid='u0000_00000:'+suffix);original=deepcopy(f)
    actual,audit=normalize_facts([f],call('Здравствуйте'))
    assert f==original and actual[0]['object']['type']==kind
    actual[0]['object']['type']='other'
    assert actual==[original] and len(audit['changes'])==1


def test_prediction_hash_is_not_identity_evidence():
    f=fact(oid='u0000_00001:pred:0123456789abcdef');f['attribute']='agreement'
    actual,audit=normalize_facts([f],call())
    assert actual==[f] and len(audit['unresolved'])==1


def test_explicit_client_action_preserves_entire_fact_except_type():
    f=fact();actual,audit=normalize_facts([f],call())
    assert actual[0]['object']['type']=='client'
    actual[0]['object']['type']='other'
    assert actual==[f] and len(audit['changes'])==1


@pytest.mark.parametrize('text',[
    'Телевизор включён, он у меня всегда включён.', 'Я не проверила телевидение.',
    'Если я проверила телевидение, то что?', 'Я проверила телевидение?',
    'Мне сказали: «я проверила телевидение».', 'Мастер проверил телевидение.'
])
def test_no_actor_guess_for_ambiguous_actions(text):
    f=fact();actual,audit=normalize_facts([f],call(text))
    assert actual==[f] and audit['unresolved']


def test_no_operator_to_client_fallback():
    f=fact();f['speaker']='operator'
    assert normalize_facts([f],call(speaker='operator'))[0]==[f]


def test_same_id_typed_peer_and_conflict():
    f=fact();p=fact('client')
    actual,audit=normalize_facts([f,p],call('Здравствуйте'))
    assert actual[0]['object']['type']=='client' and actual[1]==p
    p['object']['name']='another entity'
    assert normalize_facts([f,p],call('Здравствуйте'))[0]==[f,p]
    f=fact(oid='u0000_00000:client',name='роутер')
    assert normalize_facts([f],call('Здравствуйте'))[0]==[f] # id/name conflict


def test_catalog_types_do_not_change_name_or_id():
    f=fact(name='роутер');actual,audit=normalize_facts([f],call('Здравствуйте'))
    assert actual[0]['object']==dict(f['object'],type='device')


def test_shared_id_group_is_not_partially_retyped():
    f=fact();g=deepcopy(f);g['attribute']='agreement'
    actual,audit=normalize_facts([f,g],call())
    assert actual==[f,g] and len(audit['unresolved'])==2


def test_gold_in_call_never_used_for_identity():
    c=call('Здравствуйте');c['facts']=[fact('client')]
    assert normalize_facts([fact()],c)==normalize_facts([fact()],call('Здравствуйте'))


def test_strict_other_returns_explicit_502_not_silent_drop():
    raw=json.dumps([compact(o='other',on='-',a='agreement',v='выезд специалиста')])
    backend=FixedBackend(raw)
    with TestClient(create_app(Settings(hybrid=False,other_type_policy='strict'),backend)) as http:
        r=http.post('/v1/extract',json=call())
        assert r.status_code==502 and r.json()['detail']['code']=='unresolved_object_type'
    with TestClient(create_app(Settings(hybrid=False),backend)) as http:
        r=http.post('/v1/extract/debug',json=call())
        assert r.status_code==200 and len(r.json()['prediction']['facts'])==1
        assert 'object_type_unresolved' in r.json()['meta']['warnings']


def test_preserve_mode_and_idempotence():
    f=fact();assert normalize_facts([f],call(),'preserve')[0]==[f]
    once,_=normalize_facts([f],call());twice,audit=normalize_facts(once,call())
    assert twice==once and not audit['changes']


def test_T15_synthetic_regression_date_source_and_quote():
    c=json.loads((Path(__file__).parent/'fixtures/T15_input.json').read_text(encoding='utf-8'))
    for hybrid in [True]:
        result,_=postprocess(c,Generation('[]'),hybrid=hybrid)
        tickets=[f for f in result['facts'] if f['attribute']=='ticket_status']
        assert len(tickets)==1
        f=tickets[0]
        assert f['value']=='в работе' and f['valid_from']=='2026-02-21T00:00:00'
        assert f['source']['turn_idx']==6 and f['speaker']=='operator'
        t=c['turns'][6]['text'];a,b=f['source']['span']
        assert t[a:b]==f['source']['quote'] and 'вчера' in f['source']['quote']


def test_appointment_date_is_not_ticket_date():
    c=call('Заявка 1234 в работе, специалист приедет в среду после двух.','operator')
    facts=extract_rules(c)
    assert len(facts)==1 and facts[0]['valid_from']==c['started_at']
    assert 'специалист' not in facts[0]['source']['quote']


def test_ticket_date_and_arrival_separate():
    c=call('Вчера заявка 1234 в работе, специалист приедет завтра.','operator')
    f=extract_rules(c)[0]
    assert f['valid_from']=='2026-02-21T00:00:00'


@pytest.mark.parametrize('text,status',[
    ('Заявка 1234 закреплена за вами, номер продиктовали, статус — принята сегодня.','принята'),
    ('Открыта заявка 1234, и по ней назначен выезд специалиста.','назначен выезд специалиста'),
    ('Вижу: заявка 1234, и ещё вчера ей был назначен выезд специалиста.','назначен выезд специалиста'),
])
def test_ticket_status_after_comma_is_preserved(text,status):
    facts=extract_rules(call(text,'operator'))
    assert len(facts)==1 and facts[0]['value']==status


def test_multiple_ticket_numbers_not_arbitrarily_combined():
    c=call('Заявка 1234 принята, а заявка 5678 в работе вчера.','operator')
    assert extract_rules(c)==[]


def test_asr_extension_requires_own_explicit_status_date():
    c=call('Выезд специалиста в среду, заяфка 4102 в работе, позвонит перед приездом.','operator')
    assert extract_rules(c)==[]


def test_return_to_previous_status_is_not_deduplicated():
    c=call('Позавчера заявка 1234 в работе.','operator')
    c['turns'] += [
        {'idx':1,'speaker':'operator','text':'Вчера заявка 1234 выполнена.'},
        {'idx':2,'speaker':'operator','text':'Сегодня заявка 1234 в работе.'},
    ]
    facts=extract_rules(c)
    assert len(facts)==3
    assert [f['valid_to'] for f in facts]==['2026-02-21T00:00:00','2026-02-22T00:00:00',None]


def test_hybrid_does_not_overwrite_model_dates():
    raw=json.dumps([compact(o='ticket',on='заявка 1234',a='ticket_status',v='в работе',**{'from':'d-5'})])
    result,_=postprocess(call('Вчера заявка 1234 в работе.','operator'),Generation(raw),hybrid=True)
    assert result['facts'][0]['valid_from']=='2026-02-17T15:00:00'


def test_policy_setting_rejects_typo():
    with pytest.raises(ValueError):Settings(other_type_policy='random')
