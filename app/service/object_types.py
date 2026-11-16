"""Conservative output-only type recovery. Never consult Gold or regenerate IDs.

Prediction :pred:<hash> IDs encode the *old* type/name, not the true entity type.
Unresolved groups remain intact; strict mode fails the entire response explicitly.
"""
from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path
import re

ALLOWED = {'service', 'device', 'ticket', 'client'}
POLICIES = {'preserve', 'conservative', 'strict'}
CATALOG = json.loads(Path(__file__).with_name('catalog.json').read_text(encoding='utf-8'))
OFFICIAL_ID = re.compile(r'^u\d+_\d+:(client|svc\d+|dev\d+|ticket\d+)$')


class UnresolvedObjectType(RuntimeError):
    def __init__(self, indices):
        self.indices = indices
        super().__init__('Object type is unresolved; no facts were removed. Use debug with conservative policy for review.')


def norm(value):
    return ' '.join(value.lower().replace('ё', 'е').split())


def evidence(fact, call):
    """Return independent evidence, never a fallback from attribute alone."""
    obj = fact['object']; result = []
    match = OFFICIAL_ID.fullmatch(obj['id'])
    if match:
        suffix = match[1]
        kind = 'client' if suffix == 'client' else 'service' if suffix.startswith('svc') else 'device' if suffix.startswith('dev') else 'ticket'
        result.append((kind, 'documented_corpus_id_namespace'))
    for section, kind in [('services', 'service'), ('devices', 'device')]:
        if norm(obj['name']) and norm(obj['name']) in {norm(s) for s in CATALOG[section]}:
            result.append((kind, 'exact_unambiguous_catalog_name'))
    # A deliberately narrow actor rule: known performed check, stated by client
    # in first person, with the same explicit actor/action in the prediction.
    # "TV is on", third-person installer actions and agreements do not qualify.
    if fact['attribute'] == 'action' and obj['name'].strip() in {'', '-'}:
        turn = next((t for t in call.get('turns', []) if t['idx'] == fact['source']['turn_idx']), None)
        if turn and '?' not in turn['text'] and turn['speaker'] == fact['speaker'] == 'client' and re.search(r'\bклиент(?:ка)?\s+проверил[а]?\b', norm(fact['value'])):
            for clause in re.split(r'[.!?;\n]', norm(turn['text'])):
                if re.search(r'\bя\s+(?:(?:уже|сама|сам|лично)\s+){0,2}проверил[а]?\b', clause) and not re.search(
                        r'\b(?:не|если|хочу|кажется|может|якобы|сказал\w*|сказали|сказать|спросил\w*)\b|[«»"?:]', clause):
                    result.append(('client', 'explicit_client_performed_check_in_source_and_value'))
                    break
    return result


def normalize_facts(facts, call, policy='conservative'):
    """Only object.type can change; groups sharing an ID cannot split or merge."""
    if policy not in POLICIES:
        raise ValueError('Invalid other type policy')
    output = deepcopy(facts); groups = defaultdict(list); changes = []; unresolved = []
    for i, fact in enumerate(facts):
        groups[fact['object']['id']].append(i)
    for oid, indices in groups.items():
        others = [i for i in indices if facts[i]['object']['type'] == 'other']
        if not others:
            continue
        names = {facts[i]['object']['name'] for i in indices}
        peers = {facts[i]['object']['type'] for i in indices if facts[i]['object']['type'] in ALLOWED}
        proof = {i: evidence(facts[i], call) for i in indices}
        candidates = peers | {kind for values in proof.values() for kind, _ in values}
        # Peer type is usable only for precisely the same ID AND name. Otherwise
        # every unknown fact needs its own evidence; partial groups are deferred.
        complete = bool(peers) or all(proof[i] for i in others)
        can_change = policy != 'preserve' and len(names) == 1 and len(candidates) == 1 and complete
        if can_change:
            kind = next(iter(candidates))
            for i in others:
                output[i]['object']['type'] = kind
                changes.append({'fact_index': i, 'object_id': oid, 'old_type': 'other', 'new_type': kind,
                                'evidence': [r for _, r in proof[i]] or ['same_id_and_name_typed_peer']})
        else:
            reason = 'policy_preserve' if policy == 'preserve' else 'conflicting_names_or_types' if len(names) != 1 or len(candidates) > 1 else 'insufficient_identity_evidence'
            unresolved.extend({'fact_index': i, 'object_id': oid, 'reason': reason,
                               'candidate_types': sorted(candidates)} for i in others)
    if policy == 'strict' and unresolved:
        raise UnresolvedObjectType([r['fact_index'] for r in unresolved])
    return output, {'policy': policy, 'changes': changes, 'unresolved': unresolved}
