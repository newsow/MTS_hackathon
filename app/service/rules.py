"""Conservative extraction: local evidence, no guessed cross-turn coreference."""
from copy import deepcopy
from datetime import timedelta
import hashlib
import json
from pathlib import Path
import re

from .vendor.dates import WEEK_PATTERNS, WEEKDAYS, label_to_date, parse_iso

CATALOG = json.loads(Path(__file__).with_name("catalog.json").read_text())
SINGLE = {"service_state", "tariff", "ticket_status"}


def norm(text):
    return re.sub(r"\s+", " ", text.lower().replace("ё", "е")).strip()


def literal(value):
    return re.compile(r"(?<![\w+])" + re.escape(norm(value)) + r"(?![\w+])")


OBJECTS = [(literal(name), name, kind) for key, kind in
           [("services", "service"), ("devices", "device")]
           for name in CATALOG[key]]
OBJECTS += [(re.compile(pattern), name, kind) for pattern, name, kind in [
    (r"\b(?:домашн\w+ (?:инет|интернет\w*)|инет дома)\b", "домашний интернет", "service"),
    (r"\bмобильн\w+ (?:инет|интернет\w*)\b", "мобильный интернет", "service"),
    (r"\bроутер\w*\b", "роутер", "device"),
    (r"\bмодем\w*\b", "модем", "device"),
]]
VALUES = {attr: [(literal(v), v) for v in CATALOG[key]] for attr, key in
          [("service_state", "symptoms"), ("tariff", "tariffs"), ("ticket_status", "statuses")]}
VALUES["service_state"] += [(re.compile(p), v) for p, v in [
    (r"\b(?:периодически (?:пропадает|обрывается)|периодические обрывы)\b", "периодические обрывы"),
    (r"\bне работает\b", "полностью не работает"),
    (r"\bперестал[аои]?\s+работать\b", "полностью не работает"),
    (r"\b(?:горит|мигает) красн\w+ (?:индикатор|лампочк\w*)\b", "красный индикатор"),
    (r"\bбольше не (?:пользуюсь|использую)\b", "больше не используется"),
]]
UNSAFE = re.compile(
    r"\?|\b(?:если|возможно|кажется|наверное|может|предлага\w*|предлож\w*|"
    r"могу|можем|могли|хотел\w*|хочу|давайте|планиру\w*|собира\w*|"
    r"попроб\w*|долж\w*|якобы|цитир\w*|сосед\w*|друг\w*|подруг\w*|"
    r"мам\w*|пап\w*|знаком\w*|брат\w*|сестр\w*|коллег\w*|говорил\w*|сказал\w*)\b|"
    r"\bне\s+я\b|\b(?:он|она|они)\s")
NUMBERS = {"один": 1, "одну": 1, "два": 2, "две": 2, "три": 3, "четыре": 4,
           "пять": 5, "шесть": 6, "семь": 7, "восемь": 8, "девять": 9, "десять": 10}
NUMBER = r"(?:\d{1,3}|" + "|".join(NUMBERS) + r")"


def explicit_date(text, started_at, future=False):
    """One unambiguous anchor per clause; unknown dates remain unknown."""
    text = norm(text)
    anchor = parse_iso(started_at)
    dates = []
    for m in re.finditer(r"(?<!\d)(\d{4}-\d{2}-\d{2})(?!\d)", text):
        try:
            dates.append(anchor.replace(year=int(m[1][:4]), month=int(m[1][5:7]), day=int(m[1][8:])))
        except ValueError:
            pass
    for word, days in [("позавчера", -2), ("вчера", -1), ("сегодня", 0),
                       ("завтра", 1), ("послезавтра", 2)]:
        if re.search(r"\b" + word + r"\b", text):
            dates.append(anchor + timedelta(days=days))
    for m in re.finditer(r"\b(через\s+)?(" + NUMBER + r")\s+(день|дня|дней|неделю|недели|недель)(\s+назад)?\b", text):
        if bool(m[1]) == bool(m[4]):
            continue
        days = int(m[2]) if m[2].isdigit() else NUMBERS[m[2]]
        days *= 7 if m[3].startswith("недел") else 1
        dates.append(anchor + timedelta(days=days if m[1] else -days))
    if re.search(r"\bнеделю назад\b", text):
        dates.append(anchor - timedelta(days=7))
    if re.search(r"\bмесяц назад\b", text):
        dates.append(parse_iso(label_to_date("m-1", started_at)))
    for i, pattern in enumerate(WEEK_PATTERNS):
        if re.search(r"\b" + pattern + r"\b", text):
            direction = "+" if future else "-"
            dates.append(parse_iso(label_to_date(f"wd{direction}:{WEEKDAYS[i]}", started_at)))
    unique = {d.date() for d in dates}
    if len(unique) != 1:
        return None
    result = dates[0].replace(hour=0, minute=0, second=0, microsecond=0)
    time = re.search(r"\b(?:в|после)\s+([01]?\d|2[0-3]):([0-5]\d)\b", text)
    if time:
        result = result.replace(hour=int(time[1]), minute=int(time[2]))
    elif re.search(r"\bпосле двух дня\b", text):
        result = result.replace(hour=14)
    return result.isoformat()


def mentions(text):
    hits = [(m.start(), m.end(), name, kind) for pattern, name, kind in OBJECTS
            for m in pattern.finditer(norm(text))]
    # Discard subnames, e.g. интернет inside мобильный интернет.
    return {(name, kind) for start, end, name, kind in hits
            if not any(a <= start and b >= end and b-a > end-start for a, b, _, _ in hits)}


def make_fact(call, turn, span, name, kind, attribute, value, polarity=1):
    quote = turn["text"][span[0]:span[1]]
    identity = json.dumps([kind, name], ensure_ascii=False, separators=(",", ":"))
    account = (call.get("series") or {}).get("account_id", call["call_id"])
    return {"object": {"id": f"{account}:pred:{hashlib.sha256(identity.encode()).hexdigest()[:16]}",
                       "type": kind, "name": name},
            "attribute": attribute, "value": value, "polarity": polarity,
            "speaker": turn["speaker"],
            "valid_from": explicit_date(quote, call["started_at"], future=attribute == "agreement") or call["started_at"],
            "valid_to": None,
            "source": {"turn_idx": turn["idx"], "span": list(span), "quote": quote}}


TICKET = re.compile(r"\b(?:заявк[аиу]|заяфк[аиу]|обращени[ея])\s*(?:номер\s*|№\s*|#\s*)?(\d{3,12})\b", re.I)


def ticket_span(raw):
    """Keep ticket status and a directly attached status-date continuation.

    A technician's arrival in the next comma clause is a different event.
    Offsets address the original ASR text; no transcript rewriting is involved.
    """
    tickets = list(TICKET.finditer(raw))
    if len(tickets) != 1:
        return None
    ticket = tickets[0]
    start = raw.rfind(',', 0, ticket.start()) + 1
    end = raw.find(',', ticket.end())
    if end < 0:
        end = len(raw)
    else:
        tail_end = raw.find(',', end + 1)
        tail_end = len(raw) if tail_end < 0 else tail_end
        tail = norm(raw[end+1:tail_end]).rstrip('.!;')
        # Date belongs explicitly to taking/changing/closing THIS ticket.
        if re.match(r"^(?:ее|его|заявку|обращение)\s+(?:уже\s+)?(?:взял\w*|перевел\w*|закрыл\w*|выполнил\w*|принял\w*)\b", tail) or re.fullmatch(r"(?:еще\s+)?(?:сегодня|вчера|позавчера)", tail):
            end = tail_end
    # Keep the existing support for "ticket 1234, its status is accepted".
    # Date isolation applies only when the scoped segment actually contains
    # the status. Do not lose a status stated in a following referring clause.
    if not any(p.search(norm(raw[start:end])) for p, _ in VALUES['ticket_status']):
        start, end = 0, len(raw)
    return ticket[1], start, end


def prefer_dated_ticket_evidence(facts, started_at):
    """Deduplicate an undated status recap when the same event was dated earlier.

    Never collapse two dated transitions or a return after another status.
    Keep the earlier explicit-date source, rather than copying its date to a
    later unrelated quote. Other attributes and model facts are not touched.
    """
    tickets = [f for f in facts if f['attribute'] == 'ticket_status']
    omit = set()
    for f in tickets:
        if explicit_date(f['source']['quote'], started_at) is not None:
            continue
        related = [g for g in tickets if g['object'] == f['object']]
        earlier = [g for g in related if g['source']['turn_idx'] < f['source']['turn_idx']
                   and g['value'] == f['value'] and explicit_date(g['source']['quote'], started_at) is not None]
        if len({g['valid_from'] for g in earlier}) != 1:
            continue
        anchor = max(earlier, key=lambda g: g['source']['turn_idx'])
        if any(g['value'] != f['value'] and anchor['source']['turn_idx'] <= g['source']['turn_idx'] <= f['source']['turn_idx'] for g in related):
            continue
        # Future scheduled states must not absorb a statement of current state.
        if parse_iso(anchor['valid_from']) > parse_iso(started_at):
            continue
        omit.add(id(f))
    return [f for f in facts if id(f) not in omit]


def extract_rules(call):
    facts = []
    for turn_position, turn in enumerate(call["turns"]):
        # Keep decimal/ISO dates intact. Offsets always address the original text.
        for clause in re.finditer(r"[^.!?;\n]+[.!?;]?", turn["text"]):
            raw = clause.group()
            text = norm(raw)
            if UNSAFE.search(text):
                continue
            span = (clause.start(), clause.end())
            objects = mentions(text)
            if turn["speaker"] == "client" and len(objects) == 1:
                name, kind = next(iter(objects))
                found = [(m.start(), m.end(), value) for pattern, value in VALUES["service_state"]
                         for m in pattern.finditer(text)]
                found = [(a, b, v) for a, b, v in found if not any(
                    x <= a and y >= b and y-x > b-a for x, y, _ in found)]
                # Multiple symptoms and objects require semantic resolution by the model.
                if len({v for _, _, v in found}) == 1:
                    start, _, value = found[0]
                    if not re.search(r"\b(?:не|нет|без)\s*$", text[:start]):
                        facts.append(make_fact(call, turn, span, name, kind, "service_state", value,
                                               -1 if value == "больше не используется" else 1))
            ticket = ticket_span(raw)
            ticket_text = norm(raw[ticket[1]:ticket[2]]) if ticket else ''
            # This fix only extends ASR recognition for explicitly dated status
            # evidence; do not broadly introduce undated fuzzy ticket matches.
            asr_ticket = bool(re.search(r"\bзаяфк[аиу]\b", ticket_text))
            dated_asr = not asr_ticket or explicit_date(ticket_text, call['started_at']) is not None
            if ticket and dated_asr and not re.search(r"\b(?:не|нет)\b", ticket_text):
                statuses = {v for p, v in VALUES["ticket_status"] if p.search(ticket_text)}
                if len(statuses) == 1:
                    local_span = (clause.start() + ticket[1], clause.start() + ticket[2])
                    facts.append(make_fact(call, turn, local_span, f"заявка {ticket[0]}", "ticket",
                                           "ticket_status", statuses.pop()))
            if turn["speaker"] == "operator" and re.search(r"\b(?:оформляю|подтверждаю|согласовали|договорились)\b", text):
                next_turn = call["turns"][turn_position + 1] if turn_position + 1 < len(call["turns"]) else None
                confirmed = next_turn and next_turn["speaker"] == "client" and re.fullmatch(
                    r"\s*(?:да|да,? подходит|подходит|согласен|согласна|хорошо)(?:,? спасибо)?[.!]?\s*",
                    norm(next_turn["text"]))
                agreements = [v for v in CATALOG["agreements"] if literal(v).search(text)]
                if confirmed and len(agreements) == 1 and not re.search(r"\bне\b", text):
                    facts.append(make_fact(call, turn, span, "-", "client", "agreement", agreements[0]))
            if turn["speaker"] != "client":
                continue
            if re.search(r"\b(?:у меня|мой|мои)\b.*\bтариф\b", text) and not re.search(r"\bне\b", text):
                hits = [(m.start(), m.end(), v) for p, v in VALUES["tariff"] for m in p.finditer(text)]
                plans = {v for a, b, v in hits if not any(x <= a and y >= b and y-x > b-a for x, y, _ in hits)}
                if len(plans) == 1:
                    facts.append(make_fact(call, turn, span, "-", "client", "tariff", plans.pop()))
            action = re.search(r"\b(?:я\s+)?(?:уже\s+)?перезагрузил[аи]?\s+(роутер|модем|телефон|приставку)\b", text)
            if action and not re.search(r"\bне\s*$", text[:action.start()]):
                device = {"роутер": "роутера", "модем": "модема", "телефон": "телефона", "приставку": "приставки"}[action[1]]
                value = f"перезагрузка {device}"
                if re.search(r"\bне помогл[ао]?\b", text):
                    value += " — не помогло"
                facts.append(make_fact(call, turn, span, "-", "client", "action", value))
    return close_rule_intervals(prefer_dated_ticket_evidence(facts, call["started_at"]), call["started_at"])


def close_rule_intervals(facts, started_at):
    """Close only directly extracted states with strictly later, known timestamps."""
    for fact in facts:
        if fact["attribute"] not in SINGLE or fact["polarity"] != 1:
            continue
        if explicit_date(fact["source"]["quote"], started_at) is None:
            continue
        later = [f for f in facts if f["object"] == fact["object"] and
                 f["attribute"] == fact["attribute"] and f["polarity"] == 1 and
                 f["value"] != fact["value"] and
                 explicit_date(f["source"]["quote"], started_at) is not None and
                 parse_iso(f["valid_from"]) > parse_iso(fact["valid_from"])]
        if later:
            fact["valid_to"] = min(later, key=lambda f: parse_iso(f["valid_from"]))["valid_from"]
    return facts


def enrich_and_merge(call, model_facts, rule_facts):
    facts = deepcopy(model_facts)
    turns = {t["idx"]: t for t in call["turns"]}
    for fact in facts:
        turn = turns[fact["source"]["turn_idx"]]
        # An exact substring is real evidence; never fabricate a paraphrased quote.
        match = literal(fact["value"]).search(norm(turn["text"]))
        # norm collapses whitespace: use an original-length normalization for offsets.
        match = literal(fact["value"]).search(turn["text"].lower().replace("ё", "е")) if match else None
        if match:
            fact["source"].update(span=[match.start(), match.end()], quote=turn["text"][match.start():match.end()])
    for rule in rule_facts:
        overlaps = [f for f in facts if f["source"]["turn_idx"] == rule["source"]["turn_idx"]
                    and f["attribute"] == rule["attribute"] and norm(f["value"]) == norm(rule["value"])
                    and f["polarity"] == rule["polarity"] and
                    (norm(f["object"]["name"]) == norm(rule["object"]["name"]) or
                     f["object"]["type"] == rule["object"]["type"] == "client")]
        if overlaps:
            # Preserve model date labels/identity, attach an actually observed quote.
            for fact in overlaps:
                fact["source"] = deepcopy(rule["source"])
        else:
            # Do not add a competing value at the same object/attribute/turn.
            conflict = any(f["source"]["turn_idx"] == rule["source"]["turn_idx"] and
                           f["attribute"] == rule["attribute"] and
                           f["object"]["name"] == rule["object"]["name"] for f in facts)
            if not conflict:
                facts.append(rule)
    seen, unique = set(), []
    for fact in facts:
        key = (fact["object"]["id"], fact["attribute"], fact["value"], fact["polarity"],
               fact["valid_from"], fact["valid_to"], fact["source"]["turn_idx"])
        if key not in seen:
            seen.add(key)
            unique.append(fact)
    return unique
