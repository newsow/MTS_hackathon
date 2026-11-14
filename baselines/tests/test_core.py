import copy
import unittest
from baselines.codec import decode, encode, fact_key, pack_date, unpack_date
from baselines.common import account_id, public_call
from baselines.evaluate import score_calls
from baselines.inference import merge_chunks, windows
from baselines.prepare import split_accounts
from baselines.prompts import messages, supervised_record


def sample(cid="a:call1", name="интернет"):
    return {"call_id": cid, "started_at": "2026-11-14T09:00:00", "duration_sec": 30,
            "turns": [{"idx": 7, "speaker": "client", "text": "Со вчерашнего дня не работает интернет."}],
            "facts": [{"object": {"id": cid+":o1", "type": "service", "name": name},
                       "attribute": "service_state", "value": "не работает", "polarity": 1,
                       "valid_from": "2026-11-13T00:00:00", "valid_to": None,
                       "source": {"turn_idx": 7}, "speaker": "client", "confirmed": True}]}


class FakeTokenizer:
    eos_token_id = 1
    pad_token_id = 1
    def apply_chat_template(self, msgs, **kwargs):
        return [2] * (10 + len(msgs[-1]["content"]) // 5)
    def encode(self, text, **kwargs):
        return [3] * len(text)


class CoreTests(unittest.TestCase):
    def test_roundtrip_unicode_escaping_dates_and_identity(self):
        c = sample(name='роутер|"x"\nдва')
        f = copy.deepcopy(c["facts"][0])
        f["object"]["id"] += "other"
        f["value"] = "больше не используется"
        f["polarity"] = -1
        f["valid_from"] = f["valid_to"] = "2026-11-14T09:30:00"
        c["facts"].append(f)
        p, d = decode(encode(c), c)
        self.assertFalse(d["issues"])
        self.assertEqual([fact_key(f) for f in c["facts"]], [fact_key(f) for f in p["facts"]])
        self.assertNotEqual(p["facts"][0]["object"]["id"], p["facts"][1]["object"]["id"])

    def test_dates_preserve_time_and_null(self):
        anchor = "2026-11-14T09:00:00"
        for value in (None, "2024-01-01T00:00:00", "2026-11-14T09:00:00.123+03:00"):
            self.assertEqual(unpack_date(pack_date(value, anchor), anchor), value)

    def test_invalid_source_not_repaired(self):
        c = sample()
        p, d = decode(encode(c).replace('["F",7,', '["F",6,'), c)
        self.assertEqual(p["facts"], [])
        self.assertIn("source turn", d["issues"][0]["reason"])

    def test_bad_lines_keep_valid_prefix_but_report_error(self):
        c = sample()
        p,d = decode(encode(c).replace('["E"]', '```'), c)
        self.assertEqual(len(p["facts"]), 1)
        self.assertFalse(d["ended"])
        self.assertEqual(len(d["issues"]), 2)

    def test_input_allowlist_no_gold_leak(self):
        c = sample()
        c["facts"][0]["value"] = "SECRET_GOLD"
        c["hidden_answer"] = "SECRET_EXTRA"
        self.assertNotIn("SECRET", str(messages(c, "fewshot")))
        self.assertNotIn("facts", public_call(c))
        c["turns"].append(copy.deepcopy(c["turns"][0]))
        with self.assertRaises(ValueError):
            public_call(c)

    def test_completion_only_mask_and_eos(self):
        row = supervised_record(FakeTokenizer(), sample(), "target", 10000)
        self.assertEqual(row["labels"][-7:], [3]*6+[1])
        self.assertTrue(all(x == -100 for x in row["labels"][:-7]))
        self.assertIsNone(supervised_record(FakeTokenizer(), sample(), "target", 1))

    def test_split_account_disjoint_and_order_stable(self):
        calls = [sample(f"{a}:call{i}") for a in range(20) for i in range(2)]
        tr, dev = split_accounts(calls)
        tr2, dev2 = split_accounts(list(reversed(calls)))
        self.assertFalse({account_id(c) for c in tr} & {account_id(c) for c in dev})
        self.assertEqual({c["call_id"] for c in dev}, {c["call_id"] for c in dev2})

    def test_exact_metric_wrong_object_and_temporal_recall_denominator(self):
        g = sample()
        p = copy.deepcopy(g)
        p["facts"][0]["object"]["name"] = "телевизор"
        score = score_calls([g], [p])
        self.assertEqual(score["diagnostic_exact"]["fact_f1"], 0)
        self.assertEqual(score_calls([g], [{"call_id": g["call_id"], "facts": []}])["diagnostic_exact"]["temporal_recall"], 0)
        with self.assertRaises(ValueError):
            score_calls([g], [])

    def test_overlapping_windows_dedup_preserves_multiplicity(self):
        c = sample()
        p,_ = decode(encode(c), c)
        self.assertEqual(len(merge_chunks([p,p], c["call_id"])["facts"]), 1)
        p["facts"].append(copy.deepcopy(p["facts"][0]))
        self.assertEqual(len(merge_chunks([p,p], c["call_id"])["facts"]), 2)

    def test_window_coverage_indices_and_no_gold(self):
        c = sample()
        c["turns"] = [{"idx": i*2, "speaker": "client", "text": "x"*50} for i in range(12)]
        cfg = {"max_length": 200, "max_new_tokens": 20, "prompt_mode": "sft", "overlap_turns": 2}
        chunks = windows(c, FakeTokenizer(), cfg)
        self.assertGreater(len(chunks), 1)
        self.assertEqual({t["idx"] for w in chunks for t in w["turns"]}, {t["idx"] for t in c["turns"]})
        self.assertTrue(all("facts" not in w for w in chunks))
        with self.assertRaises(ValueError):
            windows(c, FakeTokenizer(), {**cfg, "max_length": 21})


if __name__ == "__main__":
    unittest.main()
