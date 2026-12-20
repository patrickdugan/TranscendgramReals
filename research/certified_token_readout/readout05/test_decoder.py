"""Fast CPU tests with independent deterministic greedy output and cache cursor."""

import io
import json
import random
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

import decoder
from decoder import Decoder, Result
from propose import Transfer, apply, generalize, longest, lookup, suffix
from worker import MAX_BYTES, Worker, check_files, serve


class Chars:
    all_special_tokens = ("<control>",)

    def encode(self, s, **kw):
        return list(map(ord, s))

    def decode(self, ids, **kw):
        return "".join(map(chr, ids))

    def apply_chat_template(self, messages, **kw):
        return self.encode("template:" + messages[0]["content"] + "\n")


class ProposalTest(unittest.TestCase):
    def test_order_dates_and_newlines(self):
        tok = Chars()
        for delim in ["|", "\t", ",", ";"]:
            t = Transfer(
                ("city|year\nMálaga|1994\nKyōto|2007\nLisbon|2011").replace("|", delim)
            )
            p = tok.encode("1994 - Málaga\n")
            self.assertEqual(tok.decode(t.predict(p, tok, 7)), "2007 - ")
            self.assertEqual(
                tok.decode(t.predict(p + tok.encode("2007 - Ky"), tok, 3)), "ōto"
            )
            self.assertEqual(t.predict(p, tok, 0), [])

    def test_inline_and_no_copy(self):
        t = Transfer("Ada,410\nBob,157\nCy,360")
        tok = Chars()
        self.assertEqual(
            tok.decode(t.predict(tok.encode("Ada=410; Bob"), tok, 7)), "=157; C"
        )
        self.assertEqual(t.predict(tok.encode("Ada=410; Bob?"), tok, 6), [])
        self.assertEqual(t.predict(tok.encode("Ada=410; Bob\ufffd"), tok, 6), [])
        self.assertEqual(Transfer("write a poem").predict([65], tok, 4), [])
        self.assertEqual(
            Transfer("A|X\nB|X\nC|X").predict(tok.encode("X\n"), tok, 6), []
        )

    def test_match_boundaries(self):
        line = "New York 100 vs York 10"
        slots = generalize(line, ["New York", "York", "10"])
        self.assertEqual(apply(line, slots, ["New", "Old", "76"]), "New 100 vs Old 76")

    def test_seam_and_ambiguity(self):
        tok = Chars()
        ids = tok.encode("A\n")
        t = Transfer("A|4\nABC|5\nABD|6")
        with patch.object(tok, "encode", return_value=[66, 1, 2, 3]):
            self.assertEqual(t.predict(ids, tok, 7), [])
        with patch.object(
            t, "spans", return_value=[(2, i, "A", [(0, 1, 0)]) for i in (1, 2)]
        ):
            self.assertEqual(t.predict(ids, tok, 7), tok.encode("AB"))

    def test_lookup_policies(self):
        for p in (lookup, longest, suffix):
            self.assertEqual(p([4, 5, 6, 7, 4, 5], 1), [6])
            self.assertEqual(p([4, 5, 6, 7, 4, 5], 0), [])
            self.assertEqual(p([5, 6, 7], 3), [])
        self.assertEqual(lookup([5, 6, 151645, 7, 5, 6], 4), [])
        self.assertEqual(longest([8, 9, 8, 9], 7), [8, 9, 8, 9, 8, 9, 8])


class Cache:
    def __init__(self, prompt):
        self.p = prompt
        self.s = []
        self.rollbacks = []

    def get_seq_length(self):
        return len(self.p) + len(self.s)

    def crop(self, n):
        self.rollbacks.append(self.get_seq_length() - n)
        self.s = self.s[: n - len(self.p)]


class Toy:
    training = False

    def __init__(self, answer):
        self.answer = answer + [3] * 16

    def __call__(self, x, past_key_values=None, use_cache=True):
        seq = x[0].tolist()
        c = past_key_values
        if c is None:
            self.last = c = Cache(seq)
            values = [self.answer[0]] * len(seq)
        else:
            assert c.s + [seq[0]] == self.answer[: len(c.s) + 1], (
                "stale or missing cache entry"
            )
            values = self.answer[len(c.s) + 1 : len(c.s) + len(seq) + 1]
            c.s.extend(seq)
        return SimpleNamespace(
            past_key_values=c,
            last_hidden_state=torch.nn.functional.one_hot(
                torch.tensor([values]), 128
            ).to(torch.bfloat16),
        )


def fake(answer):
    model = Toy(answer)
    d = Decoder(model, Chars(), enable=False)
    d.reason = ""
    d.trunk = model
    d.head = lambda x: x
    return d


@patch("decoder.torch.get_num_threads", return_value=4)
class GenerationTest(unittest.TestCase):
    def setUp(self):
        eos = patch.object(decoder, "EOS", {3})
        eos.start()
        self.addCleanup(eos.stop)

    def test_repeated_random_sequences(self, _):
        rng = random.Random(504)
        for limit in [1, 2, 3, 7, 8, 9, 32, 63]:
            for k in range(6):
                answer = [rng.choice([65, 66, 67]) for _ in range(rng.randint(1, 60))]
                d = fake(answer)
                baseline = d.generate("ABCABA", limit, policy="serial", audit=True)
                self.assertEqual(baseline.ids, (answer + [3])[:limit])
                for policy in decoder.POLICIES[:-1]:
                    r = d.generate("ABCABA", limit, policy=policy, audit=True)
                    self.assertEqual((r.ids, r.digest), (baseline.ids, baseline.digest))
                    self.assertEqual(
                        len(r.ids), r.counts["calls"] + r.counts["accepted"]
                    )

    def test_rejection_and_eos(self, _):
        class Draft:
            def __init__(self, p):
                pass

            def predict(self, ids, tok, n):
                return [66] * n

        for i in range(8):
            answer = [65] + [66] * i + [65, 67, 66]
            d = fake(answer)
            r = d._run("new request", 32, "external", True, None, external=Draft)
            self.assertEqual(r.ids, answer + [3])
            if i < 7:
                self.assertEqual(d.trunk.last.rollbacks[0], 7 - i)
            d = fake(answer[: i + 1])
            r = d._run("new request", 32, "external", True, None, external=Draft)
            self.assertEqual(r.ids, answer[: i + 1] + [3])

    def test_thread_isolation(self, _):
        d = fake([65, 10, 66, 10, 67, 10])
        with ThreadPoolExecutor(3) as pool:
            runs = list(
                pool.map(d.generate, ["A|5\nB|6\nC|7", "test", "A|C\nB|X\nC|Z"] * 3)
            )
        self.assertTrue(all(r.ids == [65, 10, 66, 10, 67, 10, 3] for r in runs))

    def test_cancel_and_recover(self, _):
        d = fake([65, 66, 67])
        event = threading.Event()
        event.set()
        with self.assertRaises(InterruptedError):
            d.generate("sample", cancel=event)
        with self.assertRaises(InterruptedError):
            d.generate(
                "sample", cancel=Mock(is_set=Mock(side_effect=[False, False, True]))
            )
        self.assertEqual(d.generate("recovered").ids, [65, 66, 67, 3])

    def test_constraints(self, _):
        d = fake([65])
        for text in [" " * 4, 5, None, "a" * 8193, "a" * 2048, "<control>"]:
            with self.assertRaises(ValueError):
                d.generate(text)
        for n in [True, 0, None, -1, 257, 1.0]:
            with self.assertRaises(ValueError):
                d.generate("a", n)
        with self.assertRaises(ValueError):
            d.generate("a", policy="bad")
        d.origin.training = True
        with self.assertRaises(ValueError):
            d.generate("a")

    def test_preflight_failure(self, _):
        with (
            patch.object(decoder, "compatible", return_value=True),
            patch.object(decoder, "prepare", side_effect=OSError),
        ):
            d = Decoder(Toy([65]), Chars())
        self.assertIn("preflight failed", d.reason)
        with patch.object(decoder, "stock", return_value=Result("A", [65], {}, None)):
            self.assertTrue(d.generate("x").counts["fallback"])


class WorkerTest(unittest.TestCase):
    def test_manifest_failure(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            (p / "oci.json").write_text("{}")
            with self.assertRaises(ValueError):
                check_files(p)

    def test_shadow_and_sticky_failure(self):
        for bad in [
            Result("B", [66], {}, "ok"),
            Result("A", [65], {}, "bad"),
            RuntimeError(),
        ]:
            d = Mock(reason="")
            d.generate.side_effect = [bad]
            w = Worker(d, shadow_every=1)
            with patch("worker.stock", return_value=Result("A", [65], {}, "ok")):
                for i in range(2):
                    r = w.handle({"text": "question"})
                    self.assertEqual((r["route"], r["ids"]), ("stock", [65]))
                    self.assertTrue(r["reason"])
            d.generate.assert_called_once()

    def test_periodic_shadow(self):
        r = Result("A", [65], {}, "ok")
        d = Mock(reason="")
        d.generate.return_value = r
        w = Worker(d, 2)
        with patch("worker.stock", return_value=r):
            self.assertEqual(
                [w.handle({"text": "x"})["shadow"] for _ in range(4)],
                [True, False, True, False],
            )

    def test_stream_recovery(self):
        d = Mock(reason="disabled")
        malformed = [
            b"x" * (2 * MAX_BYTES),
            b"[]",
            b"{}",
            b"\xff",
            b'{"text":"x","other":1}',
            b'{"text":"x","max_tokens":true}',
            b'{"text":"\\ud800"}',
            b"[" * 4096,
        ]
        src = io.BytesIO(b"\n".join(malformed + [b'{"text":"hello"}']))
        out = io.StringIO()
        with patch("worker.stock", return_value=Result("A", [65], {}, None)):
            serve(Worker(d), src, out)
        payload = list(map(json.loads, out.getvalue().splitlines()))
        self.assertEqual(len(payload), len(malformed) + 1)
        self.assertEqual(payload[0]["error"], "request_too_large")
        self.assertTrue(all(r["error"] == "invalid_request" for r in payload[1:-1]))
        self.assertEqual(payload[-1]["route"], "stock")
