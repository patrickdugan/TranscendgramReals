"""Independent full-model block and cache-isolation checks. No tuning."""

import json
import resource
import threading

import torch
from model import DEV, book, get

from bench import T
from decoder import EOS, Decoder, log_hash, stock


@torch.inference_mode()
def main():
    m, tok = get()
    d = Decoder(m, tok)
    if d.reason:
        raise RuntimeError(d.reason)
    x = torch.tensor([tok.encode(book(DEV[0])[:1200])[:80]])
    rows = []
    for width in range(9):
        trunk, head = (d.trunk, d.head) if width else (m.model, m.lm_head)
        stride = max(1, width)
        pre = trunk(x[:, :64], use_cache=True)
        hs = []
        ys = []
        for k in range(0, 16, stride):
            h = trunk(
                x[:, 64 + k : 64 + k + stride],
                past_key_values=pre.past_key_values,
                use_cache=True,
            ).last_hidden_state
            hs.append(h)
            ys.append(head(h))
        values = [pre.last_hidden_state, torch.cat(hs, 1), torch.cat(ys, 1)]
        if not width:
            ref = values
        rows.append(
            {
                "width": width or "reference",
                "digest": log_hash(values[-1]),
                "unequal_bits_by_tensor": [
                    int((u.view(torch.uint16) != v.view(torch.uint16)).sum())
                    for u, v in zip(values, ref)
                ],
                "max_abs": [
                    float((u - v).float().abs().max()) for u, v in zip(values, ref)
                ],
            }
        )
        print(rows[-1], flush=True)
    short = ("ok", "Reply with just OK and nothing else.", 12)
    jobs = [
        short,
        (
            "unicode",
            "Translate to German. 你好，世界！ An apple 🍎 and café au lait.",
            9,
        ),
        ("medium", "Count lines.\n" + ("A birch tree grows.\n" * 48), 6),
        ("long", "How many lines?\n" + ("The lighthouse is blue.\n" * 252), 5),
        ("one", "Write a song about winter snow.", 1),
        short,
    ]
    stress = []
    for label, user, limit in jobs:
        expected = stock(m, tok, user, limit)
        r = d.generate(user, limit, audit=True)
        stress.append(
            {
                "name": label,
                "limit": limit,
                "input_tokens": r.counts["input_tokens"],
                "ids": r.ids,
                "reference_ids": expected.ids,
                "digest": r.digest,
                "reference_digest": expected.digest,
                "eos": r.ids[-1] in EOS,
            }
        )
        print(stress[-1], flush=True)
    event = threading.Event()
    event.set()
    cancelled = False
    try:
        d.generate("test", cancel=event)
    except InterruptedError:
        cancelled = True
    receipt = {
        "widths": rows,
        "stress": stress,
        "cancelled": cancelled,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    with (T / "stress.json").open("x") as f:
        print(json.dumps(receipt, indent=2), file=f)


if __name__ == "__main__":
    main()
