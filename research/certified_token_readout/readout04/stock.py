"""Secondary compatibility check with unmodified Transformers greedy generation."""

import json
from time import perf_counter_ns as now

import torch
from transformers import GenerationConfig

from model import DEV, OUT, book, get, prompts, save


@torch.inference_mode()
def main():
    m, tok = get()
    cfg = GenerationConfig(
        do_sample=False,
        use_cache=True,
        eos_token_id=[151645, 151643],
        pad_token_id=151643,
        max_new_tokens=20,
    )
    cases = prompts(tok)
    assert cases == json.loads((OUT / "prompts.json").read_text())
    raw = json.loads((OUT / "timing.json").read_text())["raw"]

    def run(text):
        before = now()
        x = tok(text, return_tensors="pt", add_special_tokens=False)
        out = m.generate(
            **x,
            generation_config=cfg,
            use_model_defaults=False,
            do_sample=False,
            return_dict_in_generate=True,
            output_logits=True,
        )
        y = out.sequences
        ids = y[0, x["input_ids"].shape[1] :].tolist()
        tok.decode(ids, clean_up_tokenization_spaces=False)
        ns = now() - before
        assert ids == [int(v[0].argmax()) for v in out.logits]
        return ids, ns

    run(book(DEV[1])[3000:3170])
    rows = []
    for i, p in enumerate(cases):
        target = next(
            r["ids"] for r in raw if r["arm"] == "combined" and r["prompt"] == i
        )
        ids, ns = run(p["text"])
        shared = next(
            (k for k, (a, b) in enumerate(zip(target, ids)) if a != b),
            min(len(ids), len(target)),
        )
        rows.append(
            {
                "prompt": i,
                "ids": ids,
                "shared_prefix": shared,
                "same": target == ids,
                "wall_ns": ns,
            }
        )
        print(p["name"], len(ids), shared, flush=True)
    save(
        "stock",
        {
            "raw": rows,
            "greedy_argmax_checked": True,
            "exact_sequences": sum(r["same"] for r in rows),
            "emitted": sum(len(r["ids"]) for r in rows),
            "wall_ms_per_token": sum(r["wall_ns"] for r in rows)
            / sum(len(r["ids"]) for r in rows)
            / 1e6,
        },
    )


if __name__ == "__main__":
    main()
