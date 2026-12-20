"""Offline Qwen3-1.7B and benign text fixtures."""

import hashlib
import json
import os
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, Qwen3ForCausalLM

W = Path(os.environ["W"])
MODEL = W / "qwen"
OUT = Path(os.environ.get("RESULTS04", W / "results"))
V, D = 151936, 2048
EOS = {151645, 151643}
DEV = ("bryant-stories", "melville-moby_dick", "carroll-alice")
BOOKS = (
    "austen-emma",
    "chesterton-thursday",
    "milton-paradise",
    "shakespeare-caesar",
    "austen-persuasion",
    "chesterton-brown",
    "shakespeare-macbeth",
    "bible-kjv",
)
TASKS = {
    "extract": "List only the station names in order, one per line. The train calls at Elder Junction, Silver Lake, West Ferry, Morning Hill, Pine Street, Apple Market, and North Field.",
    "science": "Why does a wet towel dry faster on a windy day? Explain to a school child in two sentences.",
    "copy": "Repeat this line exactly once, without commentary. Yellow leaves on the footbridge fluttered over a quiet stream as the sun disappeared behind the hill.",
    "code": "Write a short Python function that takes a list of temperatures in Celsius and returns a list of temperatures in Fahrenheit.",
    "summary": "In a sentence, summarize the following. The library is closing its reading room for repairs next week. Books can still be returned at the side entrance. Staff will answer requests by phone.",
    "series": "Continue the pattern for six more lines, with no explanation.\nMonday: red, blue, green\nTuesday: blue, green, red\nWednesday: green, red, blue",
    "translation": "Translate to French. The children took their paper boats to the river, then walked home together under light rain.",
    "format": "Convert this inventory to a JSON array with keys item and count. Four red pencils, seven blue notebooks, and two wooden rulers.",
}


def digest(x):
    return hashlib.sha256(x).hexdigest()


def save(name, data):
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / (name + ".json")).write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )


def get():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    tok = AutoTokenizer.from_pretrained(
        MODEL, local_files_only=True, trust_remote_code=False
    )
    m, info = Qwen3ForCausalLM.from_pretrained(
        MODEL,
        local_files_only=True,
        trust_remote_code=False,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        output_loading_info=True,
    )
    assert not any(info.values()), info
    assert (
        m.lm_head.weight.shape == (V, D)
        and m.lm_head.weight.data_ptr() == m.model.embed_tokens.weight.data_ptr()
    )
    return m.eval(), tok


def book(name):
    archive = Path(os.environ.get("BOOKS04", W.parent / "gutenberg.zip"))
    assert (
        digest(archive.read_bytes())
        == "2d3c3ab548c653944310f37f536443ec85d0a0ad855fcae217a0c9efdce2d611"
    )
    with zipfile.ZipFile(archive) as z:
        return z.read("gutenberg/" + name + ".txt").decode("latin-1")


def prompts(tok):
    result = []
    for b in BOOKS:
        s = book(b)
        ids = tok.encode(
            s[len(s) // 2 : len(s) // 2 + 12000], add_special_tokens=False
        )[128:192]
        text = tok.decode(ids, clean_up_tokenization_spaces=False)
        assert len(ids) == 64 and tok.encode(text, add_special_tokens=False) == ids
        result.append({"name": b, "group": "books", "text": text, "ids": ids})
    for task, value in TASKS.items():
        text = tok.apply_chat_template(
            [{"role": "user", "content": value}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        result.append(
            {
                "name": task,
                "group": "tasks",
                "text": text,
                "ids": tok.encode(text, add_special_tokens=False),
            }
        )
    return result


@torch.inference_mode()
def fit(m, tok):
    x = []
    for b in DEV:
        ids = tok.encode(book(b)[:16000], add_special_tokens=False)[256:1280]
        t = time.perf_counter()
        h = m.model(
            torch.tensor(ids).reshape(4, 256), use_cache=False
        ).last_hidden_state
        print(b, h.shape, h.abs().amax().item(), time.perf_counter() - t, flush=True)
        x.append(h.reshape(-1, D).float().numpy())
    np.save(W / "fit.npy", np.concatenate(x))
    print(
        "n",
        sum(p.numel() for p in m.parameters()),
        m.lm_head.weight.abs().amax().item(),
    )
    save("prompts", prompts(tok))


if __name__ == "__main__":
    fit(*get())
