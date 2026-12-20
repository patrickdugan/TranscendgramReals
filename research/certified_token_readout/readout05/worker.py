"""One local inference process. Standard input and output use UTF-8 JSON lines."""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import torch

from decoder import Decoder, stock

MAX_BYTES = 32768
MANIFEST = "d1bddea4486018cfd84bc5914f301c1df5d27fd2d7738bf8da143db1aa590ee2"


def check_files(folder):
    """Only accept the released 04 checkpoint. Model code is never downloaded."""
    meta = (folder / "oci.json").read_bytes()
    if hashlib.sha256(meta).hexdigest() != MANIFEST:
        raise ValueError("unknown manifest")
    layers = json.loads(meta)["layers"]
    permitted = {"oci.json"} | {
        x["annotations"]["org.cncf.model.filepath"] for x in layers
    }
    if any(
        f.name not in permitted or f.is_symlink() or not f.is_file()
        for f in folder.iterdir()
    ):
        raise ValueError("unexpected checkpoint entry")
    for item in layers:
        f = folder / item["annotations"]["org.cncf.model.filepath"]
        with f.open("rb") as src:
            if (
                f.stat().st_size != item["size"]
                or "sha256:" + hashlib.file_digest(src, "sha256").hexdigest()
                != item["digest"]
            ):
                raise ValueError("model file failed verification")


def headroom():
    # The packed matrices require a second copy of the BF16 projections.
    try:
        cg = Path("/sys/fs/cgroup")
        bound = (cg / "memory.max").read_text().strip()
        if (
            bound != "max"
            and int(bound) - int((cg / "memory.current").read_text()) < 5 * 2**30
        ):
            return False
        kb = next(
            int(x.split()[1])
            for x in Path("/proc/meminfo").read_text().splitlines()
            if x.startswith("MemAvailable:")
        )
        return kb > 5 * 2**20
    except (OSError, StopIteration, ValueError):
        return False


class Worker:
    """Single-consumer service. A failed shadow check disables acceleration for this worker."""

    def __init__(self, decoder, shadow_every=0):
        self.decoder = decoder
        self.shadow_every = shadow_every
        self.served = 0
        self.reason = decoder.reason

    def handle(self, request):
        if (
            not isinstance(request, dict)
            or set(request) - {"text", "max_tokens"}
            or not isinstance(request.get("text"), str)
        ):
            raise ValueError("invalid fields")
        user = request["text"]
        user.encode("utf-8")
        steps = request.get("max_tokens", 32)
        from decoder import MAX_OUTPUT

        if type(steps) is not int or steps < 1 or steps > MAX_OUTPUT:
            raise ValueError("invalid budget")
        start = time.perf_counter_ns()
        d = self.decoder
        shadow = bool(
            not self.reason
            and self.shadow_every
            and self.served % self.shadow_every == 0
        )
        checked = None
        with torch.inference_mode():
            if not self.reason:
                try:
                    result = d.generate(user, steps, audit=shadow)
                except (RuntimeError, OverflowError):
                    # Discard the entire request-local cache. No partially verified output is returned.
                    self.reason = "runtime"
                if not self.reason and shadow:
                    checked = stock(d.origin, d.tok, user, steps, audit=True)
                    if checked.ids != result.ids or result.digest != checked.digest:
                        self.reason = "shadow_mismatch"
            if self.reason:
                result = checked or stock(d.origin, d.tok, user, steps, audit=False)
        self.served += 1
        return {
            "text": result.text,
            "ids": result.ids,
            "route": "stock"
            if self.reason or result.counts.get("fallback")
            else "transfer",
            "reason": self.reason,
            "shadow": shadow,
            "elapsed_ns": time.perf_counter_ns() - start,
            "stats": result.counts,
        }


def serve(worker, infile, outfile):
    # Bound each record before parsing. A malformed record never ends the stream.
    while line := infile.readline(MAX_BYTES + 1):
        if len(line) > MAX_BYTES:
            while line and not line.endswith(b"\n"):
                line = infile.readline(MAX_BYTES + 1)
            payload = {"error": "request_too_large"}
        else:
            try:
                payload = worker.handle(json.loads(line.decode("utf-8")))
            except (ValueError, UnicodeError, RecursionError):
                payload = {"error": "invalid_request"}
            except (RuntimeError, OverflowError, MemoryError):
                worker.reason = "runtime"
                payload = {"error": "inference_failed"}
        print(
            json.dumps(payload, ensure_ascii=True, separators=(",", ":")),
            file=outfile,
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--stock", action="store_true", help="disable speculative execution"
    )
    parser.add_argument(
        "--shadow-every",
        type=int,
        default=0,
        help="check first request and every N thereafter against stock, zero disables",
    )
    args = parser.parse_args()
    if args.shadow_every < 0:
        parser.error("shadow frequency must be non-negative")
    check_files(args.checkpoint)
    os.environ["HF_HUB_OFFLINE"] = "1"
    from transformers import AutoTokenizer, Qwen3ForCausalLM

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    tok = AutoTokenizer.from_pretrained(
        args.checkpoint, local_files_only=True, trust_remote_code=False
    )
    m, info = Qwen3ForCausalLM.from_pretrained(
        args.checkpoint,
        local_files_only=True,
        trust_remote_code=False,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        output_loading_info=True,
    )
    if (
        any(info.values())
        or m.lm_head.weight.data_ptr() != m.model.embed_tokens.weight.data_ptr()
    ):
        raise RuntimeError("unexpected model weights")
    d = Decoder(m.eval(), tok, enable=not args.stock and headroom())
    print(
        json.dumps({"ready": True, "accelerated": not d.reason, "reason": d.reason}),
        file=sys.stderr,
        flush=True,
    )
    serve(Worker(d, args.shadow_every), sys.stdin.buffer, sys.stdout)


if __name__ == "__main__":
    main()
