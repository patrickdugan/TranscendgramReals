"""Bounded batch-one decoder for an immutable Qwen3-1.7B CPU worker."""

import hashlib
import threading
from dataclasses import dataclass
from time import perf_counter_ns as now

import torch
from transformers import GenerationConfig

from backend import prepare
from propose import EOS, Transfer, longest, lookup, suffix

POLICIES = ("transfer", "lookup", "suffix", "longest", "serial")
MAX_INPUT = 2048
MAX_OUTPUT = 256


def config(steps):
    return GenerationConfig(
        do_sample=False,
        use_cache=True,
        eos_token_id=sorted(EOS),
        pad_token_id=151643,
        max_new_tokens=steps,
    )


def encode(tokenizer, user):
    if not isinstance(user, str) or not user.strip() or len(user) > 8192:
        raise ValueError("expected a nonempty user message up to 8192 characters")
    if any(x in user for x in tokenizer.all_special_tokens):
        raise ValueError("control tokens are not permitted in user text")
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": user}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    if not 8 < len(ids) <= MAX_INPUT:
        raise ValueError("prompt exceeds token budget")
    return ids


def log_hash(logits):
    # Canonical BF16 bit patterns, independent of return dtype.
    h = hashlib.sha256()
    for row in logits:
        h.update(row.bfloat16().contiguous().view(torch.uint16).numpy())
    return h.hexdigest()


@dataclass
class Result:
    text: str
    ids: list
    counts: dict
    digest: str | None


def stock(m, tok, user, limit, assisted=False, audit=True):
    t = now()
    ids = encode(tok, user)
    x = torch.tensor([ids])
    extra = (
        {"prompt_lookup_num_tokens": 7, "max_matching_ngram_size": 2}
        if assisted
        else {}
    )
    out = m.generate(
        input_ids=x,
        attention_mask=torch.ones_like(x),
        generation_config=config(limit),
        use_model_defaults=False,
        do_sample=False,
        return_dict_in_generate=True,
        output_logits=audit,
        **extra,
    )
    generated = out.sequences[0, len(ids) :].tolist()
    text = tok.decode(
        generated, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    elapsed = now() - t
    if audit and not assisted and generated != [int(a[0].argmax()) for a in out.logits]:
        raise RuntimeError("non-greedy stock path")
    return Result(
        text,
        generated,
        {"wall_ns": elapsed, "input_tokens": len(ids)},
        log_hash(out.logits) if audit else None,
    )


class Decoder:
    """Own one instance per CPU worker. Inputs are a single plain user turn."""

    @torch.inference_mode()
    def __init__(self, model, tokenizer, *, enable=True):
        self.origin, self.tok = model, tokenizer
        self.lock = threading.Lock()
        self.reason = "disabled"
        self.trunk = None
        self.head = None
        if not enable:
            return
        self.reason = "unsupported CPU, model, or runtime"
        if not compatible(model):
            return
        try:
            self.trunk, self.head = prepare(model)
            self._calibrate()
            self.reason = ""
        except (OSError, RuntimeError, ValueError) as e:
            self.trunk = self.head = None
            self.reason = f"preflight failed ({type(e).__name__})"

    def _calibrate(self):
        ids = encode(
            self.tok,
            "Write a short sentence about a train crossing a river. The sky is clear and the water is calm.",
        )
        base = self.origin.model(torch.tensor([ids[:-8]]), use_cache=True)
        expected = []
        for j in ids[-8:]:
            h = self.origin.model(
                torch.tensor([[j]]),
                past_key_values=base.past_key_values,
                use_cache=True,
            ).last_hidden_state
            expected.append(self.origin.lm_head(h))
        ref = torch.cat(expected, 1)
        for width in (1, 2, 4, 8):
            pre = self.trunk(torch.tensor([ids[:-8]]), use_cache=True)
            h = self.trunk(
                torch.tensor([ids[-8:][:width]]),
                past_key_values=pre.past_key_values,
                use_cache=True,
            ).last_hidden_state
            if not torch.equal(ref[:, :width], self.head(h)):
                raise RuntimeError("stock parity failed")

    @torch.inference_mode()
    def generate(
        self, user, max_tokens=32, *, policy="transfer", audit=False, cancel=None
    ):
        if (
            policy not in POLICIES
            or type(max_tokens) is not int
            or not 1 <= max_tokens <= MAX_OUTPUT
        ):
            raise ValueError("invalid policy or output budget")
        if self.origin.training:
            raise ValueError("model must stay in eval mode")
        with self.lock:
            if cancel is not None and cancel.is_set():
                raise InterruptedError
            if self.trunk is None or torch.get_num_threads() != 4:
                result = stock(self.origin, self.tok, user, max_tokens, audit=audit)
                result.counts["fallback"] = True
                return result
            return self._run(user, max_tokens, policy, audit, cancel)

    def _run(self, user, limit, policy, audit, cancel, *, external=None):
        start = now()
        history = encode(self.tok, user)
        n = len(history)
        source = Transfer(user) if policy == "transfer" else None
        if external is not None:
            source = external(history)
        plan_ns = now() - start
        first = self.trunk(torch.tensor([history]), use_cache=True)
        cache = first.past_key_values
        logits = self.head(first.last_hidden_state[0, -1:])
        after = now()
        all_logits = []
        reads = guessed = accepted = transfers = proposed = matched = 0
        proposal = []
        via = False
        while True:
            reads += 1
            predictions = logits.argmax(-1).tolist()
            for k, chosen in enumerate(predictions):
                if audit:
                    all_logits.append(logits[k])
                history.append(chosen)
                good = k < len(proposal) and chosen == proposal[k]
                if good:
                    accepted += 1
                    matched += int(via)
                if chosen in EOS or not good:
                    break
            if chosen in EOS or len(history) - n >= limit:
                break
            if cancel is not None and cancel.is_set():
                raise InterruptedError
            if k < len(proposal):
                cache.crop(len(history) - 1)
            if cache.get_seq_length() != len(history) - 1:
                raise RuntimeError("cache cursor")
            t = now()
            cap = min(7, limit - (len(history) - n) - 1)
            proposal = []
            if cap and source is not None:
                proposal = source.predict(history[n:], self.tok, cap)
            if external is not None and len(proposal) > cap:
                raise RuntimeError("excess proposal width")
            via = bool(proposal) and external is None
            if via:
                transfers += 1
                proposed += len(proposal)
            elif cap and policy in ("transfer", "suffix"):
                proposal = suffix(history, cap)
            elif cap and policy == "longest":
                proposal = longest(history, cap)
            elif cap and policy == "lookup":
                proposal = lookup(history, cap)
            guessed += len(proposal)
            plan_ns += now() - t
            batch = [chosen] + proposal
            h = self.trunk(
                torch.tensor([batch]), past_key_values=cache, use_cache=True
            ).last_hidden_state
            logits = self.head(h[0])
        ids = history[n:]
        text = self.tok.decode(
            ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        end = now()
        return Result(
            text,
            ids,
            {
                "wall_ns": end - start,
                "input_tokens": n,
                "first_logits_ns": after - start,
                "plan_ns": plan_ns,
                "calls": reads,
                "proposed": guessed,
                "accepted": accepted,
                "transfer_calls": transfers,
                "transfer_proposed": proposed,
                "transfer_accepted": matched,
            },
            log_hash(all_logits) if audit else None,
        )


def compatible(m):
    from pathlib import Path

    import transformers

    if not Path("/proc/cpuinfo").is_file():
        return False
    info = Path("/proc/cpuinfo").read_text().lower()
    cfg = m.config
    return (
        torch.__version__ == "2.9.1+cpu"
        and transformers.__version__ == "4.57.3"
        and "avx512_bf16" in info
        and "epyc 9v74" in info
        and torch.get_num_threads() == 4
        and torch.backends.mkldnn.enabled
        and cfg.model_type == "qwen3"
        and cfg._attn_implementation == "sdpa"
        and cfg.vocab_size == 151936
        and cfg.hidden_size == 2048
        and cfg.num_hidden_layers == 28
        and not cfg.use_sliding_window
        and not m.training
        and m.dtype == torch.bfloat16
        and m.device.type == "cpu"
    )
