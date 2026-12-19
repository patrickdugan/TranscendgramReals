"""Shared exact parsing and round-trip-verified lossless compression upper bounds.

Used by Regime 5 (decoy) and Regime 8 (incompressibility). Every MDL/grammar
encoder verifies lossless bit-for-bit round-trip reconstruction so reported
bit-lengths are valid prefix-free upper bounds on Kolmogorov complexity K(x).
"""

from __future__ import annotations

import bz2
import lzma
import math
import zlib
from collections import Counter
from typing import Any


def _elias_gamma_bits(n: int) -> int:
    """Bit length of Elias-gamma prefix-free code for positive integer n >= 1."""
    if n < 1:
        raise ValueError(f"Elias gamma requires n >= 1, got {n}")
    return 2 * n.bit_length() - 1


def _digits_to_str(digits: tuple[int, ...], base: int) -> str:
    """Losslessly map base-b digits to a compact Unicode string for C-speed substring search."""
    if base <= 94:
        return "".join(chr(33 + d) for d in digits)
    return "".join(chr(256 + d) for d in digits)


def lz76_complexity(digits: tuple[int, ...], base: int = 2) -> tuple[int, float]:
    """Exact Lempel-Ziv 1976 exhaustive-history parsing count and Kaspar-Schuster rate.

    Returns ``(phrase_count, normalized_rate)`` where
    ``normalized_rate = phrase_count * log_b(N) / N``.
    """
    n = len(digits)
    if n == 0:
        return 0, 0.0
    if n == 1:
        return 1, 1.0

    s = _digits_to_str(digits, base)
    i = 0
    count = 0
    while i < n:
        # Shortest l >= 1 such that s[i : i + l] does NOT start at any index < i.
        # Exponential search then binary search keeps long repetitive runs fast.
        if s.find(s[i : i + 1], 0, i) == -1:
            count += 1
            i += 1
            continue
        lo = 1
        hi = 2
        max_l = n - i
        while hi <= max_l and s.find(s[i : i + hi], 0, i + hi - 1) != -1:
            lo = hi
            hi = min(hi * 2, max_l + 1)
            if hi == lo:
                break
        hi = min(hi, max_l + 1)
        # Invariant: lo is reproducible; hi is either max_l + 1 or non-reproducible.
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if s.find(s[i : i + mid], 0, i + mid - 1) != -1:
                lo = mid
            else:
                hi = mid
        step = min(lo + 1, max_l)
        count += 1
        i += step

    log_b_n = math.log(n, base)
    rate = float(count * log_b_n / n)
    return count, rate


def lz78_complexity(digits: tuple[int, ...], base: int = 2) -> tuple[int, float]:
    """Exact Lempel-Ziv 1978 dictionary parsing count and normalized rate."""
    n = len(digits)
    if n == 0:
        return 0, 0.0
    if n == 1:
        return 1, 1.0

    s = _digits_to_str(digits, base)
    dictionary: set[str] = {""}
    phrase = ""
    count = 0
    for ch in s:
        cand = phrase + ch
        if cand in dictionary:
            phrase = cand
        else:
            dictionary.add(cand)
            count += 1
            phrase = ""
    if phrase:
        count += 1

    log_b_n = math.log(n, base)
    rate = float(count * log_b_n / n)
    return count, rate


def pack_digits_to_bytes(digits: tuple[int, ...], base: int = 2) -> bytes:
    """Pack base-b digits densely into bytes using ceil(log2(base)) bits per digit."""
    n = len(digits)
    if n == 0:
        return b""
    bits_per_sym = max(1, math.ceil(math.log2(base)))
    acc = 0
    acc_bits = 0
    out = bytearray()
    for d in digits:
        acc = (acc << bits_per_sym) | d
        acc_bits += bits_per_sym
        while acc_bits >= 8:
            acc_bits -= 8
            out.append((acc >> acc_bits) & 0xFF)
            acc &= (1 << acc_bits) - 1
    if acc_bits > 0:
        out.append((acc << (8 - acc_bits)) & 0xFF)
    return bytes(out)


def repair_grammar_mdl(
    digits: tuple[int, ...],
    base: int = 2,
    max_rules: int = 256,
) -> dict[str, Any]:
    """Round-trip-verified Re-Pair straight-line grammar MDL upper bound.

    Iteratively replaces the most frequent non-overlapping digram with a fresh
    nonterminal while doing so reduces the exact prefix-free encoding bitlength.
    """
    n = len(digits)
    if n == 0:
        return {
            "bits": 0,
            "ratio": 0.0,
            "rule_count": 0,
            "final_length": 0,
            "verified": True,
        }

    raw_capacity_bits = n * math.log2(base)
    seq = list(digits)
    rules: list[tuple[int, int]] = []

    def _encoded_bits(cur_rules: list[tuple[int, int]], cur_seq: list[int]) -> int:
        vocab = base + len(cur_rules)
        sym_bits = max(1, math.ceil(math.log2(max(2, vocab))))
        rule_bits = 0
        for r_idx in range(len(cur_rules)):
            r_sym_bits = max(1, math.ceil(math.log2(max(2, base + r_idx))))
            rule_bits += 2 * r_sym_bits
        header = 16 + _elias_gamma_bits(len(cur_rules) + 1) + _elias_gamma_bits(len(cur_seq) + 1)
        return header + rule_bits + len(cur_seq) * sym_bits

    best_bits = _encoded_bits(rules, seq)
    best_rules: list[tuple[int, int]] = []
    best_seq: list[int] = seq.copy()

    for _ in range(max_rules):
        if len(seq) < 4:
            break
        # Count non-overlapping digrams
        counts: Counter[tuple[int, int]] = Counter()
        i = 0
        limit = len(seq) - 1
        while i < limit:
            pair = (seq[i], seq[i + 1])
            counts[pair] += 1
            if i + 2 <= limit and seq[i + 1] == pair[0] and seq[i + 2] == pair[1]:
                i += 2
            else:
                i += 1
        if not counts:
            break
        top_pair, top_count = counts.most_common(1)[0]
        if top_count < 3:
            break
        new_sym = base + len(rules)
        new_seq: list[int] = []
        i = 0
        slen = len(seq)
        a, b = top_pair
        while i < slen:
            if i + 1 < slen and seq[i] == a and seq[i + 1] == b:
                new_seq.append(new_sym)
                i += 2
            else:
                new_seq.append(seq[i])
                i += 1
        rules.append(top_pair)
        seq = new_seq
        cand_bits = _encoded_bits(rules, seq)
        if cand_bits < best_bits:
            best_bits = cand_bits
            best_rules = rules.copy()
            best_seq = seq.copy()

    # Verify exact lossless round-trip expansion of best grammar
    memo: dict[int, list[int]] = {}

    def _expand(sym: int) -> list[int]:
        if sym < base:
            return [sym]
        if sym not in memo:
            left, right = best_rules[sym - base]
            memo[sym] = _expand(left) + _expand(right)
        return memo[sym]

    reconstructed: list[int] = []
    for sym in best_seq:
        reconstructed.extend(_expand(sym))
    verified = tuple(reconstructed) == digits
    if not verified:
        raise RuntimeError("Re-Pair grammar round-trip verification failed")

    return {
        "bits": int(best_bits),
        "ratio": float(best_bits / max(raw_capacity_bits, 1.0)),
        "rule_count": len(best_rules),
        "final_length": len(best_seq),
        "verified": verified,
    }


def delta_chunk_mdl(
    digits: tuple[int, ...],
    base: int = 2,
    max_width: int | None = None,
) -> dict[str, Any]:
    """Round-trip-verified piecewise fixed-width modular delta MDL compressor.

    Greedily discovers runs of w-digit base-b chunks whose modular integer
    difference ``(v[j] - v[j-1]) mod b^w`` is constant across >= 3 chunks and
    achieves positive prefix-free bit savings. Unmasks normal concatenation
    decoys (e.g. Champernowne C_b) while remaining >= 1.0 on random streams.
    """
    n = len(digits)
    if n == 0:
        return {"bits": 0, "ratio": 0.0, "segment_count": 0, "verified": True}

    raw_capacity_bits = n * math.log2(base)
    bits_per_digit = math.log2(base)
    if max_width is None:
        max_width = max(2, min(24, int(math.floor(24.0 / bits_per_digit))))

    # Precompute base powers for exact O(w) integer chunk reads
    pow_b = [base**w for w in range(max_width + 1)]
    chunk_bits_table = [max(1, math.ceil(w * bits_per_digit)) for w in range(max_width + 1)]

    def _read_int(p: int, w: int) -> int:
        val = 0
        for d in digits[p : p + w]:
            val = val * base + d
        return val

    segments: list[tuple[Any, ...]] = []
    raw_buf: list[int] = []

    def _flush_raw() -> None:
        if raw_buf:
            segments.append(("raw", tuple(raw_buf)))
            raw_buf.clear()

    pos = 0
    while pos < n:
        best: tuple[float, int, int, int, int] | None = None
        w_lim = min(max_width, (n - pos) // 3)
        for w in range(2, w_lim + 1):
            mod = pow_b[w]
            v0 = _read_int(pos, w)
            v1 = _read_int(pos + w, w)
            delta = (v1 - v0) % mod
            cnt = 2
            prev = v1
            p2 = pos + 2 * w
            while p2 + w <= n:
                vn = _read_int(p2, w)
                if (vn - prev) % mod == delta:
                    cnt += 1
                    prev = vn
                    p2 += w
                else:
                    break
            if cnt < 3:
                continue
            covered_bits = cnt * w * bits_per_digit
            # Prefix-free segment cost: tag(2) + w(5) + start + delta + elias_gamma(cnt)
            cost_bits = 2 + 5 + 2 * chunk_bits_table[w] + _elias_gamma_bits(cnt)
            savings = covered_bits - cost_bits
            if savings > 0.0:
                if best is None or savings > best[0]:
                    best = (savings, w, cnt, v0, delta)
        if best is not None:
            _flush_raw()
            _, w, cnt, v0, delta = best
            segments.append(("const_delta", w, v0, delta, cnt))
            pos += cnt * w
        else:
            raw_buf.append(digits[pos])
            pos += 1
    _flush_raw()

    # Exact prefix-free bit accounting + lossless decode verification
    total_bits = 16 + _elias_gamma_bits(len(segments) + 1)
    sym_bits_raw = max(1, math.ceil(bits_per_digit))
    decoded: list[int] = []
    for seg in segments:
        if seg[0] == "raw":
            rb: tuple[int, ...] = seg[1]
            total_bits += 2 + _elias_gamma_bits(len(rb)) + len(rb) * sym_bits_raw
            decoded.extend(rb)
        else:
            _, w, v0, delta, cnt = seg
            mod = pow_b[w]
            total_bits += 2 + 5 + 2 * chunk_bits_table[w] + _elias_gamma_bits(cnt)
            cur = v0
            for _ in range(cnt):
                tmp = cur
                chunk = [0] * w
                for idx in range(w - 1, -1, -1):
                    chunk[idx] = tmp % base
                    tmp //= base
                decoded.extend(chunk)
                cur = (cur + delta) % mod

    verified = tuple(decoded) == digits
    if not verified:
        raise RuntimeError("Delta-chunk MDL round-trip verification failed")

    return {
        "bits": int(total_bits),
        "ratio": float(total_bits / max(raw_capacity_bits, 1.0)),
        "segment_count": len(segments),
        "verified": verified,
    }


def multi_compressor_bounds(digits: tuple[int, ...], base: int = 2) -> dict[str, Any]:
    """Compute round-trip-verified lossless upper bounds across five codecs."""
    n = len(digits)
    if n == 0:
        return {
            "zlib_ratio": 0.0,
            "bz2_ratio": 0.0,
            "lzma_ratio": 0.0,
            "repair_ratio": 0.0,
            "delta_mdl_ratio": 0.0,
            "min_ratio": 0.0,
            "clamped_min_ratio": 0.0,
            "best_compressor": "empty",
            "repair_details": {},
            "delta_mdl_details": {},
        }

    raw_capacity_bits = n * math.log2(base)
    packed = pack_digits_to_bytes(digits, base)

    z_bytes = zlib.compress(packed, level=9)
    if zlib.decompress(z_bytes) != packed:
        raise RuntimeError("zlib round-trip verification failed")
    b_bytes = bz2.compress(packed, compresslevel=9)
    if bz2.decompress(b_bytes) != packed:
        raise RuntimeError("bz2 round-trip verification failed")
    l_bytes = lzma.compress(packed)
    if lzma.decompress(l_bytes) != packed:
        raise RuntimeError("lzma round-trip verification failed")

    repair = repair_grammar_mdl(digits, base=base)
    delta = delta_chunk_mdl(digits, base=base)

    ratios = {
        "zlib": float((len(z_bytes) * 8) / raw_capacity_bits),
        "bz2": float((len(b_bytes) * 8) / raw_capacity_bits),
        "lzma": float((len(l_bytes) * 8) / raw_capacity_bits),
        "repair_grammar": float(repair["ratio"]),
        "delta_mdl": float(delta["ratio"]),
    }
    best_name = min(ratios, key=lambda k: ratios[k])
    min_ratio = ratios[best_name]

    return {
        "zlib_ratio": ratios["zlib"],
        "bz2_ratio": ratios["bz2"],
        "lzma_ratio": ratios["lzma"],
        "repair_ratio": ratios["repair_grammar"],
        "delta_mdl_ratio": ratios["delta_mdl"],
        "min_ratio": float(min_ratio),
        "clamped_min_ratio": float(min(1.0, min_ratio)),
        "best_compressor": best_name,
        "repair_details": repair,
        "delta_mdl_details": delta,
    }
