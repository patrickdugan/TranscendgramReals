"""Request-local speculative candidates. There is no access to expected responses."""

import re
from collections import Counter
from itertools import groupby

EOS = frozenset((151643, 151645))


def suffix(history, limit):
    """The previous 04 most-recent longest suffix, with periodic overlap."""
    p = len(history) - 1
    period = best = 0
    for j in range(p - 1, -1, -1):
        if history[j] != history[p]:
            continue
        n = 1
        while n <= j and n < 12 and history[j - n] == history[p - n]:
            n += 1
        if n > best:
            best, period = n, p - j
        if best == 12:
            break
    return [history[p - period + i % period] for i in range(1, min(4, best, limit + 1))]


def lookup(history, limit):
    """First matching occurrence, longest n first. Two-token HF lookup policy."""
    for n in (2, 1):
        target = history[-n:]
        for i in range(len(history) - n):
            if history[i : i + n] == target:
                out = history[i + n : i + n + limit]
                return out[: next((i for i, t in enumerate(out) if t in EOS), len(out))]
    return []


def table(text):
    """Identify a repeated layout by arity alone. No privileged schema or header."""
    best = []
    for delimiter in ("\t", "|", ";", ","):
        lines = [
            [x.strip() for x in line.strip().strip("|").split(delimiter)]
            for line in text.splitlines()
        ]
        for width, group in groupby(lines, key=len):
            block = list(group)
            if (
                2 <= width <= 16
                and 3 <= len(block) <= 128
                and len(block) > len(best)
                and all(len(v) <= 96 for row in block for v in row)
            ):
                best = block
    return best


def occurrences(text, field):
    """Only match complete cells. Do not substitute a digit inside another word."""
    if field and any(c.isalnum() for c in field):
        for m in re.finditer(r"(?<!\w)" + re.escape(field) + r"(?!\w)", text):
            yield m.span()


def generalize(span, row):
    # Non-overlapping field cover. In ambiguous cases a longer match wins.
    choices = [
        (b - a, a, b, k)
        for k, value in enumerate(row)
        for a, b in occurrences(span, value)
    ]
    slots = []
    for _, a, b, k in sorted(choices, reverse=True):
        if not any(a < stop and b > start for start, stop, _ in slots):
            slots.append((a, b, k))
    return sorted(slots)


def apply(span, slots, row):
    start = 0
    out = []
    for a, b, k in slots:
        out.extend((span[start:a], row[k]))
        start = b
    return "".join(out) + span[start:]


class Transfer:
    """Learn a reusable field/literal span from committed text, then project it."""

    def __init__(self, text):
        self.rows = table(text)
        self.freq = Counter(value for row in self.rows for value in row)

    def spans(self, text):
        # A committed newline closes a row even before the next field is known.
        end = text.rfind("\n") + 1
        if end:
            start = text.rfind("\n", 0, end - 1) + 1
            line = text[start:end]
            for i, row in enumerate(self.rows[:-1]):
                slots = generalize(line, row)
                if slots and any(self.freq[row[k]] == 1 for _, _, k in slots):
                    yield end, i + 1, line, slots
        # For inline formats, the next occurrence of a column closes its cycle.
        # The new cycle can straddle BPE boundaries or begin mid-line.
        for i, (row, nxt) in enumerate(zip(self.rows, self.rows[1:])):
            for k, value in enumerate(row):
                if value == nxt[k] or not value or self.freq[value] != 1:
                    continue
                for a, b in occurrences(text, value):
                    for c, _ in occurrences(text, nxt[k]):
                        if c < b or c - a > 256 or len(text) - c > 256:
                            continue
                        chunk = text[a:c]
                        slots = generalize(chunk, row)
                        if slots and slots[0] == (0, len(value), k):
                            yield c, i + 1, chunk, slots

    def predict(self, answer, tok, limit):
        if not self.rows or not answer or not limit:
            return []
        text = tok.decode(
            answer, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        if "\ufffd" in text or len(text) > 4096:
            return []
        plans = []
        for boundary, index, span, slots in self.spans(text):
            if len(plans) >= 64:
                break
            if len(text) - boundary > 256:
                continue
            proposal = text[:boundary] + "".join(
                apply(span, slots, r) for r in self.rows[index : index + 4]
            )
            if len(proposal) <= len(text) or not proposal.startswith(text):
                continue
            plans.append(
                ((boundary, len(slots), sum(b - a for a, b, _ in slots)), proposal)
            )
        if not plans:
            return []
        # Reject inconsistent BPE seams. Stop before competing equally-supported
        # projections disagree. A rejected plan never writes the target cache.
        score = max(x[0] for x in plans)
        shared = None
        for future in sorted({p for s, p in plans if s == score}):
            ids = tok.encode(future, add_special_tokens=False)
            if ids[: len(answer)] != answer:
                continue
            suffix_ids = ids[len(answer) : len(answer) + limit]
            if any(t in EOS for t in suffix_ids):
                continue
            if shared is None:
                shared = suffix_ids
            else:
                count = 0
                for a, b in zip(shared, suffix_ids):
                    if a != b:
                        break
                    count += 1
                shared = shared[:count]
        return shared or []


def longest(history, limit):
    """Most recent longest 2..12 gram with up to 7 new tokens."""
    p = len(history) - 1
    best = period = 0
    for j in range(p - 1, -1, -1):
        if history[j] != history[p]:
            continue
        n = 1
        while n <= j and n < 12 and history[p - n] == history[j - n]:
            n += 1
        if n > best:
            best, period = n, p - j
        if best == 12:
            break
    if best < 2:
        return []
    return [history[p - period + i % period] for i in range(1, limit + 1)]
