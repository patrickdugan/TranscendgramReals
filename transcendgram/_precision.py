"""Context manager synchronizing mpmath.mp and mpmath.iv arbitrary precision."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import mpmath


@contextmanager
def work_mp_and_iv_dps(dps: int) -> Iterator[None]:
    """Temporarily set both mpmath.mp.dps and mpmath.iv.dps and restore on exit."""
    old_mp = mpmath.mp.dps
    old_iv = mpmath.iv.dps
    mpmath.mp.dps = dps
    mpmath.iv.dps = dps
    try:
        yield
    finally:
        mpmath.mp.dps = old_mp
        mpmath.iv.dps = old_iv
