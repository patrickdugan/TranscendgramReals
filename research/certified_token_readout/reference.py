"""Independent integer-oracle bridge for validated, finite binary32 fixtures."""

import ctypes as c
import os
from pathlib import Path

import numpy as np

# Use one shared object for both native head types inside the 03 decoder.
library = "tiles.so" if os.environ.get("TGR_TILES") == "1" else "readout.so"
lib = c.CDLL(str(Path(os.environ["T"]) / library))
P = c.c_void_p
lib.oracle.argtypes = [c.c_int] * 3 + [P] * 5
lib.oracle.restype = None


def exact(w, x, q, ab):
    w, x, ab = [np.ascontiguousarray(v, "f") for v in (w, x, ab)]
    v, d = w.shape
    n = len(x)
    if not (
        0 < v <= 100000 and 0 < d <= 512 and x.shape == (n, d) and ab.shape == (n, 2)
    ):
        raise ValueError("shape")
    args = [w, x, ab]
    if q is not None:
        q = np.ascontiguousarray(q, "f")
        if q.shape != (n, v):
            raise ValueError("prior shape")
        args.append(q)
    elif np.any(ab[:, 1]):
        raise ValueError("missing prior")
    if not all(np.isfinite(a).all() for a in args):
        raise ValueError("nonfinite")
    out = np.empty(n, "i")
    lib.oracle(
        v,
        d,
        n,
        w.ctypes.data,
        x.ctypes.data,
        None if q is None else q.ctypes.data,
        ab.ctypes.data,
        out.ctypes.data,
    )
    return out
