"""Runtime helpers for executing HVM4 / HVM1-dup programs and native C exact baselines.

Designed for TGR-HVM-OMEGA-01: parses exact HVM4 stats (interactions, heap nodes,
internal runtime, collapsed normal-form outputs) and supports clean temporary file
execution without writing build artifacts inside the git working tree.
"""

from __future__ import annotations

import os
import pathlib
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass

UPSTREAM_PINS = {
    "HVM4": {
        "repo": "https://github.com/HigherOrderCO/HVM4",
        "commit": "6defdfc7dae2a3cca5dd6e74ed0612385b5646a8",
    },
    "HVM1_dup_labels": {
        "repo": "https://github.com/HigherOrderCO/HVM1",
        "branch": "dup_labels",
        "commit": "31b1c78024f57fb90bff7625fb2e81b7c226ea08",
    },
    "Interaction_Calculus": {
        "repo": "https://github.com/VictorTaelin/Interaction-Calculus",
        "commit": "e9f0185682ba8b41205691efd4f58491dc405a53",
    },
}

_ITRS_RE = re.compile(r"^- Itrs:\s+(\d+)\s+interactions$", re.M)
_HEAP_RE = re.compile(r"^- Heap:\s+(\d+)\s+nodes$", re.M)
_TIME_RE = re.compile(r"^- Time:\s+([0-9.]+)\s+seconds$", re.M)
_PERF_RE = re.compile(r"^- Perf:\s+([0-9.]+)\s+M interactions/s$", re.M)
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_COLLAPSE_LINE_RE = re.compile(r"^(.*?)\s+#(\d+)$")

_HVM1_STATS_RE = re.compile(
    r"\[TIME:\s*([0-9.]+)s\s*\|\s*COST:\s*(\d+)\s*\|\s*RPS:\s*([0-9.]+)([a-zA-Z]*)\]"
)


@dataclass(frozen=True)
class Hvm4Run:
    terms: tuple[str, ...]
    term_itrs: tuple[int, ...]
    interactions: int
    heap_nodes: int
    hvm_time_s: float
    wall_time_s: float
    perf_mips: float
    raw_stdout: str


@dataclass(frozen=True)
class Hvm1Run:
    output: str
    rewrites: int
    hvm_time_s: float
    wall_time_s: float


def find_hvm4(explicit: str | None = None) -> pathlib.Path | None:
    candidates: list[pathlib.Path] = []
    if explicit:
        candidates.append(pathlib.Path(explicit))
    env_bin = os.environ.get("TGR_HVM4_BIN")
    if env_bin:
        candidates.append(pathlib.Path(env_bin))
    for name in ("hvm4", "hvm4.exe", "hvm"):
        found = shutil.which(name)
        if found:
            candidates.append(pathlib.Path(found))
    for p in candidates:
        if p.is_file():
            return p.resolve()
    return None


def find_hvm1(explicit: str | None = None) -> pathlib.Path | None:
    candidates: list[pathlib.Path] = []
    if explicit:
        candidates.append(pathlib.Path(explicit))
    env_bin = os.environ.get("TGR_HVM1_BIN")
    if env_bin:
        candidates.append(pathlib.Path(env_bin))
    for name in ("hvm1", "hvm1.exe"):
        found = shutil.which(name)
        if found:
            candidates.append(pathlib.Path(found))
    for p in candidates:
        if p.is_file():
            return p.resolve()
    return None


def run_hvm4(
    source: str,
    hvm4_bin: pathlib.Path,
    *,
    collapse: bool = True,
    collapse_limit: int | None = None,
    timeout_s: float = 120.0,
) -> Hvm4Run:
    """Execute an HVM4 source string and parse outputs + exact interaction stats."""
    with tempfile.TemporaryDirectory(prefix="tgr_hvm4_") as tmp:
        src_path = pathlib.Path(tmp) / "prog.hvm"
        src_path.write_text(source, encoding="utf-8", newline="\n")
        cmd = [str(hvm4_bin), str(src_path), "-s"]
        if collapse:
            cmd.append("-C" if collapse_limit is None else f"-C{collapse_limit}")
        t0 = time.perf_counter()
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            check=False,
        )
        wall = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"HVM4 failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    stdout = _ANSI_RE.sub("", proc.stdout)
    m_itrs = _ITRS_RE.search(stdout)
    m_heap = _HEAP_RE.search(stdout)
    m_time = _TIME_RE.search(stdout)
    m_perf = _PERF_RE.search(stdout)
    if not (m_itrs and m_heap and m_time):
        raise RuntimeError(f"Could not parse HVM4 stats from output:\n{stdout}")

    terms: list[str] = []
    term_itrs: list[int] = []
    for line in stdout.splitlines():
        s = line.strip()
        if not s or s.startswith("- "):
            continue
        if collapse:
            mc = _COLLAPSE_LINE_RE.match(s)
            if mc:
                terms.append(mc.group(1).strip())
                term_itrs.append(int(mc.group(2)))
            else:
                terms.append(s)
                term_itrs.append(int(m_itrs.group(1)))
        else:
            terms.append(s)
            term_itrs.append(int(m_itrs.group(1)))

    return Hvm4Run(
        terms=tuple(terms),
        term_itrs=tuple(term_itrs),
        interactions=int(m_itrs.group(1)),
        heap_nodes=int(m_heap.group(1)),
        hvm_time_s=float(m_time.group(1)),
        wall_time_s=wall,
        perf_mips=float(m_perf.group(1)) if m_perf else 0.0,
        raw_stdout=stdout,
    )


def run_hvm1(
    source: str,
    hvm1_bin: pathlib.Path,
    *,
    expr: str = "Main",
    threads: int = 1,
    timeout_s: float = 120.0,
) -> Hvm1Run:
    """Execute an HVM1 dup_labels source string and parse rewrite cost."""
    with tempfile.TemporaryDirectory(prefix="tgr_hvm1_") as tmp:
        src_path = pathlib.Path(tmp) / "prog.hvm"
        src_path.write_text(source, encoding="utf-8", newline="\n")
        cmd = [str(hvm1_bin), "run", "-f", str(src_path), "-c", "true", "-t", str(threads), expr]
        t0 = time.perf_counter()
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            check=False,
        )
        wall = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"HVM1 failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    combined = proc.stdout + "\n" + proc.stderr
    m = _HVM1_STATS_RE.search(combined)
    if not m:
        raise RuntimeError(f"Could not parse HVM1 stats:\n{combined}")
    out_lines = [
        ln.strip()
        for ln in proc.stdout.splitlines()
        if ln.strip() and not ln.strip().startswith("[TIME:")
    ]
    return Hvm1Run(
        output="\n".join(out_lines),
        rewrites=int(m.group(2)),
        hvm_time_s=float(m.group(1)),
        wall_time_s=wall,
    )


def compile_c_program(c_source: str, out_exe: pathlib.Path) -> pathlib.Path | None:
    """Compile a small self-contained C11 benchmark with clang/gcc/MSVC cl (-O2)."""
    out_exe.parent.mkdir(parents=True, exist_ok=True)
    src_path = out_exe.with_suffix(".c")
    src_path.write_text(c_source, encoding="utf-8", newline="\n")

    for cc in ("clang", "gcc"):
        cc_path = shutil.which(cc)
        if cc_path:
            proc = subprocess.run(
                [cc_path, "-O2", "-std=c11", str(src_path), "-o", str(out_exe)],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode == 0 and out_exe.is_file():
                return out_exe

    if os.name == "nt":
        vcvars_candidates = [
            pathlib.Path(
                r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
            ),
            pathlib.Path(
                r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
            ),
            pathlib.Path(
                r"C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat"
            ),
            pathlib.Path(
                r"C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat"
            ),
        ]
        for vcvars in vcvars_candidates:
            if vcvars.is_file():
                obj_path = out_exe.with_suffix(".obj")
                cmdline = (
                    f'call "{vcvars}" >nul && cl /nologo /O2 /std:c11 /utf-8 '
                    f'/Fe:"{out_exe}" "{src_path}" /Fo:"{obj_path}"'
                )
                proc = subprocess.run(
                    cmdline,
                    shell=True,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if proc.returncode == 0 and out_exe.is_file():
                    return out_exe
    return None


def compile_rust_program(rs_source: str, out_exe: pathlib.Path) -> pathlib.Path | None:
    """Compile a self-contained single-file Rust benchmark with rustc -C opt-level=3."""
    out_exe.parent.mkdir(parents=True, exist_ok=True)
    src_path = out_exe.with_suffix(".rs")
    src_path.write_text(rs_source, encoding="utf-8", newline="\n")

    rustc = shutil.which("rustc")
    if not rustc:
        home_rustc = pathlib.Path.home() / ".cargo" / "bin" / ("rustc.exe" if os.name == "nt" else "rustc")
        if home_rustc.is_file():
            rustc = str(home_rustc)
    if not rustc:
        return None

    # On Windows prefer the MSVC toolchain when installed so linking uses VS BuildTools cleanly
    cmd_variants: list[list[str]] = []
    if os.name == "nt":
        cmd_variants.append([rustc, "+stable-x86_64-pc-windows-msvc", "-C", "opt-level=3", str(src_path), "-o", str(out_exe)])
    cmd_variants.append([rustc, "-C", "opt-level=3", str(src_path), "-o", str(out_exe)])

    for cmd in cmd_variants:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode == 0 and out_exe.is_file():
            return out_exe
    return None
