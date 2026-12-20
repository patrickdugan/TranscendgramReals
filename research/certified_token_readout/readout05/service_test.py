"""Measure the real JSON-lines worker, including both sides of the pipe."""

import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

from summarize import HERE, read


def rss(pid):
    with open(f"/proc/{pid}/status") as f:
        return next(int(line.split()[1]) for line in f if line.startswith("VmRSS:"))


def run(root):
    cases = json.loads((HERE / "cases.json").read_bytes())[:12]
    refs = {
        r["case"]: r["ids"] for r in read(root / "stock.jsonl") if r["arm"] == "stock"
    }
    args = [
        sys.executable,
        "-u",
        str(HERE / "worker.py"),
        "--checkpoint",
        str(Path(os.environ["W"]) / "qwen"),
    ]
    t = time.perf_counter_ns()
    with subprocess.Popen(
        args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    ) as child:
        try:
            while line := child.stderr.readline():
                if line.startswith(b'{"ready"'):
                    info = json.loads(line)
                    break
            else:
                raise RuntimeError("startup failed")
            setup = time.perf_counter_ns() - t
            if not info["accelerated"]:
                raise RuntimeError(info["reason"])
            result = {
                "startup_ns": setup,
                "ready_rss_kib": rss(child.pid),
                "requests": [],
            }
            for k, order in enumerate([range(12), reversed(range(12))]):
                for i in order:
                    p = cases[i]
                    t = time.perf_counter_ns()
                    data = (
                        json.dumps(
                            {"text": p["user"], "max_tokens": p["limit"]}
                        ).encode()
                        + b"\n"
                    )
                    child.stdin.write(data)
                    child.stdin.flush()
                    response = json.loads(child.stdout.readline())
                    elapsed = time.perf_counter_ns() - t
                    record = {
                        "round": k,
                        "case": i,
                        "client_ns": elapsed,
                        "rss_kib": rss(child.pid),
                        "response": response,
                    }
                    result["requests"].append(record)
                    print(
                        k,
                        i,
                        elapsed / 1e9,
                        record["rss_kib"],
                        response.get("ids") == refs[i],
                        flush=True,
                    )
            child.stdin.close()
            if child.wait(timeout=30):
                raise RuntimeError("worker exit")
        finally:
            if child.poll() is None:
                child.kill()
        result["rss_peak_kib"] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        with (root / "service.json").open("x") as f:
            print(json.dumps(result, indent=2), file=f)


if __name__ == "__main__":
    run(Path(os.environ["T"]))
