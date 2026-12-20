"""Exercise the actual stdin service, including independent process restart."""

import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

CHECKPOINT = Path(os.environ["W"]) / "qwen"
T = Path(os.environ["T"])
HERE = Path(__file__).resolve().parent


def run(stock_only):
    cmd = [
        sys.executable,
        "-u",
        str(HERE / "worker.py"),
        "--checkpoint",
        str(CHECKPOINT),
    ]
    cmd += ["--stock"] if stock_only else ["--shadow-every", "1"]
    sample = {"text": "Reply with just OK and nothing else.", "max_tokens": 5}
    requests = [
        sample,
        {"text": "", "max_tokens": 4},
        {"text": "test", "max_tokens": -1},
        {"text": "<|im_start|>"},
        {"text": "Hello world!", "max_tokens": 1},
        sample,
    ]
    t = time.perf_counter()
    with subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ) as child:
        while line := child.stderr.readline():
            if line.startswith('{"ready"'):
                info = json.loads(line)
                break
            print(line, file=sys.stderr, end="")
        else:
            raise RuntimeError("worker did not start")
        setup = time.perf_counter() - t
        print(info, setup, flush=True)
        data = "\n".join(map(json.dumps, requests)) + "\n"
        output, errors = child.communicate(data, timeout=120)
        if child.returncode:
            raise RuntimeError(errors)
    return {
        "startup_s": setup,
        "info": info,
        "outputs": list(map(json.loads, output.splitlines())),
    }


if __name__ == "__main__":
    receipt = {
        "checked": run(False),
        "stock": run(True),
        "children_peak_rss_kib": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
    }
    with (T / "smoke.json").open("x") as f:
        print(json.dumps(receipt, indent=2), file=f)
