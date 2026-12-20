"""Anonymous read of pinned model artifacts. No container or remote code execution."""

import hashlib
import json
import os
import shutil
from pathlib import Path
from urllib.request import Request, urlopen

W = Path(os.environ["W"])
MODEL = W / "qwen"
SHA = "d1bddea4486018cfd84bc5914f301c1df5d27fd2d7738bf8da143db1aa590ee2"
BOOK_SHA = "2d3c3ab548c653944310f37f536443ec85d0a0ad855fcae217a0c9efdce2d611"
BASE = "https://registry-1.docker.io/v2/ai/qwen3/"


def registry(action):
    auth = "https://auth.docker.io/token?service=registry.docker.io&scope=repository:ai/qwen3:pull"
    with urlopen(auth, timeout=60) as reply:
        token = json.load(reply)["token"]
    request = Request(
        BASE + action, headers={"Accept": "application/vnd.oci.image.manifest.v1+json"}
    )
    request.add_unredirected_header("Authorization", "Bearer " + token)
    return urlopen(request, timeout=120)


def check(p, sha, size):
    if not p.is_file() or (size is not None and p.stat().st_size != size):
        return False
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == sha


def ensure(path, sha, opener, size=None):
    if not check(path, sha, size):
        if path.exists():
            raise ValueError(f"Existing file failed verification: {path}")
        tmp = path.with_suffix(path.suffix + ".part")
        with opener() as src, tmp.open("wb") as out:
            shutil.copyfileobj(src, out, length=4 << 20)
        if not check(tmp, sha, size):
            raise ValueError(f"Bad download: {path.name}")
        tmp.replace(path)
    print("verified", path.name, path.stat().st_size, flush=True)


def main():
    MODEL.mkdir(parents=True, exist_ok=True)
    p = MODEL / "oci.json"
    ensure(p, SHA, lambda: registry("manifests/sha256:" + SHA))
    for layer in json.loads(p.read_bytes())["layers"]:
        path = MODEL / layer["annotations"]["org.cncf.model.filepath"]
        if path.parent != MODEL:
            raise ValueError("Invalid path")
        algo, sha = layer["digest"].split(":")
        if algo != "sha256":
            raise ValueError(algo)
        ensure(
            path, sha, lambda sha=sha: registry("blobs/sha256:" + sha), layer["size"]
        )
    ensure(
        Path(os.environ.get("BOOKS04", W.parent / "gutenberg.zip")),
        BOOK_SHA,
        lambda: urlopen(
            "https://raw.githubusercontent.com/nltk/nltk_data/5f09e470fe339e1a119dd174ca284129a3c7a5bb/packages/corpora/gutenberg.zip",
            timeout=60,
        ),
    )


if __name__ == "__main__":
    main()
