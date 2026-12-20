"""No device access. Evaluate fixed QTP-04 circuits and controls on new panels."""

import csv
import json
import os
from pathlib import Path

import fixture as f
import numpy as np
from qtp03 import analyze
from qtp03 import panels as old
from qtp04 import panels, train

R = Path(os.environ["RESULTS"])
FITS = panels.HERE / "results/fits.jsonl"
SEED = 611093
NAMES = ("phase", "sine", "local")


def freeze():
    history = [p for *_, prefixes in f.load().values() for p in prefixes]
    for archive in [old, panels]:
        history.extend(p for *_, prefixes in archive.load().values() for p in prefixes)
    used = {p[:8] for p in history}
    seen = {f.state(p) for p in history}
    base = [p[:7] for *_, prefixes in panels.load().values() for p in prefixes[::2]]
    assert len(base) == len({p[:6] for p in base}) == 1536
    rng = np.random.default_rng(SEED)
    rng.shuffle(base)
    rows = []
    for i, root in enumerate(base):
        choices = [root + c for c in f.ALPHABET if root + c not in used]
        assert len(choices) == 2
        for p in choices:
            for j in rng.permutation(16):
                s = p + f.ALPHABET[j // 4] + f.ALPHABET[j % 4]
                state = f.state(s)
                if state not in seen:
                    break
            else:
                raise RuntimeError("no unused continuation")
            seen.add(state)
            rows.append(
                [panels.PANELS[i // 512], s, *state, int(np.argmax(f.scores(state)))]
            )
    file = R / "phase_inputs.csv"
    with file.open("w", newline="") as stream:
        wr = csv.writer(stream, lineterminator="\n")
        wr.writerow(["panel", "prefix", "x", "y", "u", "v", "target"])
        wr.writerows(rows)
    return (
        np.array([r[2:-1] for r in rows]) / f.SCALE,
        np.array([r[-1] for r in rows]),
        f.digest(file),
    )


def run():
    x, y, digest = freeze()
    assert (
        f.digest(FITS)
        == "ab08716a97ba6e000ceb4cc3f47d97a4262653ce31aa13a6494f897fb716a9f1"
    )
    fits = train.load_fits(FITS)
    hits = np.zeros((32, 3, 512, 2, 3), bool)
    for i, s in enumerate(panels.SEEDS):
        w = train.weights(fits, s)
        for j, k in enumerate(NAMES):
            p = train.predict(k, w[k], x)
            hits[i, ..., j] = (p.argmax(axis=1) == y).reshape(3, 512, 2)
    boot = analyze.bootstrap(hits).mean(axis=1)
    acc = hits.mean((2, 3))
    result = {
        "panel_seed": SEED,
        "inputs": digest,
        "fits": f.digest(FITS),
        "heads": NAMES,
        "seeds": panels.SEEDS,
        "by_seed_panel_hits": hits.sum((2, 3)).tolist(),
        "accuracy": acc.mean((0, 1)).tolist(),
        "draws": analyze.DRAWS,
        "bootstrap_seed": analyze.BOOT_SEED,
    }
    for j in (1, 2):
        delta = acc[:, :, 0] - acc[:, :, j]
        ci = analyze.ci(boot[:, 0] - boot[:, j])
        result[NAMES[j]] = {
            "phase_delta": float(delta.mean()),
            "panels": delta.mean(0).tolist(),
            "crossed95": ci,
            "wins": int((delta.mean(1) > 0).sum()),
            "passes": bool(ci[0] > 0 and np.all(delta.mean(0) > 0)),
        }
    result["ideal_gate"] = all(result[k]["passes"] for k in NAMES[1:])
    (R / "phase.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["accuracy"], result["sine"], result["local"], result["ideal_gate"])


if __name__ == "__main__":
    run()
