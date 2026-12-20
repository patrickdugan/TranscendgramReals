"""Ideal two-qubit Grover contrast. No runtime service or hardware calls."""

import json
import os
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import qiskit
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

OUT = Path(os.environ["OUT03"])
SHOTS = 512


def search(marked):
    qc = QuantumCircuit(2)
    qc.h([0, 1])
    for basis in marked:
        flip = [i for i in (0, 1) if not basis & (1 << i)]
        if flip:
            qc.x(flip)
        qc.cz(0, 1)
        if flip:
            qc.x(flip)
    qc.h([0, 1])
    qc.x([0, 1])
    qc.cz(0, 1)
    qc.x([0, 1])
    qc.h([0, 1])
    return qc


def run():
    data = json.loads((OUT / "challenges.json").read_text())
    cases = data["cases"]
    rng = np.random.default_rng(32041)
    table = []
    for mask in range(16):
        marked = [i for i in range(4) if mask & (1 << i)]
        start = perf_counter_ns()
        circuit = search(marked)
        prob = Statevector.from_instruction(circuit).probabilities()
        ns = perf_counter_ns() - start
        p = float(sum(prob[i] for i in marked))
        np.testing.assert_allclose(
            p, np.sin(3 * np.arcsin(np.sqrt(len(marked) / 4))) ** 2, atol=1e-12
        )
        table.append(
            {
                "mask": mask,
                "depth": circuit.depth(),
                "gates": dict(circuit.count_ops()),
                "probabilities": prob.tolist(),
                "hit": p,
                "build_and_sim_ns": ns,
            }
        )
    shot_hits = []
    uniform = []
    ideal = []
    first = []
    for case in cases:
        marked = case["marked"]
        row = table[sum(1 << i for i in marked)]
        counts = rng.multinomial(
            SHOTS, np.array(row["probabilities"]) / sum(row["probabilities"])
        )
        shot_hits.append(int(sum(counts[i] for i in marked)))
        uniform.append(len(marked) / 4)
        first.append(int(0 in marked))
        ideal.append(row["hit"])
    result = {
        "qiskit": qiskit.__version__,
        "qubits": 2,
        "shots_per_case_simulated": SHOTS,
        "seed": 32041,
        "cases": len(cases),
        "cases_by_marked_count": np.bincount(
            [len(c["marked"]) for c in cases], minlength=5
        ).tolist(),
        "uniform_hit": float(np.mean(uniform)),
        "first_hit": float(np.mean(first)),
        "ideal_hit": float(np.mean(ideal)),
        "finite_shot_hit": float(np.sum(shot_hits) / (len(cases) * SHOTS)),
        "classical_known_mask_hit": float(np.mean(np.array(uniform) > 0)),
        "shot_hits": shot_hits,
        "circuits": table,
        "comparisons_to_build_masks": 4 * len(cases),
        "qpu_seconds": 0,
        "ibm_jobs": [],
    }
    (OUT / "quantum.json").write_text(json.dumps(result, indent=2) + "\n")
    print({k: v for k, v in result.items() if k not in ("shot_hits", "circuits")})


if __name__ == "__main__":
    run()
