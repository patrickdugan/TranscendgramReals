# ATG-JEPA-POST-01: Step-1 Causal Proxy Qualification Bundle

Reproducible Step-1 qualification audit and host preflight for **ATG-JEPA-POST-01**, reusing and independently re-scoring the pinned `BPD-ROT-JEPA-01` receipts (`MoralityLabAI/BPD@69e82f8b1de4ae4ab8c06fb5fe85e724c51cc5be`). See [PROTOCOL.md](PROTOCOL.md) and [REPORT.md](REPORT.md).

## Outcome
- **Step-1 Decision:** `STOP_STEP1_CAUSAL_PROXY_FAILED` (`4/4` pinned EvalMath `--report --strict` contrasts exit `2` / `BLOCKED`; `wrong_clock` beats both aligned predictors at unseen `k = 3`; `-27.1 pp` same-bit clean corruption).
- **Hardware Preflight:** `NO_LOCAL_RTX3050_PRESENT` (RTX 5080 Laptop GPU untouched, CPU-only PyTorch `2.15.0+cpu`, zero GPU allocations).
- **Step 2 Post-Training:** Not executed; Prime v0.12 Muon unchanged.

## Reproduction Commands (CPU-Only)

```sh
# 1. Unit tests (4/4 pass)
python -m unittest research/ATG-JEPA-POST-01/test_qualify_step1.py -v

# 2. Re-run Step-1 qualification + EvalMath strict preflight against a local BPD@69e82f8b checkout
python research/ATG-JEPA-POST-01/qualify_step1.py \
  --bpd-rot-dir /path/to/BPD/research/bpd_foundations/rot_jepa01 \
  --out runs/atg_jepa_post_01_step1
```

No model weights, protected receipts, or secrets are stored in this repository.
