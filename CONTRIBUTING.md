# Contributing to LiveRUA

We welcome contributions to LiveRUA — including new simulator adapters, dynamic perturbation benchmarks, real-robot adapters, and streaming monitor recipes!

## Development Setup

```bash
pip install -e ".[dev]"
ruff check src tests
pytest
```

## Guidelines

1. **Non-destructive harness design**: Prefer wrapping upstream simulators and robot SDKs cleanly rather than forking or patching them in-place.
2. **Reproducibility first**: Every dynamic event (object shift, continuous drift, human barge-in) must be deterministically seeded and logged with full telemetry (`*_rt_metrics.json`).
3. **Honest benchmarking**: Report true latency, false preemption rate (FPR), and failure modes alongside task success rate (SR).
4. **Tests & linting**: Ensure `ruff check` and `pytest` pass cleanly before opening a pull request.
