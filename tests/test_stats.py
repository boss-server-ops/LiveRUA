"""Unit tests for statistical and offline monitor evaluation helpers."""

from __future__ import annotations

import math

import pytest

from liverua.benches.libero.stats import (
    evaluate_tristate_monitor,
    mcnemar_exact,
    summarize_multiseed,
)


def test_mcnemar_exact_paper_cases() -> None:
    # 27B 3-seed Target Shift: LiveRUA vs Open-Loop (n10=30, n01=7)
    assert math.isclose(mcnemar_exact(30, 7), 0.0001910764, rel_tol=1e-4)
    # 9B 5-seed Telemetry ablation: w8_soft vs noexec recall (n10=15, n01=0)
    assert math.isclose(mcnemar_exact(15, 0), 6.1035e-5, rel_tol=1e-4)
    # 9B 5-seed Braking: Hard-Stop vs Soft-Settle Goal Switch (n10=5, n01=3)
    assert math.isclose(mcnemar_exact(5, 3), 0.7265625, rel_tol=1e-6)
    # Tied case
    assert mcnemar_exact(0, 0) == 1.0


def test_mcnemar_exact_rejects_negative() -> None:
    with pytest.raises(ValueError):
        mcnemar_exact(-1, 2)


def test_summarize_multiseed() -> None:
    summary = summarize_multiseed([55.0, 60.0, 52.5])
    assert summary.n_seeds == 3
    assert math.isclose(summary.mean, 55.8333333, rel_tol=1e-5)
    assert math.isclose(summary.std, 3.1180478, rel_tol=1e-5)


def test_evaluate_tristate_monitor() -> None:
    y_true = ["silent"] * 8 + ["speak", "speak", "preempt", "preempt"]
    y_pred = ["silent"] * 7 + ["preempt", "speak", "speak", "preempt", "silent"]
    rep = evaluate_tristate_monitor(y_true, y_pred)
    assert math.isclose(rep.accuracy, 10 / 12, rel_tol=1e-6)
    assert rep.speak_f1 == 1.0
    assert rep.false_positives == 1
    assert rep.negative_turns == 10
    assert math.isclose(rep.fpr, 0.10, rel_tol=1e-6)
    assert math.isclose(rep.preempt_precision, 0.5, rel_tol=1e-6)
    assert math.isclose(rep.preempt_recall, 0.5, rel_tol=1e-6)
