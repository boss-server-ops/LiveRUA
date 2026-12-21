"""Statistical and offline evaluation helpers for LiveRUA benchmarks.

Implements:
- Exact two-sided binomial McNemar test for paired episode comparisons.
- Multi-seed mean and population standard-deviation aggregation.
- Three-class offline streaming monitor metrics (silent / speak / preempt).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import comb, sqrt


def mcnemar_exact(n10: int, n01: int) -> float:
    """Return the exact two-sided McNemar p-value for paired discordant counts.

    Args:
        n10: Number of paired trials where method A succeeded and method B failed.
        n01: Number of paired trials where method A failed and method B succeeded.
    """
    if n10 < 0 or n01 < 0:
        raise ValueError("Discordant counts n10 and n01 must be non-negative.")
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    tail = sum(comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


@dataclass(frozen=True)
class MultiSeedSummary:
    """Summary statistics across independent random seeds."""

    mean: float
    std: float
    n_seeds: int


def summarize_multiseed(per_seed_values: Sequence[float]) -> MultiSeedSummary:
    """Compute mean and population standard deviation across seed-level metrics."""
    if not per_seed_values:
        raise ValueError("per_seed_values must be non-empty.")
    n = len(per_seed_values)
    mean = sum(per_seed_values) / n
    var = sum((x - mean) ** 2 for x in per_seed_values) / n
    return MultiSeedSummary(mean=mean, std=sqrt(var), n_seeds=n)


@dataclass(frozen=True)
class MonitorEvalReport:
    """Three-class offline streaming monitor evaluation report."""

    accuracy: float
    macro_f1: float
    silent_f1: float
    speak_f1: float
    preempt_precision: float
    preempt_recall: float
    preempt_f1: float
    false_positives: int
    negative_turns: int
    fpr: float


def _prf1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return prec, rec, f1


def evaluate_tristate_monitor(
    y_true: Sequence[str],
    y_pred: Sequence[str],
) -> MonitorEvalReport:
    """Evaluate three-way monitor predictions over {'silent', 'speak', 'preempt'}.

    FPR is defined as false ``preempt`` emissions over all non-preempt turns
    (``silent`` + ``speak``), matching the LiveRUA offline evaluation protocol.
    """
    if len(y_true) != len(y_pred) or len(y_true) == 0:
        raise ValueError("y_true and y_pred must have the same non-zero length.")

    valid = {"silent", "speak", "preempt"}
    for label in (*y_true, *y_pred):
        if label not in valid:
            raise ValueError(f"Unknown label {label!r}; expected one of {sorted(valid)}.")

    total = len(y_true)
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)

    f1s: dict[str, float] = {}
    preempt_prec = 0.0
    preempt_rec = 0.0
    for cls in ("silent", "speak", "preempt"):
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p == cls)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != cls and p == cls)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p != cls)
        prec, rec, f1 = _prf1(tp, fp, fn)
        f1s[cls] = f1
        if cls == "preempt":
            preempt_prec = prec
            preempt_rec = rec

    neg_turns = sum(1 for t in y_true if t != "preempt")
    false_pos = sum(1 for t, p in zip(y_true, y_pred) if t != "preempt" and p == "preempt")
    fpr = false_pos / neg_turns if neg_turns > 0 else 0.0

    return MonitorEvalReport(
        accuracy=correct / total,
        macro_f1=(f1s["silent"] + f1s["speak"] + f1s["preempt"]) / 3.0,
        silent_f1=f1s["silent"],
        speak_f1=f1s["speak"],
        preempt_precision=preempt_prec,
        preempt_recall=preempt_rec,
        preempt_f1=f1s["preempt"],
        false_positives=false_pos,
        negative_turns=neg_turns,
        fpr=fpr,
    )
