"""LiveRUA: Towards Real-Time, Physically Interactive Robot-Use Agents.

Asynchronous Three-Loop Framework combining:
  - Streaming Monitor (Execution-Grounded Monitor): execution-aware
    streaming VLM with native Silence / Speak / Preempt control primitives.
  - Frozen RUA Planner (Turn-Based RUA Planner): plug-and-play turn-based RUA
    (e.g., Fast-RUA-9B-SFT, Fast-RUA-27B-RL) running over a non-blocking,
    safely preemptible execution harness.
"""
from liverua.events import DynamicEventManager, DynamicEventSpec, EventLogEntry
from liverua.interruptible import InterruptMetrics, install_interruptible_arm
from liverua.observer import (
    EXEC_AWARE_SYSTEM_PROMPT,
    NAIVE_JOYAI_SYSTEM_PROMPT,
    LiveObserver,
    ObserverDecision,
    StreamingEarlyPreemptObserver,
)
from liverua.planner_proxy import (
    DecodePreemptSignal,
    DecodeProxyMetrics,
    InterruptiblePlannerProxy,
)

__version__ = "0.2.5"

__all__ = [
    "DecodePreemptSignal",
    "DecodeProxyMetrics",
    "DynamicEventManager",
    "DynamicEventSpec",
    "EXEC_AWARE_SYSTEM_PROMPT",
    "EventLogEntry",
    "InterruptMetrics",
    "InterruptiblePlannerProxy",
    "LiveObserver",
    "NAIVE_JOYAI_SYSTEM_PROMPT",
    "ObserverDecision",
    "StreamingEarlyPreemptObserver",
    "__version__",
    "install_interruptible_arm",
]
