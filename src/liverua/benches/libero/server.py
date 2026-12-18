"""Interruptible LIBERO simulator server subclassing Fast-RUA's Libero Server.

Reads runtime configuration from environment variables:
  - ``RT_EVENT_SPEC_JSON``    : JSON dict for :class:`liverua.events.DynamicEventSpec`
  - ``RT_OBSERVER_SPEC_JSON`` : JSON dict for :class:`liverua.observer.LiveObserver`
  - ``RT_MONITOR_INTERVAL``   : int control steps between observer polls (default 10 = 2 Hz)
  - ``RT_METRICS_PATH``       : path to dump episode JSON telemetry on close
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

from rua_harness.benches.armserver import main as serve_main  # noqa: F401
from rua_harness.benches.armserver import prepare  # noqa: F401
from rua_harness.benches.libero.server import Server as BaseLiberoServer

from liverua.events import DynamicEventManager, DynamicEventSpec
from liverua.interruptible import InterruptMetrics, install_interruptible_arm
from liverua.observer import LiveObserver


class InterruptibleLiberoServer(BaseLiberoServer):
    def __init__(self) -> None:
        super().__init__()
        self.event_mgr: DynamicEventManager | None = None
        self.observer: LiveObserver | None = None
        self.rt_metrics: InterruptMetrics | None = None
        self.metrics_path: Path | None = None

    def open(
        self,
        task: str,
        seed: int,
        size: int = 512,
        embodiment: str | None = None,
        profile=None,
        camera_config=None,
        camera_view=None,
        camera_seed=None,
    ) -> dict:
        out = super().open(
            task=task,
            seed=seed,
            size=size,
            embodiment=embodiment,
            profile=profile,
            camera_config=camera_config,
            camera_view=camera_view,
            camera_seed=camera_seed,
        )
        ev_raw = os.environ.get("RT_EVENT_SPEC_JSON", "{}")
        obs_raw = os.environ.get("RT_OBSERVER_SPEC_JSON", '{"mode": "none"}')
        interval = int(os.environ.get("RT_MONITOR_INTERVAL", "10"))
        mpath = os.environ.get("RT_METRICS_PATH", "")
        self.metrics_path = Path(mpath) if mpath else None

        ev_dict = json.loads(ev_raw) if ev_raw.strip() else {}
        ev_dict.setdefault("seed", int(seed))
        spec = DynamicEventSpec(
            **{k: v for k, v in ev_dict.items() if k in DynamicEventSpec.__dataclass_fields__}
        )

        obs_dict = json.loads(obs_raw) if obs_raw.strip() else {"mode": "none"}
        obs_dict.setdefault("task_text", str(out.get("facts", {}).get("instruction", "")))
        self.observer = LiveObserver(**obs_dict)
        self.event_mgr = DynamicEventManager(self.sim, spec)
        self.rt_metrics = install_interruptible_arm(
            self.robot,
            event_mgr=self.event_mgr,
            observer=self.observer,
            monitor_interval=interval,
        )
        return out

    def _dump_metrics(self) -> None:
        if self.metrics_path is None:
            return
        payload: dict[str, Any] = {
            "sim_status": self.sim.status() if self.sim is not None else {},
            "event_summary": self.event_mgr.summary() if self.event_mgr is not None else {},
            "interrupt_metrics": self.rt_metrics.to_dict() if self.rt_metrics is not None else {},
        }
        self.metrics_path.parent.mkdir(parents=True, exist_ok=True)
        self.metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def op_close(self) -> dict:
        try:
            self._dump_metrics()
        except Exception as exc:
            print(f"[liverua.libero.server] warning dumping metrics: {exc}", file=sys.stderr)
        return super().op_close()


if __name__ == "__main__":
    serve_main(sys.argv[1:], InterruptibleLiberoServer())
