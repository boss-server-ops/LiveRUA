"""Offline tests for the LIBERO-Live runner's feedback to the planner."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from liverua.benches.libero import runner


@pytest.mark.parametrize(
    ("sent", "planned", "settled", "percent"),
    [(1, 4, 0, 25), (2, 10, 2, 20), (3, 4, 5, 75)],
)
def test_preemption_reports_path_progress_without_settling(
    tmp_path, monkeypatch, sent, planned, settled, percent
):
    # Exercise the runner's host wrapper with a simulated Fast-RUA goto reply.
    result = {"preempted": True, "steps": sent + settled, "planned_steps": planned, "settled": settled}

    class Host:
        def _call(self, op, **kwargs):
            assert op == "goto"
            return {"result": result}

        def _goto(self, **kwargs):
            return self._call("goto", **kwargs)

    class Session:
        def __init__(self, info, **kwargs):
            pass

    episode = Mock()
    modules = {
        "rua_harness.benches": SimpleNamespace(session=Mock()),
        "rua_harness.benches.libero.host": SimpleNamespace(LiberoHost=Host),
        "rua_harness.benches.libero.session": SimpleNamespace(LiberoSession=Session),
        "rua_harness.kernel.host": SimpleNamespace(CallFailed=RuntimeError),
        "rua_harness.runtime.episode": SimpleNamespace(Episode=episode, Settings=Mock()),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(runner.os, "environ", {})
    args = ["--python", sys.executable, "--out", str(tmp_path), "--api-base", "unused", "--model", "offline"]
    monkeypatch.setattr(sys, "argv", ["liverua-libero", *args])
    runner.main()

    session = episode.call_args.args[0]
    host = session.host_class()
    host._look = Mock()
    host.log = Mock()
    with pytest.raises(RuntimeError) as error:
        host._goto()
    kind, message = error.value.args
    assert kind == "Preempted"
    assert f"{sent}/{planned} steps ({percent}%)" in message
    event = host.log.call_args.args[0]
    assert (event["kind"], event["sent"], event["planned"]) == ("preempted", sent, planned)
