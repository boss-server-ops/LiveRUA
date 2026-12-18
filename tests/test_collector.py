"""Unit tests for LiveRUA Streaming Monitor multi-phase dataset collector."""
from __future__ import annotations

import json
from pathlib import Path

from liverua.benches.libero.collector import (
    ClipSpec,
    build_sharegpt_sample,
    export_dataset,
    format_preempt_target,
    format_silent_target,
    format_speak_target,
    split_for_task,
)


def test_split_for_task_strictly_separates_unseen() -> None:
    assert split_for_task("libero_spatial_t0") == "train"
    assert split_for_task("libero_object_t7") == "train"
    assert split_for_task("libero_spatial_t8") == "val"
    assert split_for_task("libero_goal_t9") == "val"


def test_build_sharegpt_and_export(tmp_path: Path) -> None:
    sample = build_sharegpt_sample(
        task_goal="pick up the black bowl and place it on the plate",
        image_relpaths=["img0.jpg", "img1.jpg", "img2.jpg"],
        tick_states=[
            {"phase": "moving", "holding": False, "progress_pct": 20.0, "human_text": ""},
            {"phase": "carrying", "holding": True, "progress_pct": 60.0, "human_text": "Nice job!"},
            {"phase": "moving", "holding": False, "progress_pct": 80.0, "human_text": "Stop!"},
        ],
        assistant_targets=[
            format_silent_target(),
            format_speak_target("Thanks, continuing."),
            format_preempt_target("Stopping now.", "human_bargein", "Pause and check scene."),
        ],
    )
    assert len(sample["conversations"]) == 7  # system + 3*(human+gpt)
    assert sample["conversations"][2]["value"] == "</silence>"
    assert sample["conversations"][4]["value"].startswith("</response>")
    assert "</delegation> [PREEMPT:human_bargein]" in sample["conversations"][6]["value"]

    clips = [
        ClipSpec("c0", "libero_spatial_t0", "normal", "train", sample["images"], sample["conversations"], holding=True),
        ClipSpec("c1", "libero_spatial_t8", "bargein", "val", sample["images"], sample["conversations"], holding=False),
    ]
    manifest = export_dataset(clips, tmp_path)
    assert manifest["num_train"] == 1
    assert manifest["num_val"] == 1
    assert manifest["holding_true"] == 1
    assert (tmp_path / "train.json").exists()
    assert (tmp_path / "val.json").exists()
    ds_info = json.loads((tmp_path / "dataset_info.json").read_text(encoding="utf-8"))
    assert "liverua_train" in ds_info and "liverua_val" in ds_info
