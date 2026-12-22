# Adapting LiveRUA to Physical 6-DoF Manipulators

> **Scope**: This repository provides the clean, hardware-agnostic 6-DoF adaptation layer (`src/liverua/real_robot/arm_adapter.py`) and vLLM monitor launch script (`configs/serve_joyai_real_robot.sh`) so you can connect any 6-DoF manipulator SDK to LiveRUA without lab-specific task scripts or proprietary hardware drivers.

---

## 1. Hardware & Software Stack

- **Robot**: Any 6-DoF tabletop manipulator + parallel gripper exposing joint/TCP pose commands at `20–100 Hz` via your vendor SDK.
- **Cameras**:
  - **1× Fixed third-person RGB-D camera** (e.g., RealSense D435i / Orbbec) facing the tabletop — feeds the Streaming Monitor (`LiveObserver` / `StreamingEarlyPreemptObserver` @ `2 Hz`) and the Frozen RUA Planner (`SAM3` + 3D depth unprojection).
  - **1× Wrist-mounted RGB-D camera** (optional, improves precision grasping for the planner).
- **Audio Full-Duplex (Optional)**: Streaming ASR (e.g., `Qwen3-ASR-1.7B` or Whisper → `ctrl.push_human_utterance()`) + non-blocking TTS (`tts_callback`).
- **Compute**: Dual 32 GB GPUs (e.g., 2× RTX 5090) serving the BF16 Streaming Monitor (`23.6 GB` VRAM via [`configs/serve_joyai_real_robot.sh`](../configs/serve_joyai_real_robot.sh)) and the FP8 Frozen RUA Planner (`Fast-RUA-27B-RL`, `31.1 GB` VRAM via [`configs/serve_fastrua_27b_fp8.sh`](../configs/serve_fastrua_27b_fp8.sh)).

---

## 2. Launch the Streaming Monitor

Download the LIBERO-trained `0.99%` Frozen-ViT LoRA checkpoint from [Hugging Face](https://huggingface.co/heart666888/LiveRUA-JoyAI-VL-8B-LoRA) and start vLLM:

```bash
BASE_MODEL=/path/to/JoyAI-VL-Interaction \
LORA_DIR=/path/to/LiveRUA-JoyAI-VL-8B-LoRA \
bash configs/serve_joyai_real_robot.sh
```

---

## 3. Implement `RobotHardwareInterface` & Run `ArmInterruptibleController`

`liverua.real_robot.ArmInterruptibleController` (`src/liverua/real_robot/arm_adapter.py`) runs a **non-blocking background monitor thread** (`async_monitor=True` by default) decoupled from your `20–50 Hz` joint/TCP servo loop so ~100 ms VLM inference never stalls physical motion. Setting `async_monitor=False` switches to deterministic synchronous polling for unit tests or offline replay.

Implement the four methods of `RobotHardwareInterface` for your 6-DoF SDK:

```python
from liverua.observer import StreamingEarlyPreemptObserver
from liverua.real_robot import ArmInterruptibleController, RobotHardwareInterface, Waypoint


class My6DoFArmHardware(RobotHardwareInterface):
    def get_rgb_frame(self):
        return self.camera.read_rgb()  # HxWx3 uint8 RGB

    def get_tcp_pose(self):
        return self.sdk.read_tcp_xyz()  # (x, y, z) in meters

    def is_holding(self):
        return self.sdk.read_gripper_width_m() < 0.055 and self.gripper_closed

    def send_waypoint(self, wp: Waypoint) -> None:
        # Apply your robot's joint/workspace guardrails before streaming
        self.sdk.move_tcp(wp.xyz, wp.rpy, wp.grip, speed_scale=wp.speed_scale)


observer = StreamingEarlyPreemptObserver(
    mode="exec_aware",
    api_base="http://127.0.0.1:7060/v1",
    model="rtrua_lora_v25",
    task_text="Pick the mug and place it on the coaster",
)
ctrl = ArmInterruptibleController(
    hw=My6DoFArmHardware(),
    observer=observer,
    control_hz=20.0,
    monitor_hz=2.0,          # matched 2 Hz cadence
    tts_callback=speak_async,
    settle_hold_s=0.2,       # gripper-locked velocity-damped soft hold on preemption
    async_monitor=True,      # non-blocking background monitor thread
)

# From your ASR callback thread at any time during motion:
# ctrl.push_human_utterance("Wait, put it on the blue tray instead!")

result = ctrl.execute_trajectory(waypoints, op="goto")
if result.preempted:
    # Arm is already held safely at result.stopped_tcp with current grip preserved.
    # Pass result.guidance + a fresh camera frame to your Frozen RUA Planner to replan.
    ...
```

### Key Safety Guardrails Recommended for 6-DoF Arms
1. **Joint-Limit & Wrist Guardrails**: Clamp wrist pitch (`J5`) and workspace bounds inside `send_waypoint()` before issuing SDK commands.
2. **Gripper-Locked Soft Hold**: On preemption, `ArmInterruptibleController` holds the current TCP pose with `speed_scale=0.15` while preserving the active gripper state so carried objects are never dropped or spilled mid-air.
3. **Streaming SSE Triggering**: Pair `StreamingEarlyPreemptObserver` with an `on_early_preempt` callback to initiate soft-settle deceleration during token streaming. Use `strict_tag_only=True` to trigger strictly on native `</delegation>` / `[PREEMPT:` control tags, or `strict_tag_only=False` to enable optional negated-safe early lexical-prefix triggering (`132 ms` TTFT, `156.8 ms` soft-settle trigger on response-first checkpoints).

---

## 4. Verified Zero-Shot Real-Robot Evaluation (Zero Real Training Frames)

Running the exact same LIBERO-trained `0.99%` Frozen-ViT LoRA monitor zero-shot on a physical 6-DoF tabletop manipulator at `30 Hz` (full HD 1× real-time demo videos on [Release `v1.0-demos`](https://github.com/boss-server-ops/LiveRUA/releases/tag/v1.0-demos)):

### 90-Trial Zero-Shot Evaluation (`30` Trials / Task)
- **Tabletop Chess (voice stop + rollback)**: `30/30` interrupt success, `30/30` zero-drop soft-settle safety, `0/30` false stops.
- **Coffee Scooping (mid-pour redirect)**: `30/30` interrupt success, `30/30` zero-spill soft-settle safety, `0/30` false stops.
- **Block Sorting (shape→color rule switch)**: `30/30` redirect success, `0/30` false stops.
- **Overall**: **`90/90 (100%)`** interrupt/redirect reliability, **`60/60 (100%)`** soft-settle physical safety, **`0/90 (0%)`** false stops.

### Instrumented SSE Latency & Per-Tick FPR Traces
- **Tabletop Chess (6 instrumented trials, `0/211 = 0.00%` clean FPR)**:
  - Shadow check (`0/10` FPR, `50.0 ms`, `2/2` bilingual EN+ZH chat) + Trials 1–4 (`0/158` FPR, `286–288 ms` mid-carry ZH replies, `1.15–1.16 s` `Fast-RUA-27B-RL` replans).
  - First-Trigger Mid-Carry Stop: **`156.8 ms` preemption trigger (`132 ms` TTFT)** before `~200 ms` (`0.2 s`) soft-settle braking (`~6.5×` faster than full decoding, `0/43` FPR), followed by `1.69 s` rollback and replan.
- **Coffee Scooping (instrumented mid-pour redirect)**: **`229 ms` mid-pour preemption trigger** before `~200 ms` soft-settle braking with zero spilled beans and **`0/34 (0.00%)`** clean FPR.
- **Block Sorting (instrumented rule switch)**: Mid-execution shape→color switch and basket recovery completing **`6/6` grasps** at `0.00%` FPR.

---

## 5. Built-in SocketCAN 6-DoF Adapter (`PiperHardwareInterface`)

For SocketCAN (`can0`) 6-DoF arms supported by `piper_sdk`, instantiate `PiperHardwareInterface` directly:

```python
import numpy as np
from liverua.observer import StreamingEarlyPreemptObserver
from liverua.real_robot import ArmInterruptibleController, PiperHardwareInterface

hw = PiperHardwareInterface(can_name="can0", camera_fn=grab_rgb_frame, speed_ratio=30)
obs = StreamingEarlyPreemptObserver(
    mode="exec_aware",
    api_base="http://127.0.0.1:7060/v1",
    model="rtrua_lora_v25",
    strict_tag_only=False,  # set True for strict </delegation>-only triggering
)
ctrl = ArmInterruptibleController(hw=hw, observer=obs, control_hz=20.0, monitor_hz=2.0)
result = ctrl.execute_trajectory([np.array([0.28, 0.00, 0.22])], op="goto")
```
