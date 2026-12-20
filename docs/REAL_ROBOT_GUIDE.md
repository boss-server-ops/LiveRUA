# Adapting LiveRUA to Physical 6-DoF Manipulators

> **Scope**: This repository provides the clean, hardware-agnostic 6-DoF adaptation layer (`src/liverua/real_robot/arm_adapter.py`) and vLLM monitor launch script (`configs/serve_joyai_real_robot.sh`) so you can connect any 6-DoF manipulator SDK to LiveRUA without lab-specific task scripts or proprietary hardware drivers.

---

## 1. Hardware & Software Stack

- **Robot**: Any 6-DoF tabletop manipulator + parallel gripper exposing joint/TCP pose commands at `20–100 Hz` via your vendor SDK.
- **Cameras**:
  - **1× Fixed third-person RGB-D camera** (e.g., RealSense D435i / Orbbec) facing the tabletop — feeds the Streaming Monitor (`LiveObserver` / `StreamingEarlyPreemptObserver` @ `2 Hz`) and the Frozen RUA Planner (`SAM3` + 3D depth unprojection).
  - **1× Wrist-mounted RGB-D camera** (optional, improves precision grasping for the planner).
- **Audio Full-Duplex (Optional)**: Streaming ASR (e.g., `Qwen3-ASR-1.7B` or Whisper → `ctrl.push_human_utterance()`) + non-blocking TTS (`tts_callback`).
- **Compute**: Single RTX 4090 / 5090 workstation serving `JoyAI-VL-Interaction + LiveRUA-JoyAI-VL-8B-LoRA` (~18 GB VRAM) via [`configs/serve_joyai_real_robot.sh`](../configs/serve_joyai_real_robot.sh), with the Frozen RUA Planner (`Fast-RUA-27B-RL` FP8) running locally or on a LAN GPU.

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
2. **Gripper-Locked Soft Hold**: On preemption, `ArmInterruptibleController` holds the current TCP pose with `speed_scale=0.15` while preserving the active gripper state so carried objects are never dropped mid-air.
3. **Streaming SSE Triggering**: Pair `StreamingEarlyPreemptObserver` with an `on_early_preempt` callback to initiate soft-settle deceleration during token streaming. Use `strict_tag_only=True` to trigger strictly on native `</delegation>` / `[PREEMPT:` control tags, or `strict_tag_only=False` to enable optional negated-safe early lexical-prefix triggering (`~156.8 ms`, `132 ms` TTFT on response-first checkpoints).

---

## 4. Verified Zero-Shot Real-Robot Summary (Zero Real Training Frames)

Running the exact same LIBERO-trained LoRA monitor (`0.99%` trainable parameters) zero-shot on a physical 6-DoF tabletop manipulator behind a 30 Hz Kalman-smoothed safety guardrail:

- **Zero-Motion Shadow Check**: `0/10` (`0.0%`) static FPR (`50.0 ms` p50), `2/2` bilingual EN+ZH full-duplex chat (`0` FP), and live `[PREEMPT:human_redirect]` handoff.
- **4 Closed-Loop Trials (`0/158 = 0.00%` clean FPR)**:
  - **Trial 1 (`static`)**: Clean pick-and-place (`grip_med = 37.8 mm`), `0/40` FPR (`142.1 ms` p50).
  - **Trial 2 (`chat`)**: Mid-motion Chinese remark answered in `288 ms` with zero pause, `0/38` FPR.
  - **Trial 3 (`switch`)**: Mid-execution redirection (`1.16 s` `Fast-RUA-27B-RL` replan), `0/36` FPR.
  - **Trial 4 (`preempt + chat`)**: Mid-air preemption (`1.15 s` replan) + mid-carry Chinese reply (`286 ms`) without stopping, `0/44` FPR.
- **SSE First-Token Mid-Carry Stop (Scripted Trial)**: `156.8 ms` first-token preemption trigger (`132 ms` TTFT) initiating gripper-locked soft-settle hold (`0/43` FPR), followed by `1.69 s` replanning to return the held piece safely and execute the new move. Total clean ticks across all 6-DoF evaluations: **`0/211 (0.00%)`**.


## Built-in PiPER 6-DoF Adapter (`PiperHardwareInterface`)

For 6-DoF PiPER arms over SocketCAN (`can0`), install `piper_sdk` and instantiate `PiperHardwareInterface` directly:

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
