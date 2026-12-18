# LiveRUA Architecture: Asynchronous Three-Loop Robot-Use Agents

## Why Not Feed Streaming Video Directly Into a Turn-Based RUA?

A natural baseline is to feed continuous 2–10 Hz camera frames directly into a turn-based code-generation RUA (such as `Fast-RUA`). This fails for four structural reasons:

1. **Opposite Memory Horizons & KV-Cache Explosion**: A turn-based RUA keeps an accumulating multi-turn program history (8K–25K tokens of Python code, 3D perception logs, and multi-view images) so persistent variables (`bowl = robot.measure(...)`) remain consistent across steps. Streaming multi-hertz video bloats that KV cache and collapses planning speed, whereas truncating old turns erases active variables.
2. **Conflicting Output Objectives**: Post-trained planners such as `Fast-RUA` are trained to emit multi-line executable code on every turn. A live monitor must instead emit 1-token `</silence>` on routine frames, answer casual remarks without pausing, and emit a preemption token first on disturbances.
3. **Decoding Blindness & Blocking Primitives**: A single `robot.goto(...)` blocks until the trajectory finishes, and while a single-threaded planner spends 1–2 seconds decoding a new code block, the robot is again blind to incoming frames and deaf to speech.
4. **Sim-to-Real Visual Generalization**: Retraining a code-based planner on simulated streaming video risks overfitting to simulator textures. Keeping a **Frozen Vision Tower + Frozen Multi-Modal Projector** on top of a real-world pre-trained streaming VLM (`JoyAI-VL-Interaction`) preserves cross-simulator and real-world visual semantics while adapting only 0.99% of LLM parameters via LoRA (unfreezing ViT inflates zero-shot RoboDojo static FPR by `5.4×`, from `0.73%` to `3.95%`).

---

## Three-Loop Runtime Contract

LiveRUA decouples continuous execution into three concurrent loops:

### Loop 1 — Non-Blocking Interruptible Control Loop (`20–50 Hz`, `liverua.interruptible`)
- Wraps the low-level servo loop non-destructively (`install_interruptible_arm` in simulation; `ArmInterruptibleController` on physical 6-DoF hardware).
- On `PREEMPT`:
  1. Immediately clears remaining queued waypoints.
  2. Executes a **gripper-locked velocity-damped soft-settle hold** (5 control steps in simulation, raising post-brake stability from `0.0%` to `85.7%` with `1.99 mm` drift, or velocity-damped pose hold on physical hardware to prevent dropped objects and controller lockups).
  3. Captures a fresh workspace camera observation and raises `CallFailed("Preempted", msg)` inside the host, cleanly unwinding stale remaining statements in the current Python cell while preserving persistent kernel variables.

### Loop 2 — Execution-Grounded Streaming Monitor (`2–4 Hz`, `liverua.observer`)
- **Input at every tick** (default `2 Hz`, or `1/2/4 Hz` with multi-rate frequency-aware training):
  - `<t seconds>` + RGB frame (`W = 8` rolling window, prefix-cached in vLLM)
  - `[EXEC_STATE] op=goto progress=45% step=10/22 tcp=(x,y,z) holding=True|False` (removing `[EXEC_STATE]` drops target-shift recall by `50.0` percentage points, `87.5% → 37.5%`)
  - Optional `[HUMAN] <live utterance>`
- **Native Three-Way Output** (`qwen3_vl_nothink`, zero `<think>` overhead, ~85–100 ms silent latency):
  - `</silence>` — 1-token silent monitoring during normal reaching, lifting, carrying, and placing.
  - `</response> <reply>` — Full-duplex verbal reply without interrupting active arm motion.
  - `</response> <ack> </delegation> [PREEMPT:object_moved|human_redirect|hazard|slip] <guidance>` — Immediate first-token preemption over SSE (`StreamingEarlyPreemptObserver`) + structured semantic steering for the planner.

### Loop 3 — Frozen RUA Planner (`Fast-RUA-9B-SFT`, `Fast-RUA-27B-RL`, etc.)
- Zero retraining and zero modifications to upstream planner weights.
- Wakes up sparsely only at normal turn boundaries or preemption events, receiving concise `[PREEMPTED]` semantic guidance + a fresh camera image to re-localize shifted objects or pivot to a new human-requested goal.

---

## Code-Scope Notes

- **Optional Mid-Decode Cancellation Proxy (`src/liverua/planner_proxy.py`)**: `InterruptiblePlannerProxy` is an optional, standalone, unit-tested OpenAI-compatible HTTP proxy that aborts in-flight planner decoding mid-stream (`< 1 ms` socket teardown) and re-prompts with updated guidance. It is provided as a reusable library component and is **not** active inside the reported LIBERO-Live, RoboDojo, or real-robot benchmark loops (which invoke the frozen planner directly at turn boundaries).
- **Hardware-Agnostic Real-Robot Adapter (`src/liverua/real_robot/arm_adapter.py`)**: Provides the non-blocking asynchronous 6-DoF control + monitor adaptation layer (`ArmInterruptibleController` + `RobotHardwareInterface`), intentionally decoupled from lab-specific task scripts or vendor robot drivers.
