# LiveRUA Architecture: Asynchronous Three-Loop Robot-Use Agents

## Why Decouple Instead of Feeding Streaming Video Into a Single Model?

A natural alternative is to feed continuous 2–10 Hz camera frames directly into a turn-based code-generation RUA (such as `Fast-RUA`) or jointly fine-tune a unified single VLM for both streaming monitoring and multi-turn action code generation. Both hit structural conflicts confirmed empirically on our 186-clip (`1,220`-turn) + `64` 24K action-retention benchmark:

1. **Opposite Memory Horizons & KV-Cache Explosion**: A turn-based RUA keeps an accumulating multi-turn program history (8K–25K tokens of Python code, 3D perception logs, and multi-view images) so persistent variables (`bowl = robot.measure(...)`) remain consistent across steps. Streaming multi-hertz video bloats that KV cache and collapses planning speed, whereas truncating old turns erases active variables.
2. **Capacity–Latency–Syntax Conflict in Unified Single Models**: Jointly fine-tuning a single 7B–9B model (`Omni-RUA-7B`, full Ep 2) achieves strong offline monitoring (`98.61%` acc, `0.9651` Macro-F1, `137.4 ms`) but caps Python AST validity at `39.1%` (and collapses to `37.5%` static / `0.0%` switch completion across `132` closed-loop runs without replanning data). Scaling to `Unified-RUA-27B` recovers `100.0%` AST validity across all `64` runs, but incurs a `2.4×` latency tax (`332.4 ms`) and `1.16%` FPR (`13/1,126`).
3. **Conflicting Output Objectives & Blocking Primitives**: Post-trained planners emit multi-line executable code on every turn, and a single `robot.goto(...)` blocks until the trajectory finishes. A decoupled live monitor instead runs at `87.8 ms` median latency (fastest of all 11 evaluated models) to emit 1-token `</silence>` on routine frames, answer casual remarks without pausing, and emit a preemption token first on disturbances—with **zero planner degradation**.
4. **Sim-to-Real Visual Generalization**: Retraining a code-based planner on simulated streaming video risks overfitting to simulator textures. Keeping a **Frozen Vision Tower + Frozen Multi-Modal Projector** on top of a real-world pre-trained streaming VLM (`JoyAI-VL-Interaction`) preserves cross-simulator and real-world visual semantics while adapting only `0.99%` of LLM parameters via LoRA (unfreezing ViT inflates zero-shot RoboDojo static FPR by `5.4×`, from `0.73%` to `3.95%`). An offline native 16 kHz audio branch (`Omni-RUA-7B-Audio-S2`) reaches `98.11%` accuracy and `77.7%` stop recall (`0.9512` Macro-F1, `0.18%` FPR, `145.9 ms` p50, zero external ASR).

---

## Three-Loop Runtime Contract

LiveRUA decouples continuous execution into three concurrent loops:

### Loop 1 — Non-Blocking Interruptible Control Harness (`20–30 Hz`, `liverua.interruptible`)
- Wraps the low-level servo loop non-destructively (`install_interruptible_arm` in simulation; `ArmInterruptibleController` on physical 6-DoF hardware).
- On the first preemption trigger (`T_stop = T_poll + T_trigger + T_settle`):
  1. Immediately clears remaining queued waypoints.
  2. Executes a **gripper-locked velocity-damped soft-settle hold** (5 control steps / `~200 ms`, raising post-halt physical stability from `0.0%` to `85.7%` on target shifts and `78.1%` on goal switches within `2.6 mm` drift; on physical 6-DoF hardware, `156.8–229 ms` preemption triggers initiate `~200 ms` soft-settle braking with `60/60 = 100%` zero-drop / zero-spill safety across Chess and Coffee Scooping).
  3. Captures a fresh workspace camera observation and raises `CallFailed("Preempted", msg)` inside the host, cleanly unwinding stale remaining statements in the current Python cell while preserving persistent kernel variables.

### Loop 2 — Frozen-Vision LoRA Telemetry Monitor (`2–4 Hz`, `liverua.observer`)
- **Input at every tick** (default `2 Hz`, or `1/2/4 Hz` with multi-rate frequency-aware training):
  - `<t seconds>` + RGB frame (`W = 8` rolling window, prefix-cached in vLLM)
  - `[EXEC_STATE] op=goto progress=45% step=10/22 tcp=(x,y,z) holding=True|False` (conditioning on telemetry helps distinguish self-motion from external disturbances; removing `[EXEC_STATE]` drops 5-seed held-out target-shift recall by `37.5` percentage points, `87.5% → 50.0%`, $p=6.1\times 10^{-5}$)
  - Optional `[HUMAN] <live utterance>`
- **Native Three-Way Output** (`qwen3_vl_nothink`, zero `<think>` overhead, `87.8 ms` offline p50 latency):
  - `</silence>` — 1-token silent monitoring during normal reaching, lifting, carrying, and placing (`0/7,911 = 0.0%` FPR across all 680 combined 9B+27B LIBERO-Live episodes).
  - `</response> <reply>` — Full-duplex verbal reply without interrupting active arm motion.
  - `</response> <ack> </delegation> [PREEMPT:object_moved|human_redirect|hazard|slip] <guidance>` — Immediate first-token preemption over SSE (`StreamingEarlyPreemptObserver`) + structured semantic steering for the planner.

### Loop 3 — Frozen RUA Planner (`Fast-RUA-9B-SFT`, `Fast-RUA-27B-RL`, etc.)
- Zero retraining and zero modifications to upstream planner weights.
- Wakes up sparsely only at normal turn boundaries or preemption events, receiving concise `[PREEMPTED]` semantic guidance + a fresh camera image to re-localize shifted objects or pivot to a new human-requested goal.

---

## Code-Scope Notes

- **Optional Standalone Mid-Decode Utility (`src/liverua/planner_proxy.py`)**: `InterruptiblePlannerProxy` is an optional, standalone, unit-tested OpenAI-compatible HTTP proxy utility; it is **not** active inside any reported LIBERO-Live, RoboDojo, or real-robot benchmark loop (which invoke the frozen planner directly at turn boundaries).
- **Hardware-Agnostic Real-Robot Adapter (`src/liverua/real_robot/arm_adapter.py`)**: Provides the non-blocking asynchronous 6-DoF control + monitor adaptation layer (`ArmInterruptibleController` + `RobotHardwareInterface`, plus optional `PiperHardwareInterface`), intentionally decoupled from lab-specific task scripts.
