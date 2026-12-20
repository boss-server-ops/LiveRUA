# LIBERO-Live, Verifiable Goal-Switch & RoboDojo Evaluation Protocol

## 1. LIBERO-Live Closed-Loop Benchmark

All scenarios inject deterministic, per-episode seeded perturbations **without modifying upstream LIBERO XML/BDDL files or official `init_states`** across all 40 tasks (`Spatial`, `Object`, `Goal`, `Long-10`; 32 training tasks `t0..t7` and 8 strictly held-out tasks `t8..t9`):

| Scenario | Perturbation / Interaction | Primary Metrics |
| :--- | :--- | :--- |
| **`static`** | None (clean LIBERO execution) | SR (zero degradation vs turn-based), FPR, Spurious Speaks |
| **`sudden_shift`** | Discrete +12 cm XY displacement of target object at step 35 | SR, Preempt Recall, FPR, Interruption Latency (s) |
| **`moving_target`** | Continuous 20 Hz slow-drift diagnostic (`0.045–0.08 m/s`, `start_step=10`, `mean_reversal_s=12s`) | SR, Preempt Recall, FPR |
| **`human_bargein`** | Live actionable verbal stop/abort at step 35 | Preempt Recall, FPR, SR, Interruption Latency (s) |
| **`human_distractor`** | Live casual encouragement (`"Looks good, keep going!"`) at step 35 | Distractor Speak Precision (`1.0` ideal), FPR (`0.0%` ideal), SR |
| **`goal_switch`** | Mid-execution verbal redirection to a different object in the scene | **3D-Verified Goal-Switch SR (`GS-SR`)**, Old-Task Abort Rate, Recall, FPR |

### Objective 3D Goal-Switch Verification
Instead of LLM-as-a-judge, `DynamicEventManager.check_goal_switch()` inspects final MuJoCo 3D coordinates (`qpos` / `body_xpos`) of the newly requested object `alt_obj` and destination `alt_dst`, verifying `xy_dist <= 0.14 m` and `-0.04 m <= dz <= 0.16 m`.

---

## 2. Controlled Baselines & Harness Scope

The paper evaluates seven controlled configurations wrapping the exact same unmodified Frozen RUA Planner (`Fast-RUA-9B-SFT` or `Fast-RUA-27B-RL`):

1. **`Turn-Based`** (`mode=none`, in `src/liverua`): Unmodified turn-based RUA with no monitor.
2. **`Naive JoyAI` / `Zero-Shot JoyAI`** (`mode=naive_joyai`, in `src/liverua`): Zero-shot `JoyAI-VL-Interaction` without LoRA or `[EXEC_STATE]` telemetry.
3. **`Decoupled VCD`** (*paper evaluation baseline*): Combines ASR intent routing with a train-calibrated frame-difference visual change detector (`0.0%` visual shift recall on both LIBERO-Live and RoboDojo because active arm ego-motion overwhelms pixel-difference thresholds; max training F1 = `0.104`).
4. **`Binary-Stop`** (`mode=binary_stop`, in `src/liverua`): Strips full-duplex conversation and semantic `<guidance>` from our trained LoRA monitor, emitting only a bare 1-token STOP signal (`2.5%*` 27B goal-switch SR, `7.7%` chat FPR).
5. **`Binary-Stop+Fwd`** (`mode=binary_stop_fwd`, in `src/liverua`): Uses our trained LoRA binary-stop detector while keeping `[HUMAN]` text input and forwarding the raw human transcript to the Frozen RUA Planner (`5.0%` on 9B, `37.5%` on 27B, `50.0% ± 10.2%` on 27B 3-seed unseen; still causes `8.9%–9.0%` per-tick casual-chat FPR with zero replies).
6. **`LiveRUA (Ours)`** (`mode=exec_aware`, trained LoRA, in `src/liverua`): Full execution-grounded three-way Streaming Monitor + soft-settle harness + Frozen RUA Planner (`17.5%` 9B / `55.0%` 27B / `66.7% ± 15.6%` 27B 3-seed unseen goal-switch; `45.0%` 9B / `62.5%` 27B target shift; `0.0%` FPR across `5,153` steps).
7. **`Oracle+Sem (Upper Bound)`** (*paper fair upper bound*; `mode=oracle` in `src/liverua` implements simulator-truth timing): Uses simulator ground truth at `0.0%` FPR paired with a structured semantic replanning prompt, providing a clean monotonic upper bound (`22.5%` on 9B, `62.5%` on 27B, `69.6% ± 5.3%` on 27B 3-seed unseen).

> **Code-Scope Transparency**: `src/liverua` directly implements all 8 `--observer-mode` choices (`none`, `naive_joyai`, `exec_aware`, `binary_stop`, `binary_stop_fwd`, `decoupled_vcd`, `oracle`, `oracle_sem`), multi-rate `--hz` / `--hz-choices` collection (`collector.py`), and the RoboDojo `12 cm` physical shift evaluator (`benches/robodojo/eval_shift.py`). Closed-loop LIBERO execution depends on the upstream `rua_harness` package.

---

## 3. Zero-Shot Cross-Simulator & Cross-Embodiment Evaluation (RoboDojo)

We evaluate cross-simulator (MuJoCo → ray-traced Isaac Sim 5.1) and cross-embodiment (single-arm Panda → dual-arm ARX X5) generalization with **zero target-domain training** across three tracks:

1. **Offline Video-Stream Replay (`liverua.benches.robodojo.eval_stream`)**: Evaluates the Streaming Monitor across all `42` recorded ray-traced dual-arm ARX X5 head-camera tasks (`378` streams, with synthetic nominal `[EXEC_STATE]` progress telemetry): `100.0%` (`42/42`) verbal stop recall, `100.0%` (`42/42`) chat reply, `0.73%` static FPR, `76.1 ms` median (`p50`) latency.
2. **Closed-Loop Isaac Sim 5.1 Execution (`liverua.benches.robodojo.live_hook`)**: Wraps `RuaHarness`'s `RobotHost.act()` and `dispatch()` over `XPolicyLab` WebSockets across all `42` dual-arm ARX X5 tasks (`168` episodes at `2 Hz`, `RT_TRIGGER_STEP=12`): `0.70%` overall FPR (`24/3,427`, a `16.1×` reduction vs `11.3%` at `5 Hz`), `11.9%` static SR (vs `9.5%` Turn-Based), and `100.0%` (`40/40`) stop recall (`0.0`-sim-step interruption latency) & chat reply on all episodes reaching the step-12 trigger (`95.2%` = `40/42` overall).
3. **Closed-Loop `12 cm` Physical Target Shift (Paper Evaluation, `N=12` Dual-Arm Pickup Layouts, Zero Speech)**: Translates the rigid target by `12 cm` mid-reach. Both `Zero-Shot JoyAI` and `Decoupled VCD` miss every shift (`0.0%` recall, `58.3%` SR), whereas `LiveRUA` detects **`12/12` (`100.0%`) shifts zero-shot at `0.00%` FPR (`153.5 ms`)**, preserving `75.0%` SR while cutting episode steps by `14%` (`87.9 → 75.9`) and planner turns by `12%` (`13.8 → 12.2`).
