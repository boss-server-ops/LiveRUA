# LIBERO-Live, Verifiable Goal-Switch & RoboDojo Evaluation Protocol

## 1. Unified vs. Decoupled Offline Monitoring & Raw-Audio Benchmark (`186` Clips / `1,220` Turns)

Before closed-loop evaluation, we benchmark zero-shot VLMs (up to 32B), jointly fine-tuned unified single models (`7B–27B`), raw 16 kHz audio (`Omni-RUA-7B-Audio-S2`, `6,418` train / `76` unseen-speaker `.wav`), and decoupled `LiveRUA (JoyAI-8B, 0.99% Frozen-ViT LoRA)` on `186` held-out streams (`1,220` turns) plus `64` held-out 24K planner runs (`<tool_call>` tag & Python AST validity):

- **Zero-shot VLMs fail regardless of scale**: `JoyAI-VL-Interaction` (`3.2%` stop recall), `Fast-RUA-27B-RL` (`41.5%` @ `336.5 ms`), `Qwen3-VL-32B-Instruct` (`46.8%` @ `246.7 ms` p50 / `2.48 s` p90).
- **Unified single-model conflict**: `Omni-RUA-7B` (Full, Frz. ViT Ep 2) reaches `98.61%` acc / `0.9651` Macro-F1 (`137.4 ms`) but caps Python AST at `39.1%` (and `37.5%` static / `0.0%` switch over `132` closed-loop runs); `Unified-RUA-27B` recovers `100.0%` AST but slows `2.4×` (`332.4 ms`) with `1.16%` FPR (`13/1,126`).
- **Decoupled `LiveRUA`**: Hits `71.3%` stop recall (`+68.1 pp`, `98.5%` prec), `0.9382` Macro-F1, `1.0000` Speak F1, `0.09% (1/1,126)` FPR, and **`87.8 ms`** median latency (fastest of all 11 models) with **zero planner degradation**.
- **Native 16 kHz Audio (`Omni-RUA-7B-Audio-S2`, offline)**: Achieves `98.11%` acc, `77.7%` stop recall, `0.9512` Macro-F1, `1.0000` Speak F1, `0.18%` FPR, and `145.9 ms` p50 directly from raw 16 kHz `.wav` + RGB with **zero external ASR** (hardware runs use ASR).

---

## 2. LIBERO-Live Closed-Loop Benchmark (`40` Tasks)

All scenarios inject deterministic, per-episode seeded perturbations **without modifying upstream LIBERO XML/BDDL files or official `init_states`** across all 40 tasks (`Spatial`, `Object`, `Goal`, `Long-10`; `32` training tasks `t0..t7` and `8` strictly held-out unseen tasks `t8..t9`):

| Scenario | Perturbation / Interaction | Primary Metrics |
| :--- | :--- | :--- |
| **`static`** | None (clean LIBERO execution) | SR (zero degradation vs open-loop), FPR, Spurious Speaks |
| **`sudden_shift`** | Discrete +12 cm XY displacement of target object at step 35 | SR, Preempt Recall, FPR, Interruption Latency (s) |
| **`moving_target`** | Continuous 20 Hz slow-drift diagnostic (`0.045–0.08 m/s`, `start_step=10`, `mean_reversal_s=12s`) | SR, Preempt Recall, FPR |
| **`human_bargein`** | Live actionable verbal stop/abort at step 35 | Preempt Recall, FPR, SR, Interruption Latency (s) |
| **`human_distractor`** | Live casual encouragement (`"Looks good, keep going!"`) at step 35 | Distractor Speak Precision (`1.0` ideal), FPR (`0.0%` ideal), SR |
| **`goal_switch`** | Mid-execution verbal redirection to a different object in the scene | **3D-Verified Goal-Switch SR (`GS-SR`)**, Old-Task Abort Rate, Recall, FPR |

### Objective 3D Goal-Switch Verification
Instead of LLM-as-a-judge, `DynamicEventManager.check_goal_switch()` inspects final MuJoCo 3D coordinates (`qpos` / `body_xpos`) of the newly requested object `alt_obj` and destination `alt_dst`, verifying `xy_dist <= 0.14 m` and `-0.04 m <= dz <= 0.16 m`.

---

## 3. Controlled Baselines & Harness Scope

The paper evaluates seven controlled configurations wrapping the exact same unmodified Frozen RUA Planner (`Fast-RUA-9B-SFT` 1-seed `N=40`, or `Fast-RUA-27B-RL` 3-seed `N=120`/cell on Static/Shift/Switch & 1-seed `N=40` / `879` steps on Stop/Chat):

1. **`Open-Loop`** (`mode=none`, in `src/liverua`): Unmodified turn-based RUA with no monitor (`35.0 ± 3.5%` 27B shift, `2.5 ± 0.0%*` switch).
2. **`Zero-Shot JoyAI`** (`mode=naive_joyai`, in `src/liverua`): Zero-shot `JoyAI-VL-Interaction` without LoRA or `[EXEC_STATE]` telemetry (`0.0%` shift recall).
3. **`Decoupled VCD`** (`mode=decoupled_vcd`, in `src/liverua`): Combines ASR intent routing with a train-calibrated frame-difference visual change detector (`0.0%` visual shift recall on both LIBERO-Live and RoboDojo because active arm ego-motion overwhelms pixel-difference thresholds; max training F1 = `0.104`).
4. **`Binary-Stop`** (`mode=binary_stop`, in `src/liverua`): Strips full-duplex conversation and semantic `<guidance>` from our trained LoRA monitor, emitting only a bare 1-token STOP signal (`0.0%` 9B goal-switch SR with `7.3%` chat FPR = `35/479` chat steps; `2.5%*` 27B goal-switch SR with `7.7%` chat FPR).
5. **`Binary-Stop+Fwd`** (`mode=binary_stop_fwd`, in `src/liverua`): Uses our trained LoRA binary-stop detector while keeping `[HUMAN]` text input and forwarding the raw human transcript to the Frozen RUA Planner (`5.0%` on 9B, `38.3 ± 3.1%` on 27B 3-seed, `50.0 ± 10.2%` on 27B 3-seed unseen; still causes `8.9%–9.0%` per-tick casual-chat FPR with zero replies).
6. **`LiveRUA (Ours)`** (`mode=exec_aware`, trained LoRA, in `src/liverua`): Full execution-grounded three-way Streaming Monitor + 5-step soft-settle harness + Frozen RUA Planner (`17.5%` 9B / `55.8 ± 3.1%` 27B 3-seed / `66.7 ± 15.6%` 27B 3-seed unseen goal-switch; `45.0%` 9B / `54.2 ± 6.2%` 27B 3-seed target shift; **`0/7,911 = 0.0%` FPR** across all `680` combined 9B+27B episodes).
7. **`Oracle+Sem (Upper Bound)`** (`mode=oracle_sem`, in `src/liverua`; `mode=oracle` implements `Stop-Only Oracle`): Uses simulator ground truth at `0.0%` FPR paired with a structured semantic replanning prompt, providing a clean monotonic upper bound (`22.5%` on 9B, `64.2 ± 2.4%` on 27B 3-seed, `66.7 ± 5.9%` on 27B 3-seed unseen; `60.0 ± 5.4%` on 27B 3-seed shift).

> **Code-Scope Transparency**: `src/liverua` directly implements all 8 `--observer-mode` choices (`none`, `naive_joyai`, `exec_aware`, `binary_stop`, `binary_stop_fwd`, `decoupled_vcd`, `oracle`, `oracle_sem`), multi-rate `--hz` / `--hz-choices` collection (`collector.py`), and the RoboDojo `12 cm` physical shift evaluator (`benches/robodojo/eval_shift.py`). Closed-loop LIBERO execution depends on the upstream `rua_harness` package.

---

## 4. Zero-Shot Cross-Simulator & Cross-Embodiment Evaluation (RoboDojo)

We evaluate cross-simulator (MuJoCo → ray-traced Isaac Sim 5.1) and cross-embodiment (single-arm Panda → dual-arm ARX X5) generalization with **zero target-domain training** across three tracks:

1. **Offline Video-Stream Replay (`liverua.benches.robodojo.eval_stream`)**: Evaluates the Streaming Monitor across all `42` recorded ray-traced dual-arm ARX X5 head-camera tasks (`378` streams, with synthetic nominal `[EXEC_STATE]` progress telemetry): `100.0%` (`42/42`) verbal stop recall, `100.0%` (`42/42`) chat reply, `0.00` unprompted utterances/ep, `0.73%` static FPR, `76.1 ms` median (`p50`) latency.
2. **Closed-Loop Isaac Sim 5.1 Execution (`liverua.benches.robodojo.live_hook`)**: Wraps `RuaHarness`'s `RobotHost.act()` and `dispatch()` over `XPolicyLab` WebSockets across all `42` dual-arm ARX X5 tasks (`168` episodes / `3,427` ticks at `2 Hz`, `RT_TRIGGER_STEP=12`): `0.70%` overall FPR (`24/3,427`, a **`16.1×`** reduction vs `11.3%` at `5 Hz`), `11.9%` static SR (vs `9.5%` Open-Loop), and **`100.0%` (`40/40`)** stop recall & chat reply at `161.4 ms` on all episodes reaching the step-12 trigger (`95.2% = 40/42` total; 2 ended early).
3. **Closed-Loop `12 cm` Physical Target Shift (`liverua.benches.robodojo.eval_shift`, `N=12` Dual-Arm Pickup Layouts, Zero Speech)**: Translates the rigid target by `12 cm` mid-reach. Both `Zero-Shot JoyAI` and `Decoupled VCD` miss every shift (`0.0%` recall, `58.3%` SR), whereas `LiveRUA` detects **`12/12` (`100.0%`) shifts zero-shot at `0.00%` FPR (`153.5 ms`)**, preserving `75.0%` SR while cutting episode steps by `14%` (`87.9 → 75.9`) and planner turns by `12%` (`13.8 → 12.2`).
