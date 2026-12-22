# Experimental Protocol, Reproducibility Notes, and Known Limitations

This document records the exact evaluation splits, metric denominators, multi-seed statistics, code scope, and known failure modes for all experiments reported in the README and paper.

---

## 1. Data Splits & Zero-Shot Boundaries

- **Seen vs. Unseen LIBERO Split**: The multi-phase training dataset (`1,883` clips, `13,691` frames) is collected strictly from tasks `t0..t7` across all four LIBERO suites (`32` tasks). Held-out tasks `t8..t9` (`8` tasks, `186` validation clips / `1,220` turns) are excluded from training and evaluated separately (including 3-seed 27B unseen runs and 5-seed 9B core ablations).
- **Native 16 kHz Audio Split**: `Omni-RUA-7B-Audio-S2` trains on `6,418` audio clips and evaluates on `76` strictly unseen-speaker 16 kHz `.wav` clips.
- **Frozen RUA Planners**: Both `Fast-RUA-9B-SFT` and `Fast-RUA-27B-RL` are served from unmodified upstream checkpoints; only the `0.99%` LoRA parameters on the `JoyAI-VL-Interaction` (8B) language backbone are fine-tuned (vision encoder and multimodal projector remain frozen).
- **Cross-Simulator & Sim-to-Real Separation**: No RoboDojo frames, dual-arm trajectories, or physical 6-DoF tabletop manipulator frames appear in training. All RoboDojo (`42` tasks / `168` episodes / `3,427` ticks) and real-robot runs (`90` trials + instrumented SSE traces) are zero-shot transfers of the LIBERO-trained LoRA monitor.

---

## 2. Metric Denominators & Multi-Seed Statistics

- **LIBERO-Live 9B (`1` seed, `N=40`/scenario)**:
  - The 4 interactive scenarios (`sudden_shift`, `human_bargein`, `human_distractor`, `goal_switch`) account for `0 / 1,967` clean ticks (`0.00%`); adding `static` (`0 / 425`) and `moving_target` (`0 / 463`) yields **`0 / 2,855 (0.00%)`** across all `240` 9B episodes.
- **LIBERO-Live 27B (`3` seeds `N=120`/cell on Static/Shift/Switch; `1` seed `N=40` / `879` steps on Stop/Chat)**:
  - Matched 3-seed FPR across the `360` Static, Shift, and Switch episodes is **`0 / 4,177 (0.00%)`** for `LiveRUA` (`0 / 4,117` for `Binary-Stop+Fwd`, which incurs `40/445 = 9.0%` false stops on 1-seed Casual Chat).
  - Adding 1-seed Stop & Chat (`879` steps) yields **`0 / 5,056`** across all `440` 27B episodes.
  - Combining all **`680`** 9B+27B episodes yields **`0 / 7,911 (0.0% FPR)`**.
  - On the `8` strictly unseen tasks (`3` seeds, `N=24`), `LiveRUA` hits **`66.7 ± 15.6%`** Goal Switch SR with **`0 / 828 (0.0% FPR)`**, matching `Oracle+Sem` (`66.7 ± 5.9%`).
- **5-Seed Core Ablations (`8` Unseen LIBERO-Live Tasks × `5` Seeds = `N=40`/cell on 9B)**:
  - `W=8 Soft-Settle` achieves `0/2,101` FPs, `60.0%` static SR, `35.0%` shift SR, `87.5%` shift recall, and `85.7%` (shift) / `78.1%` (GS) post-halt physical stability within `2.6 mm` drift.
  - Shrinking `W=8 → W=1` cuts shift recall `-20.0 pp` ($p=0.039$) and shift SR `-15.0 pp` ($p=0.031$) with `19/1,513` FPs.
  - Dropping `[EXEC_STATE]` cuts shift recall `-37.5 pp` (`87.5% → 50.0%`, $p=6.1\times 10^{-5}$) and shift SR to `22.5%`.
  - Replacing 5-step soft-settle with 0-step hard-stop collapses post-halt stability to `0.0%` while showing no significant difference on MuJoCo task success (`35.0%` shift; `42.5%` vs `37.5%` GS, n.s., $p=0.727$).

---

## 3. Implementation Scope & Honest Disclosures

1. **Streaming Early-Preemption Trigger (`StreamingEarlyPreemptObserver`)**:
   - The released JoyAI-VL-8B LoRA checkpoint outputs `</response> <brief ack> </delegation> [PREEMPT:...] <guidance>` (response-first ordering).
   - Setting `strict_tag_only=True` restricts streaming triggers strictly to the native structural control tokens (`</delegation>` or `[PREEMPT:`) with zero lexical heuristics.
   - Setting `strict_tag_only=False` (used in the `156.8 ms` mid-carry latency measurement, `132 ms` TTFT) additionally enables a negated-safe early lexical prefix trigger (`"stopping"`, `"aborting"`, `"halting"`, `"停止"`, `"中止"`) so soft-settle hold begins during the verbal acknowledgement before `</delegation>` arrives.
2. **All Eight `--observer-mode` Baselines in Code**:
   - `src/liverua/observer.py` and `src/liverua/benches/libero/runner.py` directly implement all eight modes: `none`, `naive_joyai`, `exec_aware`, `binary_stop`, `binary_stop_fwd`, `decoupled_vcd`, `oracle`, and `oracle_sem`.
   - Multi-rate (`1/2/4 Hz`) training collection is exposed via `--hz` / `--hz-choices` in `src/liverua/benches/libero/collector.py`, and RoboDojo `12 cm` physical shift evaluation is provided in `src/liverua/benches/robodojo/eval_shift.py`.
   - Closed-loop LIBERO simulation depends on upstream `rua_harness` (from Fast-RUA), installed externally rather than vendored into this repository.
3. **Optional Standalone Utility (`src/liverua/planner_proxy.py`)**:
   - Provided solely as an optional, standalone, unit-tested OpenAI-compatible mid-decode cancellation utility; it is **not** active inside any reported LIBERO-Live, RoboDojo, or real-robot benchmark loop.
4. **Real-Robot Hardware Layer (`src/liverua/real_robot/arm_adapter.py`)**:
   - Includes both the hardware-agnostic `RobotHardwareInterface` + `ArmInterruptibleController` and an optional `PiperHardwareInterface` wrapping public `piper_sdk` over SocketCAN. Lab-specific task scripts are omitted to keep the repository hardware-clean and portable.

---

## 4. Known Limitations

- **Continuous Slow Drift (`moving_target`)**: Under `2 Hz` monitoring, gradual `0.045–0.08 m/s` drift yields low single-trigger recall (`12.5%` and `0.0%`), and `2×` slow-drift oversampling degrades RoboDojo static FPR (`0.73% → 3.10%`); lightweight point tracking or optical flow is a direct remedy.
- **Unified Replanning Gap**: Tested unified 7B–9B models hold `0.00%` closed-loop FPR (`0/1,109`) and `98.11%` offline 16 kHz audio accuracy (`77.7%` stop recall) yet `0.0%` goal-switch completion without post-preemption replanning data.
- **Evaluation Scope**: Zero-shot RoboDojo base-planner static success is `9.5–11.9%` (`5/42`); 90-trial 6-DoF real-robot counts (`90/90` interrupt, `60/60` soft-settle, `0/90` trial FP) measure preemption and braking reliability rather than full replanning completion; randomized disturbance timing without step-progress telemetry remains to isolate pure kinematics.
- **Serving Footprint & Hardware Guardrails**: Recovery remains planner-bounded, 27B deployment uses dual 32 GB GPUs (`23.6 GB` BF16 monitor + `31.1 GB` FP8 planner), and `156.8–229 ms` preemption triggers plus `~200 ms` (`0.2 s`) soft-settle braking require hardware joint limits and collision envelopes.
