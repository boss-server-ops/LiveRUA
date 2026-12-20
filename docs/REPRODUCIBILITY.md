# Experimental Protocol, Reproducibility Notes, and Known Limitations

This document records the exact evaluation splits, metric denominators, code scope, sampling variance, and known failure modes for the experiments reported in the README and paper.

---

## 1. Data Splits & Zero-Shot Boundaries

- **Seen vs. Unseen LIBERO Split**: The multi-phase training dataset (`1,883` clips, `13,691` frames) is collected strictly from tasks `t0..t7` across all four LIBERO suites (`32` tasks). Held-out tasks `t8..t9` (`8` tasks, `186` validation clips) are excluded from training and evaluated separately (including 3-seed unseen runs).
- **Frozen RUA Planners**: Both `Fast-RUA-9B-SFT` and `Fast-RUA-27B-RL` are served from unmodified upstream checkpoints; only the `0.99%` LoRA parameters on the `JoyAI-VL-Interaction` (8B) language backbone are fine-tuned (vision encoder and multimodal projector remain frozen).
- **Cross-Simulator & Sim-to-Real Separation**: No RoboDojo frames, dual-arm trajectories, or physical 6-DoF tabletop manipulator frames appear in training. All RoboDojo and real-robot runs are zero-shot transfers of the LIBERO-trained LoRA monitor.

---

## 2. Metric Denominators & Sampling Variance

- **Interactive FPR vs. All-Scenario FPR**:
  - In Table 1 (`Fast-RUA-9B-SFT`, 40 tasks), the 4 interactive scenarios (`sudden_shift`, `human_bargein`, `human_distractor`, `goal_switch`) account for `0 / 1,967` clean ticks (`0.00%`); adding `static` (`0 / 425`) and `moving_target` (`0 / 463`) yields **`0 / 2,855 (0.00%)`** across all 240 episodes.
  - In Table 2 (`Fast-RUA-27B-RL`, 40 tasks), the 5 aligned scenarios (`static` + 4 interactive) account for `0 / 2,392` on `9B-SFT` and `0 / 2,298` on `27B-RL`. Including the 6th scenario (`moving_target`, `463` ticks on 9B) gives the combined total of **`0 / 5,153 (0.00%)`**.
- **Single-Seed Sampling Variance (`N = 40`)**:
  - Full 40-task tables evaluate one episode per task (`seed=0`, `N=40`). Because frozen LLM/VLM planners exhibit stochastic trajectory variance (`±2–5%` on `N=40`), individual cells can fluctuate slightly around `Oracle+Sem` (for example, on `27B-RL`, `LiveRUA` scores `90.0%` vs `Oracle+Sem` `87.5%` on `static`, and `62.5%` vs `57.5%` on `sudden_shift`).
  - Readers should focus on the relative trends across methods and the multi-seed unseen evaluation (`3` seeds × `8` unseen tasks, `N=24`), where `Oracle+Sem` (`69.6% ± 5.3%`) cleanly bounds `LiveRUA` (`66.7% ± 15.6%`).

---

## 3. Implementation Scope & Honest Disclosures

1. **Streaming Early-Preemption Trigger (`StreamingEarlyPreemptObserver`)**:
   - The released JoyAI-VL-8B LoRA checkpoint outputs `</response> <brief ack> </delegation> [PREEMPT:...] <guidance>` (response-first ordering).
   - Setting `strict_tag_only=True` restricts streaming triggers strictly to the native structural control tokens (`</delegation>` or `[PREEMPT:`) with zero lexical heuristics.
   - Setting `strict_tag_only=False` (used in the `156.8 ms` mid-carry latency measurement, `132 ms` TTFT) additionally enables a negated-safe early lexical prefix trigger (`"stopping"`, `"aborting"`, `"halting"`, `"停止"`, `"中止"`) so soft-settle hold begins during the verbal acknowledgement before `</delegation>` arrives. This early prefix trigger is heuristic and relies on the fine-tuned model's stable output template.
2. **All Eight `--observer-mode` Baselines in Code**:
   - `src/liverua/observer.py` and `src/liverua/benches/libero/runner.py` directly implement all eight modes: `none`, `naive_joyai`, `exec_aware`, `binary_stop`, `binary_stop_fwd`, `decoupled_vcd`, `oracle`, and `oracle_sem`.
   - Multi-rate (`1/2/4 Hz`) training collection is exposed via `--hz` / `--hz-choices` in `src/liverua/benches/libero/collector.py`, and RoboDojo `12 cm` physical shift evaluation is provided in `src/liverua/benches/robodojo/eval_shift.py`.
   - Closed-loop LIBERO simulation depends on upstream `rua_harness` (from Fast-RUA), which is installed externally rather than vendored into this repository.
3. **Optional `InterruptiblePlannerProxy` (`src/liverua/planner_proxy.py`)**:
   - Provided as an optional, standalone, unit-tested OpenAI-compatible mid-decode cancellation utility; it is **not** used inside the reported LIBERO-Live, RoboDojo, or real-robot benchmark loops.
4. **Real-Robot Hardware Layer (`src/liverua/real_robot/arm_adapter.py`)**:
   - Includes both the hardware-agnostic `RobotHardwareInterface` + `ArmInterruptibleController` and a concrete `PiperHardwareInterface` wrapping the public `piper_sdk.C_PiperInterface_V2` over SocketCAN. Lab-specific task scripts (e.g. Xiangqi board calibration, coffee setup) are omitted to keep the repository hardware-clean and portable.

---

## 4. Known Limitations

- **Continuous Slow Drift (`moving_target`)**: Under `2 Hz` monitoring, gradual sub-centimeter-per-tick motion yields low single-trigger recall (`12.5%` on 9B-SFT; `0%` for `Decoupled VCD`), because continuous motion requires either higher-rate velocity tracking or reactive visual servoing rather than discrete stop-and-replan preemption.
- **RoboDojo Base-Planner Ceiling**: The zero-shot static success rate of the frozen LIBERO-trained `Fast-RUA-9B-SFT` planner on ray-traced dual-arm RoboDojo is `11.9%` (`5/42`). RoboDojo experiments evaluate zero-shot monitor transfer (`0.70%` closed-loop FPR, `40/40` speech barge-in/chat handling, `12/12` `12 cm` shift recall at `0.00%` FPR), not RoboDojo task-solving SOTA.
- **Discrete Stop-and-Replan Overhead**: Preempting and invoking a frozen multi-turn planner incurs `~1.5–5.0 s` of replanning time per interruption.
