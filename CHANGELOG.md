# Changelog

All notable changes to **LiveRUA** are documented here.

## [0.2.6] - 2026-12-18
### Added
- **`binary_stop_fwd` observer mode** (`src/liverua/observer.py` & `libero/runner.py`) implementing the information-parity binary stopper with raw transcript forwarding.
- **Non-blocking asynchronous monitor thread** in `ArmInterruptibleController` (`async_monitor=True` default, with `async_monitor=False` deterministic mode) so 20–50 Hz physical arm servo loops never stall on ~100 ms VLM inference.
- **Negation-aware SSE early-trigger matching** in `StreamingEarlyPreemptObserver` preventing false preemption on non-interrupting replies such as `"I won't stop. Continuing."`.

### Changed
- Unified repository terminology around the **Asynchronous Three-Loop Framework**, **Streaming Monitor**, and **Frozen RUA Planner** across all docs, configs, and figures.
- Aligned README, docs, and `CITATION.cff` with final paper results (`Oracle+Sem` monotonic upper bound, `Binary-Stop+Fwd` and `Decoupled VCD` baselines, 5 core ablations, 1/2/4 Hz multi-rate decoupling, 3-seed held-out 27B generalization, RoboDojo 12 cm physical shifts, and real-robot evaluation), added live Hugging Face LoRA link, and narrowed real-robot code to the clean hardware-agnostic 6-DoF adaptation layer.

### Fixed
- Strictly bounded `LiveObserver` rolling visual history to `<= max_history_frames` (8) images per API request (previously could send 9).
- Fixed `DynamicEventManager` entity matching (`events.py`) to prioritize exact matches and exclude source objects from colliding with destination prefixes during goal-switch verification.
- Aligned `RT_TRIGGER_STEP` default in `robodojo/live_hook.py` to `12` and logged both median (`p50`) and mean monitor latencies.

## [0.2.5] - 2026-12-16
### Added
- **Multi-phase Pick-Lift-Carry-Place streaming data collector** (`holding=True` carrying negatives, realistic inter-primitive pauses, delayed-start `moving_target`, and scene-grounded `goal_switch_bargein` clips).
- **Verifiable 3D Goal-Switch Barge-In benchmark** with objective MuJoCo 3D placement verification (`check_goal_switch`).
- **Bare `binary_stop` baseline** in `LiveObserver` for direct ablation of semantic steering and full-duplex conversation.
- **Zero-shot RoboDojo cross-simulator & cross-embodiment stream evaluation** (`42` ray-traced dual-arm ARX X5 tasks).
- **6-DoF tabletop manipulator real-robot soft-preemption adapter reference** (`src/liverua/real_robot/arm_adapter.py`).
- **Automated test suite and GitHub Actions CI**.

### Fixed
- Eliminated `<think>` token leakage via `qwen3_vl_nothink` training template and defensive parser stripping (cutting observer p50 latency from `~132 ms` to `~80–95 ms`).
- Fixed gripper holding state detection (`grip_goal > 0.0 and finger_width > 0.004`) and Oracle false-preemption on self-transported objects (`0.0%` Oracle FPR).
- Fixed `Fast-RUA-27B-RL` context truncation on single 32 GB GPUs via `TRITON_ATTN` + FP8 KV cache + rolling image window compaction.
