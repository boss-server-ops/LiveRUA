# Changelog

All notable changes to **LiveRUA** are documented here.

## [0.3.0] - 2026-12-21
### Added
- **Real-Robot 1× Real-Time Demo Showcase (`assets/demos/` & GitHub Release `v1.0-demos`)**: Embedded lightweight auto-playing GIF previews (`demo1_coffee_scoop.gif`, `demo2_xiangqi_rollback.gif`, `demo3_sort_rule_switch.gif`, `demo4_first_token_stop.gif`) and overview cover banner (`overview_cover.jpg`) in `README.md` and `README_zh.md`, paired with full HD `.mp4` downloads on Release `v1.0-demos`.
- **Decoupled vs. Unified Monitoring & Native 16 kHz Audio Benchmark (Table 2)**: Added full 11-model comparison across zero-shot VLMs (up to 32B), jointly fine-tuned unified 7B–27B models, raw 16 kHz `Omni-RUA-7B-Audio-S2` (`98.11%` acc, `0.9512` Macro-F1, `0.18%` FPR, `145.9 ms` p50), and decoupled `LiveRUA` (`87.8 ms` p50, `0.9382` Macro-F1, `0.09%` FPR, zero planner degradation).
- **90-Trial Zero-Shot 6-DoF Real-Robot Evaluation (Table 5)**: Added 30-trial/task results across Tabletop Chess, Coffee Scooping, and Block Sorting (`90/90` interrupt/redirect, `60/60` zero-drop/zero-spill Soft-Settle safety, `0/90` false stops) alongside instrumented SSE traces (`132 ms` TTFT, `156.8 ms` Chess hold, `229 ms` Coffee mid-pour hold).

### Changed
- **Full Paper-Final Metric Alignment**: Updated `README.md`, `README_zh.md`, and all `docs/*.md` files to match final multi-seed paper results: 3-seed `Fast-RUA-27B-RL` LIBERO-Live (`54.2 ± 6.2%` Shift, `55.8 ± 3.1%` Goal Switch, `66.7 ± 15.6%` Unseen matching `Oracle+Sem` `66.7 ± 5.9%`, `0/7,911 = 0.0%` FPR across all 680 9B+27B episodes) and 5-seed core ablations (`N=40`/cell, `-37.5 pp` without `[EXEC_STATE]`, `85.7%` / `78.1%` post-halt stability within `2.6 mm` drift).
- **Updated Publication Figures**: Synced latest vector PDFs, Draw.io sources, and PNGs (`fig0_liverua_architecture`, `fig1_method_roadmap`, `fig2_results_overview`, `fig3_robodojo_zeroshot`, `fig5_real_robot_demo`) and removed superseded `fig2_scaling_and_freq`.
- Synced package version to `0.3.0` across `src/liverua/__init__.py`, `pyproject.toml`, and `CITATION.cff`.

## [0.2.6] - 2026-12-18
### Added
- **`binary_stop_fwd` observer mode** (`src/liverua/observer.py` & `libero/runner.py`) implementing the information-parity binary stopper with raw transcript forwarding.
- **Non-blocking asynchronous monitor thread** in `ArmInterruptibleController` (`async_monitor=True` default, with `async_monitor=False` deterministic mode) so 20–50 Hz physical arm servo loops never stall on ~100 ms VLM inference.
- **Negation-aware SSE early-trigger matching** in `StreamingEarlyPreemptObserver` preventing false preemption on non-interrupting replies such as `"I won't stop. Continuing."`.

### Changed
- Unified repository terminology around the **Asynchronous Three-Loop Framework**, **Streaming Monitor**, and **Frozen RUA Planner** across all docs, configs, and figures.
- Aligned README, docs, and `CITATION.cff` with paper results, added live Hugging Face LoRA link, and narrowed real-robot code to the clean hardware-agnostic 6-DoF adaptation layer.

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
