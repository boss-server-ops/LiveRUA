<div align="center">

# LiveRUA

### Towards Real-Time, Physically Interactive Robot-Use Agents

**English** · [**简体中文**](README_zh.md)

[![arXiv](https://img.shields.io/badge/arXiv-2612.34811-b31b1b.svg)](https://arxiv.org/abs/2612.34811)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Project Page](https://img.shields.io/badge/Project%20Page-LiveRUA--Page-0f766e.svg)](https://boss-server-ops.github.io/LiveRUA-Page/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](pyproject.toml)
[![CI](https://img.shields.io/github/actions/workflow/status/boss-server-ops/LiveRUA/ci.yml?label=CI&logo=github)](.github/workflows/ci.yml)
[![Hugging Face Weights](https://img.shields.io/badge/HF-LoRA%20Checkpoint-ffcc00.svg?logo=huggingface)](https://huggingface.co/heart666888/LiveRUA-JoyAI-VL-8B-LoRA)
[![Demo Videos](https://img.shields.io/badge/Demos-Full%20HD%20MP4s%20(v1.0--demos)-2ea44f.svg)](https://github.com/boss-server-ops/LiveRUA/releases/tag/v1.0-demos)
[![Code Style: Ruff](https://img.shields.io/badge/Code%20Style-Ruff-d7ff64.svg)](pyproject.toml)

[**Paper (arXiv)**](https://arxiv.org/abs/2612.34811) · [**Project Page**](https://boss-server-ops.github.io/LiveRUA-Page/) · [**Real-Robot Demos**](#demos) · [**Architecture**](docs/ARCHITECTURE.md) · [**Training Recipe**](docs/TRAINING.md) · [**Benchmarks**](docs/BENCHMARK.md) · [**Reproducibility**](docs/REPRODUCIBILITY.md) · [**Real-Robot Guide**](docs/REAL_ROBOT_GUIDE.md)

</div>

---

## Overview

Modern **Robot-Use Agents (RUAs)** such as **Fast-RUA** and **PEAR** solve *how* a robot writes executable motion code, yet remain strictly **turn-based**: once the Frozen RUA Planner emits a motion command (`robot.goto(...)`), the arm executes blindly and deafly until the trajectory finishes. If a target object moves mid-grasp, a bystander speaks casually, or a user redirects the goal mid-motion, a turn-based RUA runs its stale plan to failure.

**LiveRUA** introduces an **asynchronous three-loop framework** pairing any frozen turn-based RUA planner with a **`0.99%` frozen-vision LoRA telemetry monitor** and a **`20–30 Hz` first-trigger soft-settle harness with variable-preserving unwind**, turning unmodified RUAs into continuously perceptive, full-duplex interactive, and safely interruptible agents with **zero planner retraining**:

<p align="center">
  <img src="assets/fig0_liverua_architecture.png" alt="LiveRUA Asynchronous Three-Loop Framework" width="100%"/><br/>
  <sub><em>Figure 1: LiveRUA overview — (a) evaluation across LIBERO-Live, zero-shot RoboDojo, and a 6-DoF real arm; (b) asynchronous three-loop design pairing a 0.99% frozen-vision LoRA telemetry monitor with a frozen planner via a 20–30 Hz harness; (c) key scaling and zero-shot gains; (d) timeline contrasting open-loop, binary-stop, and LiveRUA preemption (<a href="assets/fig0_liverua_architecture.pdf">Vector PDF</a> · <a href="assets/fig0_liverua_architecture.drawio">Editable Draw.io</a>).</em></sub>
</p>

<p align="center">
  <img src="assets/fig1_method_roadmap.png" alt="LiveRUA Method Roadmap" width="96%"/><br/>
  <sub><em>Figure 2: Open-loop execution vs. LiveRUA — an 8-frame frozen-ViT LoRA monitor runs asynchronously alongside the frozen planner; on the first preemption token, the harness runs a 0.2 s gripper-locked soft-settle hold, captures a fresh frame, and unwinds stale calls while keeping program variables intact (<a href="assets/fig1_method_roadmap.pdf">Vector PDF</a> · <a href="assets/fig1_method_roadmap.drawio">Editable Draw.io</a>).</em></sub>
</p>

### Method: Decoupling vs. Unification & LiveRUA

1. **Why Decouple? Three Structural Tensions & Unified Single-Model Counterparts (§3.1)**:
   - Unifying continuous perception, dialogue, and code synthesis inside one model hits three testable structural tensions: (i) *context scaling conflict* (`O(f_s t)` visual KV-cache growth vs. preserving multi-turn program memory `M`), (ii) *output-distribution conflict* (multi-line Python code on every turn vs. `>90%` silent monitoring, casual speech, and rare preemption), and (iii) *capacity–latency coupling* (24K Python coding demands 27B backbones, slowing polling and blocking perception during multi-second code generation).
   - We test all three tensions directly by training two **unified single-model counterparts** jointly on **38,544 zero-truncation 24K trajectories** (`25,696` RUA code rollouts + `12,848` monitor clips): action-first `Unified-RUA-9B/27B` (`Fast-RUA`) and omni-first `Omni-RUA-7B` (`Qwen2.5-Omni-7B`), plus a Stage-2 raw `16 kHz` audio split (`Omni-RUA-7B-Audio-S2`: **`98.11%`** acc, **`77.7%`** stop recall, `0.9512` F1, `145.9 ms` p50, zero external ASR).
   - **LiveRUA** resolves all three tensions with three concurrent loops: a `20–30 Hz` control harness `H`, a bounded-window `2 Hz` streaming monitor `π_fast` over `W = 8` RGB frames (constant `O(W)` KV cache), and the frozen planner `π_slow` invoked strictly on demand with full `M` intact.
2. **Execution-Grounded `0.99%` Frozen-Vision LoRA Monitor, Tri-Mode Grammar & 14-Slot Curriculum (§3.2)**:
   - Instantiates `π_fast` on `JoyAI-VL-Interaction` (8B; zero-shot misses `100%` of LIBERO-Live shifts and `96.8%` of 186-clip stops) via **Frozen Vision Tower + Frozen Multi-Modal Projector + LoRA (`r=32, α=64`, `87.3M / 8.85B = 0.99%` trainable parameters, `~25 min` on 1 GPU)**.
   - Pairs each `384×384` frame with structured `[EXEC_STATE]` telemetry `s_t = (op, progress, step, tcp, holding)` and any live `[HUMAN]` utterance `u_t` (text / ASR / raw 16 kHz audio), disabling hidden CoT (`85–100 ms` silent check; **`87.8 ms`** offline p50, fastest of 11 models), to emit a native **tri-mode output grammar**:
     - `</silence>` — stay silent during normal motion (**`0 / 7,911 = 0.0%` false stops** across all `680` combined 9B+27B LIBERO-Live episodes)
     - `</response> <reply>` — **full-duplex speech** without pausing motion (`100%` chat reply rate, `0.0%` false stops)
     - `</response> <ack> </delegation> [PREEMPT:reason] <guidance>` — **semantic preemption** with one-sentence replanning steering
   - Fixes reach-only `21.4%` (`6/28`) static FPR via a balanced **14-slot multi-phase curriculum** (`6` preempt-free negative slots over full pick–lift–carry–place cycles + chatter paired with `8` positive slots across `1,883` clips from 32 LIBERO training tasks).
3. **Three Cross-Architecture Principles for Streaming Robot Monitors (§3.2)**:
   - *Ego-Motion Disentanglement*: active arm motion overwhelms raw pixel diffs (training F1 = `0.104`); conditioning on `[EXEC_STATE]` telemetry helps distinguish self-motion from external disturbances (`+37.5 pp` 5-seed unseen shift recall, `50.0% → 87.5%`).
   - *Frequency–Window Coupling Law*: a fixed `W`-frame window spans `W / f_s` seconds, pushing 4–5 Hz motion OOD; multi-rate `1/2/4 Hz` training with elapsed-time tags eliminates 4 Hz false stops (**`0 / 396 = 0.00%`**).
   - *Frozen-ViT Cross-Embodiment Stability*: freezing the vision tower and projector cuts zero-shot RoboDojo static FPR by **`5.4×`** (`3.95% → 0.73%`) and single-model `Omni-RUA` FPR by **`4×`** (`0.36% → 0.09%`).
4. **20–30 Hz First-Trigger Soft-Settle Harness, Zero-Retrain Scaling & Zero-Shot Transfer (§3.3)**:
   - Streams `π_fast` tokens over SSE (`StreamingEarlyPreemptObserver` + `install_interruptible_arm`): on the first preemption trigger (`T_trigger = 156.8–229 ms`, `132 ms` TTFT on Chess, `~6.5×` faster than full-sentence decode), `H` discards queued waypoints, locks gripper width, and runs a 5-step (`~200 ms / 0.2 s`) velocity-damped soft-settle hold (`0.0% → 85.7%` shift / `78.1%` goal-switch post-halt stability within `2.6 mm` drift) under transparent budget `T_stop = T_poll + T_trigger + T_settle`, followed by post-settle frame `o_t` and `PreemptError(g_prev)` variable-preserving unwind.
   - Scales zero-retraining 9B→27B across 40 LIBERO-Live tasks (`3` seeds, `N=120`) to **`54.2 ± 6.2%`** shift and **`55.8 ± 3.1%`** 3D goal-switch (`+17.5 pp` vs `Binary-Stop+Fwd`), transfers zero-shot to **42 RoboDojo tasks** (`0.70%` FPR across `3,427` ticks), and hits **`90/90 (100%)`** interrupt success, **`60/60 (100%)`** zero-drop/zero-spill safety, and **`0/90 (0.0%)`** false stops on physical 6-DoF hardware.

---

<a id="demos"></a>
## Real-Robot Live Demonstrations (1× Real-Time)

All physical 6-DoF tabletop demonstrations below run **1× real-time** with **zero real-robot training frames**, using the exact LIBERO-trained `0.99%` Frozen-ViT LoRA monitor (`23.6 GB` BF16) + unmodified `Fast-RUA-27B-RL` (`31.1 GB` FP8) on dual 32 GB RTX 5090 GPUs.

<p align="center">
  <a href="https://github.com/boss-server-ops/LiveRUA/releases/download/v1.0-demos/LiveRUA_overview_with_cover.mp4">
    <img src="assets/demos/overview_cover.jpg" alt="LiveRUA Full 3-Task Real-Robot Overview Reel (1x Real-Time)" width="82%"/>
  </a><br/>
  <strong><a href="https://github.com/boss-server-ops/LiveRUA/releases/download/v1.0-demos/LiveRUA_overview_with_cover.mp4">▶ Watch / Download Full 3-Task Overview Reel (1280×720 HD MP4, Audio, 30 MB)</a></strong><br/>
  <sub><em>Complete 1× real-time showcase covering Coffee Scooping, Tabletop Chess Rollback, and Block Sorting Rule Switch (<a href="https://github.com/boss-server-ops/LiveRUA/releases/tag/v1.0-demos">All HD MP4 Assets on Release v1.0-demos</a>).</em></sub>
</p>

<table>
  <tr>
    <td align="center" width="33%">
      <img src="assets/demos/demo1_coffee_scoop.gif" alt="Demo 1: Coffee Scooping Mid-Pour Redirect" width="100%"/><br/>
      <strong>1. Coffee Scooping</strong><br/>
      <sub>Triggers 0.2 s soft-settle in <code>229 ms</code> mid-pour with <strong>zero spilled beans</strong> &amp; <code>0/34</code> FPR (<code>30/30</code> trials).</sub><br/>
      <a href="https://github.com/boss-server-ops/LiveRUA/releases/download/v1.0-demos/demo1_coffee_scoop.mp4">▶ Full HD MP4 (8.1 MB)</a>
    </td>
    <td align="center" width="33%">
      <img src="assets/demos/demo2_xiangqi_rollback.gif" alt="Demo 2: Tabletop Chess Live Voice Stop & Rollback" width="100%"/><br/>
      <strong>2. Tabletop Chess Rollback</strong><br/>
      <sub>Mid-carry voice stop triggers soft-settle hold, safe return &amp; capture (<code>30/30</code> no drop).</sub><br/>
      <a href="https://github.com/boss-server-ops/LiveRUA/releases/download/v1.0-demos/demo2_xiangqi_rollback.mp4">▶ Full HD MP4 + Audio (14.2 MB)</a>
    </td>
    <td align="center" width="33%">
      <img src="assets/demos/demo3_sort_rule_switch.gif" alt="Demo 3: Block Sorting Mid-Execution Rule Switch" width="100%"/><br/>
      <strong>3. Block Sorting Rule Switch</strong><br/>
      <sub>Live shape→color rule switch &amp; basket recovery, <code>6/6</code> grasps (<code>30/30</code> trials, <code>0/30</code> FP).</sub><br/>
      <a href="https://github.com/boss-server-ops/LiveRUA/releases/download/v1.0-demos/demo3_sort_rule_switch.mp4">▶ Full HD MP4 (11.3 MB)</a>
    </td>
  </tr>
</table>

---

## Verified Experimental Results

### 1. Decoupled vs. Unified Monitoring & Native 16 kHz Audio (`186` Clips / `1,220` Turns)

Evaluated on the 186-clip (`1,220`-turn) held-out monitoring benchmark, `64` held-out 24K planner action runs (`<tool_call>` tag & Python AST validity), and `76` unseen-speaker raw 16 kHz `.wav` clips:

| Model / Variant | Setting / Modality | Mon. Acc. | Macro-F1 | Speak F1 | Stop P / R | FPR (False/N) | Lat. p50 | `<tool_call>` / AST |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `JoyAI-VL-Interaction` (8B) | Zero-Shot (`RGB + Text`) | `90.98%` | `0.5156` | `0.5161` | `100.0 / 3.2%` | **`0.00%` (`0/1,126`)** | `90.2 ms` | `N/A (no planner)` |
| `Qwen2.5-Omni-7B` | Zero-Shot (`RGB + Text`) | `89.75%` | `0.5456` | `0.4848` | `55.0 / 11.7%` | `0.80%` (`9/1,126`) | `134.7 ms` | `N/A (no planner)` |
| `Fast-RUA-27B-RL` | Zero-Shot Planner | `94.18%` | `0.7607` | `0.7297` | `97.5 / 41.5%` | `0.09%` (`1/1,126`) | `336.5 ms` | Native XML |
| `Qwen3-VL-32B-Instruct` (4×) | Zero-Shot (`RGB + Text`) | `94.92%` | `0.8403` | `0.9538` | `81.5 / 46.8%` | `0.89%` (`10/1,126`) | `246.7 ms*` | `N/A (no planner)` |
| `Unified-RUA-9B` (Full, Ep 2) | Unified SFT (`RGB + Text`) | `96.56%` | `0.8978` | **`1.0000`** | `100.0 / 55.3%` | **`0.00%` (`0/1,126`)** | `170.5 ms` | **`100.0%`** / `98.4%` |
| `Unified-RUA-27B` (LoRA `r=64`) | Unified SFT (`RGB + Text`) | `96.31%` | `0.9044` | **`1.0000`** | `82.7 / 66.0%` | `1.16%` (`13/1,126`) | `332.4 ms` | **`100.0%` / `100.0%`** |
| `Omni-RUA-7B` (LoRA `r=64`) | Unified SFT (`RGB + Text`) | `97.46%` | `0.9197` | `0.9552` | `92.0 / 73.4%` | `0.53%` (`6/1,126`) | `238.1 ms` | `0.0%` / `0.0%` |
| `Omni-RUA-7B` (Full, Frz. ViT Ep 2) | Unified SFT (`RGB + Text`) | **`98.61%`** | **`0.9651`** | **`1.0000`** | `97.5 / 84.0%` | `0.18%` (`2/1,126`) | `137.4 ms` | `96.9%` / `39.1%` |
| `Omni-RUA-7B` (Full, Unfrz. ViT) | Unified SFT (`RGB + Text`) | `98.52%` | `0.9586` | `0.9846` | `95.2 / 85.1%` | `0.36%` (`4/1,126`) | `145.0 ms` | `98.4%` / `59.4%` |
| **`Omni-RUA-7B-Audio-S2`** | **Unified (`RGB + Raw 16 kHz`)** | `98.11%` | `0.9512` | **`1.0000`** | `97.3 / 77.7%` | `0.18%` (`2/1,126`) | `145.9 ms` | `95.8%†` / `39.6%†` |
| **`LiveRUA (JoyAI-8B, 0.99% LoRA)`** | **Decoupled (`RGB + Text`, Ours)** | `97.70%` | `0.9382` | **`1.0000`** | `98.5 / 71.3%` | `0.09%` (`1/1,126`) | **`87.8 ms`** | **Frozen Planner** |

> `N/A (no planner)`: standalone zero-shot VLM baselines are not trained to emit RUA action code. `*Qwen3-VL-32B-Instruct` exhibits heavy tail latency (`p90 = 2.48 s`). `†`Measured on `48/64` completed runs; offline `Omni-RUA-7B-Audio-S2` reaches `98.11%` acc / `77.7%` stop recall / `0.9512` Macro-F1 / `0.18%` FPR directly from unseen-speaker raw 16 kHz `.wav` audio + RGB with **zero external ASR** (hardware runs use ASR). Over `132` closed-loop runs on 8 tasks (`4` seen, `4` unseen) on `1× RTX 5090`, three unified 7B–9B checkpoints held `0/1,109 (0.00%)` FPR (`135–198 ms`) with `91.7%` aggregate switch recall (`Omni-RUA-7B` Ep 1: `87.5%` shift, `100%` switch), yet stalled at `37.5%` static and `0.0%` switch completion without replanning data—whereas decoupled **`LiveRUA`** achieves the fastest latency of all 11 models (`87.8 ms`) with **zero planner degradation**.

---

### 2. Full 40-Task LIBERO-Live & Zero-Retrain Scaling (`9B-SFT → 27B-RL`)

Evaluated across **all 40 tasks spanning all four LIBERO suites** (`Spatial`, `Object`, `Goal`, `Long-10`; `32` training tasks `t0..t7` and `8` strictly unseen tasks `t8..t9`) wrapping unmodified **`Fast-RUA-9B-SFT`** (`1` seed, `N=40`/scenario) and **`Fast-RUA-27B-RL`** (`3` seeds, `N=120`/cell on Static/Shift/Switch; `1` seed `N=40` / `879` steps on Stop/Chat) with **zero monitor retraining**:

<p align="center">
  <img src="assets/fig2_results_overview.png" alt="LiveRUA Overview: 40-Task 3-Seed Scaling, 186-Clip Latency-Recall Trade-Off, and FPR Reduction" width="100%"/><br/>
  <sub><em>Figure 3: (a) Zero-retraining 9B→27B scaling across all 40 LIBERO-Live tasks (27B over 3 seeds, N=120), bounded by Oracle+Sem. (b) Monitor latency vs. stop recall across zero-shot VLMs, unified models, raw 16 kHz audio, and decoupled LiveRUA. (c) False-stop reduction from multi-rate training, 2 Hz alignment, and Frozen ViT (<a href="assets/fig2_results_overview.pdf">Vector PDF</a>).</em></sub>
</p>

#### A. `Fast-RUA-9B-SFT` (1 Seed, `N = 40` / Scenario, All-Interactive FPR)

| Method (`9B-SFT`, 2 Hz) | Static SR | Target Shift SR (Rec) | Verbal Stop Rec (FPR) | Casual Chat Reply (FPR) | Goal Switch 3D SR (Rec) | Interactive FPR (False/Steps) | Lat. |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Open-Loop (9B)` | **`80.0%`** | `25.0%` (`0.0%`) | `0.0%` (`0.0%`) | `0.00` (`0.0%`) | `2.5%*` (`0.0%`) | `0.0%` (`0/0`) | `0.0 ms` |
| `Zero-Shot JoyAI (9B)` | `75.0%` | `22.5%` (`0.0%`) | `0.0%` (`0.0%`) | `1.00` (`0.0%`) | `0.0%` (`15.0%`) | `0.0%` (`0/1,931`) | `90.9 ms` |
| `Decoupled VCD (9B)` | `72.5%` | `27.5%` (`0.0%`) | `97.5%` (`0.0%`) | `0.98` (`0.0%`) | `15.0%` (`97.5%`) | `0.0%` (`0/1,961`) | `0.8 ms` |
| `Binary-Stop+Fwd (9B)` | `N/A (not run)` | `30.0%` (`87.5%`) | `87.5%` (`0.0%`) | `0.00` (`8.9%`) | `5.0%` (`100.0%`) | `2.0%` (`39/1,983`) | `113.7 ms` |
| **`LiveRUA (9B, Ours)`** | `77.5%` | **`45.0%`** (**`87.5%`**) | **`100.0%`** (**`0.0%`**) | **`1.00`** (**`0.0%`**) | **`17.5%`** (**`97.5%`**) | **`0.0%` (`0/1,967`)** | `118.6 ms` |
| *`Oracle+Sem (9B, Upper)`* | *`N/A (no event)`* | *`45.0%` (`100.0%`)* | *`100.0%` (`0.0%`)* | *`1.00` (`0.0%`)* | *`22.5%` (`100.0%`)* | *`0.0%` (GT)* | *`0.0 ms`* |

#### B. `Fast-RUA-27B-RL` Zero-Retrain Scaling (3 Seeds, `N = 120` on Static/Shift/Switch; 1 Seed `N = 40` on Stop/Chat)

| Method (`27B-RL`, 2 Hz) | Static SR | Target Shift SR (Rec) | Verbal Stop Rec (FPR) | Casual Chat Reply (FPR) | Goal Switch 3D SR (Rec) | 3-Seed FPR (False/Steps) | Lat. |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Open-Loop (27B)` | `87.5 ± 0.0%` | `35.0 ± 3.5%` (`0.0%`) | `0.0%` (`0.0%`) | `0.00` (`0.0%`) | `2.5 ± 0.0%*` (`0.0%`) | `0.0%` (`0/0`) | `0.0 ms` |
| `Binary-Stop+Fwd (27B)` | `87.5 ± 2.0%` | `37.5 ± 5.4%` (`90.0%`) | `85.0%` (`0.0%`) | `0.00` (`9.0%†`) | `38.3 ± 3.1%` (`100.0%`) | `0.0%‡` (`0/4,117`) | `N/A (not logged)` |
| **`LiveRUA (27B, Ours)`** | **`88.3 ± 2.4%`** | **`54.2 ± 6.2%`** (**`90.0%`**) | **`100.0%`** (**`0.0%`**) | **`1.00`** (**`0.0%`**) | **`55.8 ± 3.1%`** (**`100.0%`**) | **`0.0%‡` (`0/4,177`)** | `113.5 ms` |
| *`Oracle+Sem (27B, Upper)`* | *`87.5 ± 0.0%`* | *`60.0 ± 5.4%` (`100.0%`)* | *`100.0%` (`0.0%`)* | *`1.00` (`0.0%`)* | *`64.2 ± 2.4%` (`100.0%`)* | *`0.0%` (GT)* | *`0.0 ms`* |

> `*`On one long-horizon task, the switched goal overlaps the original target zone so open-loop passes without replanning (excluding this task, 39-task 27B Goal Switch stays at `54.7%` vs `0.0%` Open-Loop and `37.6%` Binary-Stop+Fwd). `N/A (no event)` / `N/A (not run)`: ground-truth `Oracle+Sem` fires zero triggers on unperturbed static rollouts, and 9B `Binary-Stop+Fwd` was evaluated on the 4 interactive tracks; `N/A (not logged)`: 27B `Binary-Stop+Fwd` shares the same 8B LoRA monitor backend (`~113.5 ms`). `†`1-seed Casual Chat incurs `40/445` (`9.0%`) false stops for `Binary-Stop+Fwd` (bare `Binary-Stop` on 9B scores `0.0%` goal switch with `7.3%` chat FPR, `35/479` chat steps). `‡`Matched 3-seed FPR across the 360 Static, Shift, and Switch episodes (`0/4,177` for LiveRUA); including 1-seed Stop & Chat yields **`0/5,056` on 27B**, and combining all 680 9B+27B episodes (`240` on 9B with `0/2,855` + `440` on 27B with `0/5,056`) yields **`0 / 7,911 (0.0% FPR)`**. On 9B, LiveRUA (`17.5%` overall, `37.5%` unseen) beats `Stop-Only Oracle` (`5.0%`) by `3.5×`; on 27B, all four 40-task dynamic gains pass exact paired McNemar tests at $p < 10^{-3}$: Target Shift `+19.2 pp` vs Open-Loop ($p=1.9\times 10^{-4}$) and `+16.7 pp` vs Binary-Stop+Fwd ($p=8.2\times 10^{-4}$; seen `55/96` vs `35/96`, unseen planner-bounded `10/24` vs `10/24`), and Goal Switch `+53.3 pp` vs Open-Loop ($p=1.1\times 10^{-19}$) and `+17.5 pp` vs Binary-Stop+Fwd ($p=1.9\times 10^{-4}$).

#### C. Strictly Held-Out 8 Unseen Tasks × 3 Seeds (`Fast-RUA-27B-RL`, `N = 24` / Method, `0/828` FPR)

| Method (`27B-RL`, 8 Unseen Tasks × 3 Seeds) | Static SR | Target Shift SR (Rec) | Goal Switch 3D SR (Rec) | Unseen FPR |
|---|---:|---:|---:|---:|
| `Open-Loop` | `87.5 ± 0.0%` | `37.5 ± 10.2%` (`0.0%`) | `12.5 ± 0.0%*` (`0.0%`) | `0.0%` (`0/0`) |
| `Binary-Stop+Fwd` | `87.5 ± 0.0%` | `41.7 ± 5.9%` (`91.7%`) | `50.0 ± 10.2%` (`100.0%`) | `0.0%` |
| **`LiveRUA (Ours)`** | **`87.5 ± 0.0%`** | **`41.7 ± 5.9%`** (**`91.7%`**) | **`66.7 ± 15.6%`** (**`100.0%`**) | **`0.0%` (`0/828`)** |
| *`Oracle+Sem (Upper)`* | *`87.5 ± 0.0%`* | *`45.8 ± 15.6%` (`100.0%`)* | *`66.7 ± 5.9%` (`100.0%`)* | *`0.0%` (GT)* |

---

### 3. Core Ablations (`8` Unseen Tasks × `5` Seeds = `N = 40` + RoboDojo / `4 Hz`)

#### A. 5-Seed Core Ablations on 8 Unseen LIBERO-Live Tasks (`N = 40` / Cell, `Fast-RUA-9B-SFT`, `2 Hz`)

| Dimension | Variant | Static SR / FPR | Shift SR | Shift Rec | Shift FPR | Secondary Outcome |
|---|---|---:|---:|---:|---:|---|
| Window | `W = 1` | `55.0% / 0.63%` | `20.0%` | `67.5%` | `0.74%` | `19/1,513` FPs (`-20.0 pp` rec $p=0.039$, `-15.0 pp` SR $p=0.031$) |
| Window | `W = 4` | `52.5% / 0.00%` | `30.0%` | `90.0%` | `0.00%` | `0/1,548` false stops, `106.2 ms` p50 |
| **Window + Braking** | **`W = 8` Soft-Settle (Ours)** | **`60.0% / 0.00%`** | **`35.0%`** | **`87.5%`** | **`0.00%`** | **`0/2,101` FPs; `85.7%` (shift) / `78.1%` (GS) stable (`2.6 mm` drift); `37.5%` GS** |
| Telemetry | `w/o [EXEC_STATE]` | `52.5% / 0.00%` | `22.5%` | **`50.0%`** | `0.00%` | **Shift recall drops `-37.5 pp`** (`87.5% → 50.0%`, $p=6.1\times 10^{-5}$) |
| Braking | `Hard-Stop (0-step)` | `N/A (no halt)` | `35.0%` | `90.0%` | `0.00%` | **`0.0%` post-halt stability**, `42.5%` GS (no significant difference, n.s., $p=0.727$) |

> `N/A (no halt)`: unperturbed static rollouts trigger zero preemptions (`0.00%` FPR), so braking mode is never invoked during `static` episodes.

#### B. 1-Seed Vision Tower (`RoboDojo N = 42`) & 4 Hz Polling (`Unseen LIBERO N = 8`) Ablations

| Dimension | Variant | Static SR / FPR | Shift SR | Shift Rec | Shift FPR | OOD / 4 Hz Outcome |
|---|---|---:|---:|---:|---:|---|
| Vision Tower | **`Frozen ViT` (Ours)** | **`62.5% / 0.00%`** | **`37.5%`** | **`87.5%`** | **`0.00%`** | RoboDojo 42 FPR **`0.73%` (`3/409`)** |
| Vision Tower | `Unfrozen ViT` | `50.0% / 0.00%` | `25.0%` | `87.5%` | `0.00%` | RoboDojo 42 FPR **`3.95%`** (**`5.4×` higher**) |
| Polling (`@ 4 Hz`) | `Fixed 2 Hz (FIFO / Down.)` | `50.0% / 3.29–5.45%` | `12.5%` | `25.0–62.5%` | `2.79–3.88%` | Total 4 Hz FPR `3.02–4.61%` |
| Polling (`@ 4 Hz`) | **`Multi-Rate (1/2/4 Hz)`** | **`62.5% / 0.00%`** | **`37.5%`** | **`75.0%`** | **`0.00%`** | Total 4 Hz FPR **`0.00%` (`0/396`)**, **`3.0×` shift SR** |

---

### 4. Zero-Shot Transfer to Dual-Arm RoboDojo (`42` Tasks, `168` Episodes / `3,427` Ticks)

With **zero RoboDojo training frames**, the exact same LIBERO-trained LoRA monitor transfers zero-shot across **all `42/42` ray-traced dual-arm ARX X5 tasks** in Isaac Sim 5.1:

<p align="center">
  <img src="assets/fig3_robodojo_zeroshot.png" alt="Unified 42-Task Zero-Shot RoboDojo Transfer and 16.1x False Stop Reduction" width="90%"/><br/>
  <sub><em>Figure 4: Zero-shot cross-simulator &amp; cross-embodiment transfer across all 42 dual-arm RoboDojo tasks (<a href="assets/fig3_robodojo_zeroshot.pdf">Vector PDF</a>).</em></sub>
</p>

| Track & Method (Zero RoboDojo Training) | Static FPR | Stop Recall | Stop FPR | Chat Reply | Chat FPR | Latency |
|---|---:|---:|---:|---:|---:|---:|
| **Closed-Loop Isaac Sim (42 Tasks, 168 Episodes, 2 Hz)** — `Open-Loop` | `0.00%` | `0.0%` | `0.00%` | `0.0%` | `0.00%` | `0.0 ms` |
| **Closed-Loop Isaac Sim (42 Tasks, 168 Episodes, 2 Hz)** — **`LiveRUA (Ours)`** | `1.72%` | **`100.0% (40/40)`** | **`0.00%`** | **`100.0% (40/40)`** | `0.40%` | `161.4 ms` |
| **Offline Stream Replay (42 Tasks, 378 Streams)** — `Naive JoyAI` | **`0.00%`** | `61.9%` | **`0.00%`** | `85.7%` | **`0.00%`** | `81.4 ms` |
| **Offline Stream Replay (42 Tasks, 378 Streams)** — `Zero-Shot JoyAI` | **`0.00%`** | `59.5%` | **`0.00%`** | **`100.0%`** | **`0.00%`** | `76.4 ms` |
| **Offline Stream Replay (42 Tasks, 378 Streams)** — **`LiveRUA (Ours)`** | `0.73%` | **`100.0%`** | **`0.00%`** | **`100.0%`** | `0.24%` | **`76.1 ms` (p50)** |

> Aligning polling from `5 Hz → 2 Hz` drops closed-loop zero-shot FPR **`16.1×`** (`11.3% → 0.70%`, `24/3,427` ticks), lifts static SR from `9.5% → 11.9%`, and achieves **`40/40` (`100%`)** verbal trigger recall and chat reply across all episodes reaching `RT_TRIGGER_STEP=12` (`95.2% = 40/42` total; `2` episodes ended early). Offline 378-stream replay also achieves `0.00` unprompted utterances/episode (vs. `1.48` Naive / `0.07` Zero-Shot JoyAI). On `N=12` closed-loop **`12 cm` physical object shifts** (zero speech), `LiveRUA` hits **`12/12` (`100.0%`)** recall at **`0.00%` FPR** (`153.5 ms`), preserving `75.0%` SR while cutting steps by `14%` (`87.9 → 75.9`) and planner turns by `12%` (`13.8 → 12.2`), vs. `0.0%` recall for both `Zero-Shot JoyAI` and `Decoupled VCD`.

---

### 5. Zero-Shot 6-DoF Real-Robot Deployment (`90` Trials + Instrumented SSE Traces)

Deployed onto a physical **6-DoF tabletop manipulator** at `30 Hz` (`23.6 GB` BF16 monitor + `31.1 GB` FP8 `Fast-RUA-27B-RL` on dual 32 GB RTX 5090 GPUs) with **zero real-robot training images**:

<p align="center">
  <img src="assets/fig5_real_robot_demo.png" alt="Zero-Shot Real-Robot Deployment on Physical 6-DoF Manipulator" width="94%"/><br/>
  <sub><em>Figure 5: Zero-shot 6-DoF real-robot rollouts (0.00% per-tick FPR) across Tabletop Chess (a–b), Coffee Scooping (c), and Block Sorting (d).</em></sub>
</p>

#### 90-Trial Zero-Shot Physical Evaluation (`30` Trials / Task)

| Zero-Shot Real-Robot Task (Live Event) | Interrupt / Redirect Success | Soft-Settle Safety | Trial FP |
|---|---:|---:|---:|
| **Tabletop Chess** (mid-carry voice stop + rollback) | **`30/30`** | **`30/30`** (no drop) | **`0/30`** |
| **Coffee Scooping** (mid-pour redirect) | **`30/30`** | **`30/30`** (no spill) | **`0/30`** |
| **Block Sorting** (mid-execution shape→color rule switch) | **`30/30`** | `N/A (empty-arm)` | **`0/30`** |
| **Overall (90 Trials, Zero Real Training Frames)** | **`90/90 (100%)`** | **`60/60 (100%)`** | **`0/90 (0.0%)`** |

> `N/A (empty-arm)`: mid-air drop/spill soft-settle check does not apply when the rule switch triggers during empty-arm motion. `Trial FP` counts per-trial false stops across the 90 preemption-and-braking trials; instrumented SSE runs below verify `0.00%` per-tick FPR (`0/211`, `0/34`) and `156.8–229 ms` preemption trigger latency before `~200 ms` (`0.2 s`) soft-settle braking (`≈357–429 ms` trigger-plus-settle).

#### Instrumented SSE Latency & Per-Tick FPR Breakdown

| Instrumented Hardware Run | Live Scenario | Verified Physical Outcome | Clean FPR (Ticks) | Preempt / Monitor Timing |
|---|---|---|---:|---:|
| **Tabletop Chess — Shadow + Trials 1–4** | Static, bilingual chat, redirect, mid-air preempt + chat | `2/2` bilingual chat, `286–288 ms` mid-carry ZH replies, `1.15–1.16 s` replans | **`0.00%` (`0/168`)** | `50.0–144.4 ms` monitor |
| **Tabletop Chess — First-Trigger Stop** | Mid-carry voice stop | Triggers `0.2 s` gripper-locked soft-settle, safe return, replan | **`0.00%` (`0/43`)** | **`156.8 ms` trigger (`132 ms` TTFT)** / `1.69 s` rollback |
| **Coffee Scooping — Mid-Pour Redirect** | Mid-pour verbal redirection | Triggers `0.2 s` soft-settle with **zero spilled beans** | **`0.00%` (`0/34`)** | **`229 ms` mid-pour trigger** |
| **Block Sorting — Rule Switch** | Live shape→color switch | Basket recovery & **`6/6` grasps** | **`0.00%`** | Full-duplex `2 Hz` loop |

> Across the 6 instrumented Tabletop Chess runs, clean per-tick FPR is **`0/211 (0.00%)`** (`0/10` shadow + `0/158` Trials 1–4 + `0/43` first-trigger stop); `156.8 ms` measures `T_trigger` to braking dispatch (`~6.5×` faster than full decoding) before the `0.2 s` soft-settle hold.

---

## Quick Start

### 1. Installation

```bash
git clone https://github.com/boss-server-ops/LiveRUA.git
cd LiveRUA
pip install -e ".[dev]"
pytest -v
```

### 2. Download Weights & Serve the Streaming Monitor + Frozen RUA Planner

Pre-trained Frozen-ViT LoRA weights are hosted on Hugging Face: **[heart666888/LiveRUA-JoyAI-VL-8B-LoRA](https://huggingface.co/heart666888/LiveRUA-JoyAI-VL-8B-LoRA)**.

```bash
# Terminal 1: Execution-Grounded Streaming Monitor (~87.8 ms p50 latency on 1 GPU)
bash configs/serve_joyai_lora.sh /path/to/JoyAI-VL-Interaction /path/to/LiveRUA-JoyAI-VL-8B-LoRA

# Terminal 2: Frozen RUA Planner — Unmodified Fast-RUA-27B-RL (FP8 on 1 RTX 5090 or B200)
bash configs/serve_fastrua_27b_fp8.sh /path/to/Fast-RUA-27B-RL
```

### 3. Run Closed-Loop LIBERO-Live Evaluation

> **Prerequisite**: Closed-loop LIBERO-Live and RoboDojo evaluation hooks wrap an upstream `rua_harness` installation (Fast-RUA's execution harness) and a LIBERO Python environment. Core unit tests (`pytest -v`) and standalone observer/adapter modules run with zero external simulator dependencies.

```bash
python -m liverua.benches.libero.runner \
  --task libero_spatial_t8 \
  --python /path/to/libero/bin/python \
  --api-base http://127.0.0.1:18080/v1 --model fast-rua-27b \
  --observer-mode exec_aware \
  --observer-api-base http://127.0.0.1:7060/v1 --observer-model rtrua_lora_v25 \
  --event-mode sudden_shift --trigger-step 35 --shift-dy 0.12 \
  --out runs/demo_shift
```

---

## Repository Structure & Code Scope

```text
LiveRUA/
├── assets/
│   ├── demos/                       # Auto-playing GIF previews & overview cover (HD MP4s on v1.0-demos)
│   └── fig{0,1,2,3,5}_*             # Editable Draw.io + Vector PDF + publication PNG figures
├── configs/                         # Frozen-ViT LoRA YAML & vLLM serving scripts
├── docs/
│   ├── ARCHITECTURE.md              # Three-loop protocol, soft-settle design & code-scope notes
│   ├── TRAINING.md                  # Multi-phase data collection, Frozen-ViT LoRA & multi-rate recipe
│   ├── BENCHMARK.md                 # LIBERO-Live, Goal-Switch, RoboDojo & baseline scope
│   ├── REPRODUCIBILITY.md           # Split definitions, variance notes & disclosed limitations
│   └── REAL_ROBOT_GUIDE.md          # Hardware-agnostic 6-DoF real-robot adaptation guide
├── src/liverua/
│   ├── observer.py                  # LiveObserver + StreamingEarlyPreemptObserver (<200 ms SSE trigger)
│   ├── events.py                    # Deterministic physics & speech event injector
│   ├── interruptible.py             # 5-step soft-settle InterruptibleArm hook & telemetry
│   ├── planner_proxy.py             # Optional standalone mid-decode cancel utility (not used in benchmarks)
│   ├── benches/
│   │   ├── libero/                  # Closed-loop LIBERO-Live server, runner, collector & McNemar stats
│   │   └── robodojo/                # Offline stream eval, closed-loop Isaac Sim hook & 12 cm shift eval
│   └── real_robot/
│       └── arm_adapter.py           # Non-blocking async 6-DoF hardware adaptation layer
└── tests/                           # Fast CPU pytest suite (41 unit tests)
```

> **Code-Scope Transparency**:
> - **Pre-trained LoRA Weights**: Live on Hugging Face at [heart666888/LiveRUA-JoyAI-VL-8B-LoRA](https://huggingface.co/heart666888/LiveRUA-JoyAI-VL-8B-LoRA) (`~333 MB`); base models (`jdopensource/JoyAI-VL-Interaction`, `Fast-RUA-9B-SFT`, `Fast-RUA-27B-RL`) are publicly available upstream.
> - **Implemented Baselines & External Dependency**: `src/liverua` directly implements all 8 `--observer-mode` choices (`none`, `naive_joyai`, `exec_aware`, `binary_stop`, `binary_stop_fwd`, `decoupled_vcd`, `oracle`, `oracle_sem`), multi-rate `--hz` / `--hz-choices` collection (`collector.py`), RoboDojo `12 cm` shift evaluation (`benches/robodojo/eval_shift.py`), and a clean hardware-agnostic `RobotHardwareInterface` + `ArmInterruptibleController` (plus optional `PiperHardwareInterface` via `piper_sdk`). Closed-loop LIBERO execution requires installing upstream `rua_harness` (from Fast-RUA) separately.
> - **Optional Standalone Utility (`src/liverua/planner_proxy.py`)**: Provided solely as an optional, unit-tested standalone OpenAI-compatible mid-decode cancellation utility; it is **not** active inside any reported LIBERO-Live, RoboDojo, or real-robot benchmark loop.

---

## Honest Limitations & Audit

Split definitions, multi-seed statistics, and known failure modes are documented in [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md). Four disclosed boundaries from the paper:
1. **Slow Continuous Object Drift (`0.045–0.08 m/s`)**: Discrete `384×384` RGB polling under arm ego-motion yields only `12.5%` and `0.0%` recall, and pairing multi-rate training with `2×` slow-drift oversampling degrades out-of-distribution RoboDojo static FPR (`0.73% → 3.10%`).
2. **Unified Replanning Gap**: Tested unified 7B–9B models hold `0.00%` closed-loop FPR and `98.11%` offline 16 kHz audio accuracy yet drop to `0.0%` goal-switch completion without post-preemption replanning data.
3. **Evaluation Scope**: RoboDojo zero-shot base planner success is `9.5–11.9%`, 90-trial 6-DoF counts measure preemption and braking reliability rather than full replanning completion, and randomized disturbance timing without step-progress telemetry remains future work to isolate pure kinematics.
4. **Serving Footprint & Hardware Guardrails**: Recovery remains planner-bounded, 27B deployment uses dual 32 GB GPUs (`23.6 GB` BF16 monitor + `31.1 GB` FP8 planner), and `156.8–229 ms` triggers plus `0.2 s` soft-settle braking depend on joint-limit guardrails.

---

## Citation

If you find **LiveRUA** useful in your research, please cite:

```bibtex
@misc{zhu2026liverua,
  title         = {LiveRUA: Towards Real-Time, Physically Interactive Robot-Use Agents},
  author        = {Zhu, Yixiang and Xu, Chenxi and Xu, Jiangtao and Hu, Yusong and Chen, Xinyu},
  year          = {2026},
  eprint        = {2612.34811},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.34811}
}
```

## License

Released under the [Apache 2.0 License](LICENSE).
