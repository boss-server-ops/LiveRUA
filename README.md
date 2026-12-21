<div align="center">

# LiveRUA

### Towards Real-Time, Physically Interactive Robot-Use Agents

**English** · [**简体中文**](README_zh.md)

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](pyproject.toml)
[![CI](https://img.shields.io/github/actions/workflow/status/boss-server-ops/LiveRUA/ci.yml?label=CI&logo=github)](.github/workflows/ci.yml)
[![Hugging Face Weights](https://img.shields.io/badge/HF-LoRA%20Checkpoint-ffcc00.svg?logo=huggingface)](https://huggingface.co/heart666888/LiveRUA-JoyAI-VL-8B-LoRA)
[![Demo Videos](https://img.shields.io/badge/Demos-Full%20HD%20MP4s%20(v1.0--demos)-2ea44f.svg)](https://github.com/boss-server-ops/LiveRUA/releases/tag/v1.0-demos)
[![Code Style: Ruff](https://img.shields.io/badge/Code%20Style-Ruff-d7ff64.svg)](pyproject.toml)

[**Real-Robot Demos**](#demos) · [**Architecture**](docs/ARCHITECTURE.md) · [**Training Recipe**](docs/TRAINING.md) · [**Benchmarks**](docs/BENCHMARK.md) · [**Reproducibility**](docs/REPRODUCIBILITY.md) · [**Real-Robot Guide**](docs/REAL_ROBOT_GUIDE.md)

</div>

---

## Overview

Modern **Robot-Use Agents (RUAs)** such as **Fast-RUA** and **PEAR** solve *how* a robot writes executable motion code, yet remain strictly **turn-based**: once the Frozen RUA Planner emits a motion command (`robot.goto(...)`), the arm executes blindly and deafly until the trajectory finishes. If a target object moves mid-grasp, a bystander speaks casually, or a user redirects the goal mid-motion, a turn-based RUA runs its stale plan to failure.

**LiveRUA** introduces an **Asynchronous Three-Loop Framework** that turns **any unmodified turn-based RUA** into a continuously perceptive, full-duplex interactive, and safely interruptible agent with **zero retraining of the Frozen RUA Planner**:

<p align="center">
  <img src="assets/fig0_liverua_architecture.png" alt="LiveRUA Asynchronous Three-Loop Framework" width="100%"/><br/>
  <sub><em>Figure 1: LiveRUA overview — asynchronous three-loop framework, 40-task LIBERO-Live (3-seed 27B) &amp; 42-task RoboDojo gains, zero-shot 6-DoF real-robot deployment, and mid-execution timeline (<a href="assets/fig0_liverua_architecture.pdf">Vector PDF</a> · <a href="assets/fig0_liverua_architecture.drawio">Editable Draw.io</a>).</em></sub>
</p>

<p align="center">
  <img src="assets/fig1_method_roadmap.png" alt="LiveRUA Method Roadmap" width="96%"/><br/>
  <sub><em>Figure 2: Turn-based open-loop execution vs. LiveRUA — continuous execution-grounded monitoring (0.99% Frozen-ViT LoRA), 156.8 ms first-token soft hold, and state-preserving replanning (<a href="assets/fig1_method_roadmap.pdf">Vector PDF</a> · <a href="assets/fig1_method_roadmap.drawio">Editable Draw.io</a>).</em></sub>
</p>

### Core Highlights

1. **Decoupled Execution-Grounded Streaming Monitor (`87.8 ms` median latency, fastest of 11 models)**: Adapts `JoyAI-VL-Interaction` (8B) via **Frozen Vision Tower + Frozen Multi-Modal Projector + LoRA (`r=32`, `0.99%` trainable parameters)** on purely simulated LIBERO multi-phase trajectories (`1,883` clips, ~25 minutes on 1 GPU). Conditioned on a rolling `W=8` frame window and `[EXEC_STATE]` kinematics telemetry, it outputs native **three-way decisions**:
   - `</silence>` — stay silent during normal motion (**`0 / 7,911 = 0.0%` false stops** across all `680` combined 9B+27B LIBERO-Live episodes)
   - `</response> <reply>` — **full-duplex speech** without pausing the arm (`100%` chat reply rate, `0.0%` false stops)
   - `</response> <ack> </delegation> [PREEMPT:reason] <guidance>` — **semantic preemption** passing both *why* motion stopped and *how* the Frozen RUA Planner should replan
   - Outperforms zero-shot VLMs up to 32B (`+68.1 pp` stop recall over zero-shot JoyAI-8B; `0.9382` Macro-F1; `0.09%` offline FPR) while avoiding the unified single-model capacity–latency–syntax conflict (7B full fine-tuning caps Python AST at `39.1%`; 27B restores `100%` AST at `2.4×` slower `332.4 ms` and `1.16%` FPR).
2. **First-Token Soft-Settle Braking & State-Preserving Rollback**: Streams monitor tokens over Server-Sent Events (SSE) (`StreamingEarlyPreemptObserver` + `install_interruptible_arm`) and initiates a gripper-locked velocity-damped soft-settle hold (`85.7%` shift / `78.1%` goal-switch post-halt physical stability within `2.6 mm` drift vs. `0.0%` hard-stop) while speech and `<guidance>` finish decoding asynchronously, then unwinds stale calls via `CallFailed("Preempted", ...)` while preserving persistent variables. Supports `strict_tag_only=True` (structural `</delegation>` / `[PREEMPT:` tags only) or optional negated-safe early lexical triggering (`132 ms` TTFT, `156.8 ms` trigger on 6-DoF hardware).
3. **Zero-Retrain Plug-and-Play Scaling (`9B → 27B`)**: Attaching the exact same frozen monitor to unmodified `Fast-RUA-27B-RL` across 40 LIBERO-Live tasks (`3` seeds, `N=120`/cell) lifts Target Shift to **`54.2 ± 6.2%`** (`+19.2 pp` vs Open-Loop, $p=1.9\times 10^{-4}$; `+16.7 pp` vs `Binary-Stop+Fwd`) and scales 3D Goal Switch **`3.2×`** over 9B to **`55.8 ± 3.1%`** (`+53.3 pp` vs Open-Loop, $p=1.1\times 10^{-19}$; `+17.5 pp` vs `Binary-Stop+Fwd`), matching `Oracle+Sem` (`66.7%`) on the 8 unseen tasks (`66.7 ± 15.6%`, `0/828` FPR).
4. **Zero-Shot Cross-Embodiment & Physical Sim-to-Real Transfer**: With zero target-domain training frames, the monitor transfers zero-shot to **all `42/42` ray-traced dual-arm RoboDojo tasks** (`0.70%` FPR across `3,427` ticks, `16.1×` reduction from 5 Hz → 2 Hz; `40/40 = 100%` verbal recall; `12/12 = 100%` recall on `12 cm` physical shifts) and deploys zero-shot onto a **physical 6-DoF tabletop manipulator** (**`90/90 = 100%`** interrupt/redirect success, **`60/60 = 100%`** zero-drop / zero-spill soft-settle safety, **`0/90 = 0%`** false stops).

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
      <sub>Mid-pour halt in <code>229 ms</code> with <strong>zero spilled beans</strong> &amp; <code>0/34</code> FPR (<code>30/30</code> trials).</sub><br/>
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

> `N/A (no planner)`: standalone zero-shot VLM baselines are not trained to emit RUA action code. `*Qwen3-VL-32B-Instruct` exhibits heavy tail latency (`p90 = 2.48 s`). `†`Measured on `48/64` completed runs; `Omni-RUA-7B-Audio-S2` achieves `98.11%` acc / `0.9512` Macro-F1 / `0.18%` FPR directly from raw 16 kHz `.wav` audio + RGB with **zero external ASR**. Across `132` closed-loop runs on `1× RTX 5090`, unified 7B–9B models held `0/1,109` (`0.00%`) FPR (`135–198 ms`) with `87.5%` shift and `100%` switch recall, but collapsed to `37.5%` static and `0.0%` switch completion without replanning data—whereas decoupled **`LiveRUA`** hits the fastest latency of all 11 models (`87.8 ms`) with **zero planner degradation**.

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

> `*`On one long-horizon task, the switched goal overlaps the original target zone so open-loop passes without replanning. `N/A (no event)` / `N/A (not run)`: ground-truth `Oracle+Sem` fires zero triggers on unperturbed static rollouts, and 9B `Binary-Stop+Fwd` was evaluated on the 4 interactive tracks; `N/A (not logged)`: 27B `Binary-Stop+Fwd` shares the same 8B LoRA monitor backend (`~113.5 ms`). `†`1-seed Casual Chat incurs `40/445` (`9.0%`) false stops for `Binary-Stop+Fwd`. `‡`Matched 3-seed FPR across the 360 Static, Shift, and Switch episodes (`0/4,177` for LiveRUA); including 1-seed Stop & Chat yields **`0/5,056` on 27B**, and combining all 680 9B+27B episodes (`240` on 9B with `0/2,855` + `440` on 27B with `0/5,056`) yields **`0 / 7,911 (0.0% FPR)`**. On 9B, LiveRUA (`17.5%` overall, `37.5%` unseen) beats `Stop-Only Oracle` (`5.0%`) by `3.5×`; on 27B, LiveRUA gains `+19.2 pp` on Target Shift ($p=1.9\times 10^{-4}$ vs Open-Loop; `+16.7 pp` vs Binary-Stop+Fwd, $p=8.2\times 10^{-4}$) and `+53.3 pp` on Goal Switch ($p=1.1\times 10^{-19}$ vs Open-Loop; `+17.5 pp` vs Binary-Stop+Fwd, $p=1.9\times 10^{-4}$).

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
| Braking | `Hard-Stop (0-step)` | `N/A (no halt)` | `35.0%` | `90.0%` | `0.00%` | **`0.0%` post-halt stability** (`42.5%` GS, $p=0.727$ vs Ours) |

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

| Zero-Shot Real-Robot Task (Live Event) | Interrupt / Redirect Success | Soft-Settle Safety | False Stops |
|---|---:|---:|---:|
| **Tabletop Chess** (mid-carry voice stop + rollback) | **`30/30`** | **`30/30`** (no drop) | **`0/30`** |
| **Coffee Scooping** (mid-pour redirect) | **`30/30`** | **`30/30`** (no spill) | **`0/30`** |
| **Block Sorting** (mid-execution shape→color rule switch) | **`30/30`** | `N/A (empty-arm)` | **`0/30`** |
| **Overall (90 Trials, Zero Real Training Frames)** | **`90/90 (100%)`** | **`60/60 (100%)`** | **`0/90 (0%)`** |

> `N/A (empty-arm)`: mid-air drop/spill soft-settle check does not apply when the rule switch triggers during empty-arm motion.

#### Instrumented SSE Latency & Per-Tick FPR Breakdown

| Instrumented Hardware Run | Live Scenario | Verified Physical Outcome | Clean FPR (Ticks) | Latency |
|---|---|---|---:|---:|
| **Tabletop Chess — Shadow + Trials 1–4** | Static, bilingual chat, redirect, mid-air preempt + chat | `2/2` bilingual chat, `286–288 ms` mid-carry ZH replies, `1.15–1.16 s` replans | **`0.00%` (`0/168`)** | `50.0–144.4 ms` monitor |
| **Tabletop Chess — First-Token Stop** | Mid-carry voice stop | `0.2 s` gripper-locked soft-settle hold, safe return, replan | **`0.00%` (`0/43`)** | **`132 ms` TTFT / `156.8 ms` hold** (`1.69 s` rollback) |
| **Coffee Scooping — Mid-Pour Redirect** | Mid-pour verbal redirection | Smooth soft-settle stop with **zero spilled beans** | **`0.00%` (`0/34`)** | **`229 ms` mid-pour hold** |
| **Block Sorting — Rule Switch** | Live shape→color switch | Basket recovery & **`6/6` grasps** | **`0.00%`** | Full-duplex `2 Hz` loop |

> Across the 6 instrumented Tabletop Chess runs, clean per-tick FPR is **`0/211 (0.00%)`** (`0/10` shadow + `0/158` Trials 1–4 + `0/43` first-token stop), with `156.8 ms` first-token soft-settle triggering `~6.5×` faster than full response decoding.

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
└── tests/                           # Fast CPU pytest suite (35 unit tests)
```

> **Code-Scope Transparency**:
> - **Pre-trained LoRA Weights**: Live on Hugging Face at [heart666888/LiveRUA-JoyAI-VL-8B-LoRA](https://huggingface.co/heart666888/LiveRUA-JoyAI-VL-8B-LoRA) (`~333 MB`); base models (`jdopensource/JoyAI-VL-Interaction`, `Fast-RUA-9B-SFT`, `Fast-RUA-27B-RL`) are publicly available upstream.
> - **Implemented Baselines & External Dependency**: `src/liverua` directly implements all 8 `--observer-mode` choices (`none`, `naive_joyai`, `exec_aware`, `binary_stop`, `binary_stop_fwd`, `decoupled_vcd`, `oracle`, `oracle_sem`), multi-rate `--hz` / `--hz-choices` collection (`collector.py`), RoboDojo `12 cm` shift evaluation (`benches/robodojo/eval_shift.py`), and a clean hardware-agnostic `RobotHardwareInterface` + `ArmInterruptibleController` (plus optional `PiperHardwareInterface` via `piper_sdk`). Closed-loop LIBERO execution requires installing upstream `rua_harness` (from Fast-RUA) separately.
> - **Optional Standalone Utility (`src/liverua/planner_proxy.py`)**: Provided solely as an optional, unit-tested standalone OpenAI-compatible mid-decode cancellation utility; it is **not** active inside any reported LIBERO-Live, RoboDojo, or real-robot benchmark loop.

---

## Honest Limitations & Audit

Split definitions, multi-seed statistics, and known failure modes are documented in [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md). Key disclosed boundaries:
1. **Slow Continuous Object Drift (`0.045–0.08 m/s`)**: Discrete `384×384` RGB polling under arm ego-motion yields only `12.5%` and `0.0%` recall even with multi-rate training; conditioning the Streaming Monitor on lightweight point tracks or optical flow is a direct remedy.
2. **Multi-Rate vs. Drift Oversampling Tradeoff**: Pure `1/2/4 Hz` multi-rate training removes `4 Hz` false stops cleanly (`0/396 = 0.00%` FPR), whereas pairing it with aggressive `2×` slow-drift oversampling degrades out-of-distribution RoboDojo static FPR (`0.73% → 3.10%`).
3. **Frozen Planner Ceiling & Hardware Guardrails**: Recovery remains bounded by the frozen planner's spatial reasoning capacity, and sub-200 ms physical triggers depend on damped, joint-clamped low-level guardrails.

---

## Citation

If you find **LiveRUA** useful in your research, please cite:

```bibtex
@misc{zhu2026liverua,
  title  = {LiveRUA: Towards Real-Time, Physically Interactive Robot-Use Agents},
  author = {Zhu, Yixiang and Xu, Chenxi and Xu, Jiangtao and Hu, Yusong and Chen, Xinyu},
  year   = {2026},
  url    = {https://github.com/boss-server-ops/LiveRUA}
}
```

## License

Released under the [Apache 2.0 License](LICENSE).
