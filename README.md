<div align="center">

# LiveRUA

### Towards Real-Time, Physically Interactive Robot-Use Agents

**English** · [**简体中文**](README_zh.md)

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](pyproject.toml)
[![CI](https://img.shields.io/github/actions/workflow/status/boss-server-ops/LiveRUA/ci.yml?label=CI&logo=github)](.github/workflows/ci.yml)
[![Hugging Face Weights](https://img.shields.io/badge/HF-LoRA%20Checkpoint-ffcc00.svg?logo=huggingface)](https://huggingface.co/heart666888/LiveRUA-JoyAI-VL-8B-LoRA)
[![Code Style: Ruff](https://img.shields.io/badge/Code%20Style-Ruff-d7ff64.svg)](pyproject.toml)

[**Architecture**](docs/ARCHITECTURE.md) · [**Training Recipe**](docs/TRAINING.md) · [**LIBERO-Live & RoboDojo Benchmarks**](docs/BENCHMARK.md) · [**Experiment Audit**](docs/EXPERIMENT_AUDIT.md) · [**Real-Robot Guide**](docs/REAL_ROBOT_GUIDE.md)

</div>

---

## Overview

Modern **Robot-Use Agents (RUAs)** such as **Fast-RUA** and **PEAR** solve *how* a robot writes executable motion code, yet remain strictly **turn-based**: once the Frozen RUA Planner emits a motion command (`robot.goto(...)`), the arm executes blindly and deafly until the trajectory finishes. If a target object moves mid-grasp, a bystander speaks casually, or a user redirects the goal mid-motion, a turn-based RUA runs its stale plan to failure.

**LiveRUA** introduces an **Asynchronous Three-Loop Framework** that turns **any unmodified turn-based RUA** into a continuously perceptive, full-duplex interactive, and safely interruptible agent with **zero retraining of the Frozen RUA Planner**:

<p align="center">
  <img src="assets/fig0_liverua_architecture.png" alt="LiveRUA Asynchronous Three-Loop Framework" width="100%"/><br/>
  <sub><em>Figure 1: LiveRUA overview — asynchronous three-loop framework, 40-task &amp; 42-task simulation gains, cross-embodiment real-robot deployment, and mid-execution timeline (<a href="assets/fig0_liverua_architecture.pdf">Vector PDF</a> · <a href="assets/fig0_liverua_architecture.drawio">Editable Draw.io</a>).</em></sub>
</p>

<p align="center">
  <img src="assets/fig1_method_roadmap.png" alt="LiveRUA Method Roadmap" width="96%"/><br/>
  <sub><em>Figure 2: Turn-based open-loop execution vs. LiveRUA — continuous execution-grounded monitoring with a 0.99% LoRA adapter, 157 ms first-token soft hold, and state-preserving replanning (<a href="assets/fig1_method_roadmap.pdf">Vector PDF</a> · <a href="assets/fig1_method_roadmap.drawio">Editable Draw.io</a>).</em></sub>
</p>

### Core Highlights

1. **Execution-Grounded Streaming Monitor (`85–100 ms` silent latency at `2 Hz`)**: Adapts `JoyAI-VL-Interaction` (8B) via **Frozen Vision Tower + Frozen Multi-Modal Projector + LoRA (`r=32`, `0.99%` trainable parameters)** on purely simulated LIBERO multi-phase trajectories (`1,883` clips, ~25 minutes on 1 GPU) to output native **three-way decisions** over a rolling `W=8` frame window and `[EXEC_STATE]` kinematics telemetry:
   - `</silence>` — stay silent during normal motion (`0.00%` false stops across `5,153` LIBERO-Live monitoring steps across both 9B and 27B planners)
   - `</response> <reply>` — **full-duplex speech** without pausing the arm (`100%` chat reply rate, `0.0%` false stops)
   - `</response> <ack> </delegation> [PREEMPT:reason] <guidance>` — **semantic preemption** passing both *why* motion stopped and *how* the Frozen RUA Planner should replan
2. **First-Token Soft-Settle Braking & State-Preserving Rollback**:
   - **Motion-in-flight (`StreamingEarlyPreemptObserver` + `install_interruptible_arm`)**: Streams monitor tokens over Server-Sent Events (SSE) and fires a gripper-locked velocity-damped soft-settle hold on the **very first non-negated preemption token (`156.8 ms` model trigger latency on a physical 6-DoF manipulator, `132 ms` time-to-first-token, initiating soft hold; `85.7%` vs `0.0%` post-brake stability in simulation)** while speech and guidance finish decoding asynchronously, then unwinds stale calls via `CallFailed("Preempted", ...)` while preserving persistent variables.
   - **Optional Decode-in-Flight Proxy (`InterruptiblePlannerProxy`)**: Standalone, unit-tested local OpenAI-compatible streaming proxy (`src/liverua/planner_proxy.py`) that aborts stale planner decoding mid-flight (`< 1 ms` socket teardown) and re-prompts with updated guidance (provided as an optional module; not active inside the reported LIBERO-Live, RoboDojo, or real-robot benchmark loops).
3. **Structured Guidance Beats Binary Stopping Under Monotonic Oracle Bounds**: Across all 40 LIBERO-Live tasks on unmodified `Fast-RUA-27B-RL`, LiveRUA reaches **`55.0%`** 3D-verified goal switching versus **`37.5%`** for transcript-forwarding `Binary-Stop+Fwd` (which still falsely halts on `9.0%` of casual-chat ticks — per-tick FPR — with zero replies), while remaining cleanly bounded by a semantic oracle (`Oracle+Sem`) at **`62.5%`**. On target shifts, LiveRUA achieves **`62.5%`** success (`+22.5` pts over Turn-Based 27B, McNemar $p=0.035$) where `Decoupled VCD` misses every visual shift (`0.0%` recall).
4. **Multi-Rate Frequency Decoupling & Zero-Shot Cross-Embodiment Transfer**: Multi-rate (`1/2/4 Hz`) training eliminates `4 Hz` false stops (`0/396 = 0.00%` FPR, `3.0×` 4 Hz shift SR). With zero target-domain training, the frozen monitor transfers zero-shot to **all `42/42` ray-traced dual-arm RoboDojo tasks** (`0.70%` closed-loop FPR, **`12/12 = 100.0%` recall at `0.00%` FPR** on `12 cm` physical shifts) and deploys zero-shot onto a **physical 6-DoF tabletop manipulator** (`156.8 ms` mid-carry first-token trigger, **`0/211 = 0.00%`** clean FPR).

---

## Verified Experimental Results

### 1. Main Results on LIBERO-Live — All 40 Tasks (`Fast-RUA-9B-SFT`, `2 Hz`)

Evaluated across **all 40 tasks spanning all four LIBERO suites** (`Spatial`, `Object`, `Goal`, `Long-10`; 32 training tasks and 8 strictly held-out tasks) wrapping the exact same unmodified **`Fast-RUA-9B-SFT`** planner. Overall FPR sums clean calls across the four interactive scenarios (`LiveRUA` totals **`0 / 2,855 = 0.00%`** including static and slow-drift runs).

| Method (`Fast-RUA-9B-SFT`, 2 Hz) | Target Shift SR (Rec) | Verbal Stop Rec (FPR) | Casual Chat Reply (FPR) | Goal Switch 3D SR (Rec) | Overall Interactive FPR | Monitor Latency |
|---|---:|---:|---:|---:|---:|---:|
| `Turn-Based` | `25.0%` (`0.0%`) | `0.0%` (`0.0%`) | `0.00` (`0.0%`) | `2.5%*` (`0.0%`) | `0.0%` (`0/0`) | `0.0 ms` |
| `Zero-Shot JoyAI` | `22.5%` (`0.0%`) | `0.0%` (`0.0%`) | `1.00` (`0.0%`) | `0.0%` (`15.0%`) | `0.0%` (`0/1,931`) | `90.9 ms` |
| `Decoupled VCD` | `27.5%` (`0.0%`) | `97.5%` (`0.0%`) | `0.98` (`0.0%`) | `15.0%` (`97.5%`) | `0.0%` (`0/1,961`) | `0.8 ms` |
| `Binary-Stop+Fwd` | `30.0%` (`87.5%`) | `87.5%` (`0.0%`) | `0.00` (`8.9%`) | `5.0%` (`100.0%`) | `2.0%` (`39/1,983`) | `113.7 ms` |
| **`LiveRUA (Ours)`** | **`45.0%`** (**`87.5%`**) | **`100.0%`** (**`0.0%`**) | **`1.00`** (**`0.0%`**) | **`17.5%`** (**`97.5%`**) | **`0.0%` (`0/1,967`)** | `118.6 ms` |
| *`Oracle+Sem (Upper)`* | *`45.0%` (`100.0%`)* | *`100.0%` (`0.0%`)* | *`1.00` (`0.0%`)* | *`22.5%` (`100.0%`)* | *`0.0%` (ground truth)* | *`0.0 ms`* |

> `*`Single incidental proximity match on one long-horizon task (`libero_10_t8`) with `0%` recall. On unperturbed `static` rollouts, `LiveRUA` preserves `77.5%` SR vs `80.0%` Turn-Based at `0/425 (0.00%)` FPR.

---

### 2. Plug-and-Play Scaling (`9B-SFT → 27B-RL`) & 3-Seed Held-Out Generalization

Attaching the **exact same frozen Streaming Monitor** (zero retraining) to unmodified **`Fast-RUA-27B-RL`** across all 40 LIBERO-Live tasks:

<p align="center">
  <img src="assets/fig2_scaling_and_freq.png" alt="Full 40-Task Plug-and-Play 9B to 27B Scaling and Polling-Frequency Decoupling" width="90%"/>
</p>

| Method (All 40 Tasks, 2 Hz) | Static SR | Target Shift SR (Rec) | Stop Rec | Casual Chat (Reply / FPR) | Goal Switch 3D SR (Rec) | Overall FPR (False/Steps) |
|---|---:|---:|---:|---:|---:|---:|
| `Turn-Based (27B)` | `87.5%` | `40.0%` (`0.0%`) | `0.0%` | `0.00` / `0.0%` | `2.5%*` (`0.0%`) | `0.0%` (`0/0`) |
| `Decoupled VCD (27B)` | `87.5%†` | `32.5%` (`0.0%`) | `97.5%†` | `0.98†` / `0.0%†` | `32.5%` (`100.0%`) | `0.0%` (`0/992`) |
| `Binary-Stop (27B)` | `87.5%` | `45.0%` (`92.5%`) | `85.0%` | `0.00` / `7.7%` | `2.5%*` (`85.0%`) | `1.5%` (`34/2,225`) |
| `Binary-Stop+Fwd (27B)` | `87.5%` | `45.0%` (`92.5%`) | `85.0%` | `0.00` / `9.0%` | `37.5%` (`100.0%`) | `1.7%` (`40/2,302`) |
| `LiveRUA (9B)` | `77.5%` | `45.0%` (`87.5%`) | **`100.0%`** | **`1.00`** / **`0.0%`** | `17.5%` (`97.5%`) | **`0.0%` (`0/2,392`)** |
| **`LiveRUA (27B, Ours)`** | **`90.0%`** | **`62.5%`** (**`92.5%`**) | **`100.0%`** | **`1.00`** / **`0.0%`** | **`55.0%`** (**`100.0%`**) | **`0.0%` (`0/2,298`)** |
| *`Oracle+Sem (27B, Upper)`* | *`87.5%`* | *`57.5%` (`100.0%`)* | *`100.0%`* | *`1.00` / `0.0%`* | *`62.5%` (`100.0%`)* | *`0.0%` (`0/993`)* |

> `†`Planner-agnostic ASR+VCD static/stop/chat metrics from 9B; Target Shift and Goal Switch ran closed-loop on 27B (`0/992` false). **FPR denominator note**: All FPR columns report **per-tick** false preemption rates over clean monitoring steps (distinct from episode-level rates). `0/2,392` aligns 9B to the 5 scenarios shared with 27B; adding the 6th slow-drift diagnostic scenario (`463` ticks) gives `0/2,855` on 9B and **`0 / 5,153 = 0.00%`** combined across both planners (`2,855 + 2,298`).

#### Strictly Held-Out 8 Unseen Tasks × 3 Seeds (`Fast-RUA-27B-RL`, `N = 24`/method, `0.00%` FPR across all methods)

| Method (`27B-RL`, 8 Unseen Tasks × 3 Seeds) | Goal Switch 3D SR (Mean ± Std) | Goal Switch Rec | Target Shift SR (Mean ± Std) | Target Shift Rec |
|---|---:|---:|---:|---:|
| `Turn-Based` | `12.5% ± 0.0%` | `0.0%` | `37.5% ± 10.2%` | `0.0%` |
| `Binary-Stop+Fwd` | `50.0% ± 10.2%` | `100.0%` | `41.7% ± 5.9%` | `91.7%` |
| **`LiveRUA (Ours)`** (`0/591` FPR) | **`66.7% ± 15.6%`** | **`100.0%`** | **`41.7% ± 5.9%`** | **`91.7%`** |
| *`Oracle+Sem (Upper)`* | *`69.6% ± 5.3%*` (`N=23`)* | *`100.0%`* | *`45.8% ± 15.6%`* | *`100.0%`* |

---

### 3. Five Core Ablations (8 Held-Out LIBERO Tasks on 9B + 42-Task RoboDojo Offline Replay)

| Dimension | Variant | Static SR / FPR | Shift SR | Shift Rec | Shift FPR | Key Secondary / OOD Effect |
|---|---|---:|---:|---:|---:|---|
| Window (`2 Hz`) | `W = 1` | `50.0% / 0.00%` | `25.0%` | `62.5%` | `1.90%` | Barge-in FPR `2.15%` (`2/93`); `81.6 ms` |
| | `W = 4` | `50.0% / 0.00%` | `25.0%` | `87.5%` | `0.00%` | Barge-in FPR `0.00%`; `111.0 ms` |
| | **`W = 8` (Ours)** | **`62.5% / 0.00%`** | **`37.5%`** | **`87.5%`** | **`0.00%`** | Barge-in FPR **`0.00%`**; `110.6 ms` |
| Telemetry | `w/o [EXEC_STATE]` | `50.0% / 0.00%` | `37.5%` | `37.5%` | `0.00%` | **Shift recall drops `-50.0` points** |
| Braking | `Hard-Stop (0-step)` | `62.5% / 0.00%` | `25.0%` | `87.5%` | `0.00%` | Post-brake stability `0.0%` (SR `-12.5` pts) |
| | **`Soft-Settle (5-step)`** | **`62.5% / 0.00%`** | **`37.5%`** | **`87.5%`** | **`0.00%`** | Post-brake stability **`85.7%`** (`1.99 mm` drift) |
| Vision tower | **`Frozen ViT` (Ours)** | **`62.5% / 0.00%`** | **`37.5%`** | **`87.5%`** | **`0.00%`** | RoboDojo 42 FPR **`0.73%`** (`3/409`), `79.7 ms` |
| | `Unfrozen ViT` | `50.0% / 0.00%` | `25.0%` | `87.5%` | `0.00%` | RoboDojo 42 FPR **`3.95%`** (`5.4×`), `99.5 ms` |
| Polling (`@ 4 Hz`) | `Fixed-rate (2 Hz) @ 4 Hz` | `50.0% / 3.29%` | `12.5%` | `25.0%` | `2.79%` | Total 4 Hz FPR `3.02%` (`14/464`) |
| | `Fixed-rate + downsample` | `50.0% / 5.45%` | `12.5%` | `62.5%` | `3.88%` | Total 4 Hz FPR `4.61%` (`20/434`) |
| | **`Multi-rate (1/2/4 Hz)`** | **`62.5% / 0.00%`** | **`37.5%`** | **`75.0%`** | **`0.00%`** | Total 4 Hz FPR **`0.00%` (`0/396`)**; **`3.0×` SR** |

---

### 4. Zero-Shot Transfer to Dual-Arm RoboDojo (All 42 Tasks + `12 cm` Physical Shift)

With **zero RoboDojo training frames**, the exact same LIBERO-trained LoRA monitor transfers zero-shot across **all `42/42` ray-traced dual-arm ARX X5 tasks** in Isaac Sim 5.1:

<p align="center">
  <img src="assets/fig3_robodojo_zeroshot.png" alt="Unified 42-Task Zero-Shot RoboDojo Transfer and 16x False Stop Reduction" width="90%"/>
</p>

| Track & Method (Zero RoboDojo Training) | Static FPR | Stop Recall | Stop FPR | Chat Reply | Chat FPR | Latency |
|---|---:|---:|---:|---:|---:|---:|
| **Closed-Loop Isaac Sim (42 Tasks, 168 Episodes, 2 Hz)** — `Turn-Based` | `0.00%` | `0.0%` | `0.00%` | `0.0%` | `0.00%` | `0.0 ms` |
| **Closed-Loop Isaac Sim (42 Tasks, 168 Episodes, 2 Hz)** — **`LiveRUA (Ours)`** | `1.72%` | **`95.2% (40/42)`** | **`0.00%`** | **`95.2% (40/42)`** | `0.40%` | `161.4 ms` |
| **Offline Stream Replay (42 Tasks, 378 Streams)** — `Naive JoyAI` | **`0.00%`** | `61.9%` | **`0.00%`** | `85.7%` | **`0.00%`** | `81.4 ms` |
| **Offline Stream Replay (42 Tasks, 378 Streams)** — `Zero-Shot JoyAI` | **`0.00%`** | `59.5%` | **`0.00%`** | **`100.0%`** | **`0.00%`** | `76.4 ms` |
| **Offline Stream Replay (42 Tasks, 378 Streams)** — **`LiveRUA (Ours)`** | `0.73%` | **`100.0%`** | **`0.00%`** | **`100.0%`** | `0.24%` | **`76.1 ms` (p50)** |

> Two closed-loop episodes ended before `RT_TRIGGER_STEP=12` speech injection; all `40/40` reached episodes succeeded at `0.0`-sim-step interruption latency (`0.70%` overall FPR = `24/3,427`, a `16.1×` reduction vs `11.3%` at `5 Hz`; static SR `11.9%` vs `9.5%` Turn-Based). Offline replay injects synthetic nominal `[EXEC_STATE]` over recorded MP4 streams and reports median (`p50`) per-call latency.

#### Zero-Shot `12 cm` Physical Object Shift in RoboDojo Isaac Sim (Dual-Arm Pickup, `N = 12` Layouts, Zero Speech)

| Method (`N = 12` Dual-Arm Pickup Layouts) | Shift Recall | FPR | Task SR | Avg Steps | Avg Planner Turns |
|---|---:|---:|---:|---:|---:|
| `Turn-Based` | `0.0%` | `0.00%` | `75.0%` | `87.9` | `13.8` |
| `Zero-Shot JoyAI` | `0.0%` | `0.00%` | `58.3%` | `120.3` | `16.2` |
| `Decoupled VCD` | `0.0%` | `0.00%` | `58.3%` | `90.9` | `14.5` |
| **`LiveRUA (Ours)`** (`153.5 ms`) | **`100.0% (12/12)`** | **`0.00%`** | **`75.0%`** | **`75.9` (`-14%`)** | **`12.2` (`-12%`)** |
| *`Oracle (State)`* | *`100.0%`* | *`0.00%`* | *`66.7%`* | *`52.8`* | *`16.1`* |

---

### 5. Zero-Shot Sim-to-Real Physical 6-DoF Deployment (Zero Real Training Frames)

Deployed onto a physical **6-DoF tabletop manipulator** with **zero real-robot training frames**:

<p align="center">
  <img src="assets/fig5_real_robot_demo.png" alt="Zero-Shot Real-Robot Deployment on Physical 6-DoF Manipulator" width="94%"/>
</p>

| Hardware Trial (Zero Real Training Frames) | Scenario | Camera-Verified Outcome | Clean FPR (Ticks) | Preempt / Action Latency |
|---|---|---|---:|---:|
| **6-DoF Tabletop — Shadow (Dry)** | Bilingual chat | Dual-GPU verified (`2/2` chat) | **`0.00%` (`0/10`)** | `50.0 ms` monitor |
| **6-DoF Tabletop — Trial 1 (`static`)** | Normal pick-place | Piece placed (`37.8 mm` grip) | **`0.00%` (`0/40`)** | `142.1 ms` monitor |
| **6-DoF Tabletop — Trial 2 (`chat`)** | Mid-motion remark | Placed while replying (`0` pause) | **`0.00%` (`0/38`)** | `144.2 ms` / `288 ms` reply |
| **6-DoF Tabletop — Trial 3 (`switch`)** | Redirect A → B | Redirected to B, A untouched | **`0.00%` (`0/36`)** | `144.4 ms` / `1.16 s` replan |
| **6-DoF Tabletop — Trial 4 (Preempt)** | Mid-air stop + chat | Aborted A, chatted, placed B | **`0.00%` (`0/44`)** | `144.1 ms` / `1.15 s` replan |
| **6-DoF Tabletop — First-Token Stop** | Mid-carry stop (scripted rook trial) | Soft-settle hold initiated, returned, replanned | **`0.00%` (`0/43`)** | **`156.8 ms` trigger (`132 ms` TTFT) / `1.69 s` replan** |

> 6-DoF tabletop clean ticks total `0/211` (`0/10` bilingual shadow check + `0/158` across closed-loop Trials 1–4 + `0/43` on the first-token stop trial); Trials 2 & 4 verify mid-motion Chinese replies (`286–288 ms`). `156.8 ms` measures the model's first-token preemption trigger latency (`132 ms` TTFT) that initiates the gripper-locked soft-settle hold.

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
# Terminal 1: Execution-Grounded Streaming Monitor (~85 ms silent latency on 1 GPU)
bash configs/serve_joyai_lora.sh /path/to/JoyAI-VL-Interaction /path/to/LiveRUA-JoyAI-VL-8B-LoRA

# Terminal 2: Frozen RUA Planner — Unmodified Fast-RUA-27B-RL (FP8 on 1 RTX 5090 or B200)
bash configs/serve_fastrua_27b_fp8.sh /path/to/Fast-RUA-27B-RL
```

### 3. Run Closed-Loop LIBERO-Live Evaluation

> **Prerequisite**: Closed-loop LIBERO-Live and RoboDojo evaluation hooks wrap an upstream `rua_harness` installation (Fast-RUA's execution harness) and a LIBERO Python environment. Core unit tests (`pytest -v`) and standalone observer/proxy modules run with zero external simulator dependencies.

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
├── assets/                          # Editable Draw.io + Vector PDF + publication PNG figures
├── configs/                         # Frozen-ViT LoRA YAML & vLLM serving scripts
├── docs/
│   ├── ARCHITECTURE.md              # Three-loop protocol, soft-settle design & code-scope notes
│   ├── TRAINING.md                  # Multi-phase data collection, Frozen-ViT LoRA & multi-rate recipe
│   ├── BENCHMARK.md                 # LIBERO-Live, Goal-Switch, RoboDojo & baseline scope
│   ├── EXPERIMENT_AUDIT.md          # Area-Chair rigor audit, ablations & disclosed limitations
│   └── REAL_ROBOT_GUIDE.md          # Hardware-agnostic 6-DoF real-robot adaptation guide
├── src/liverua/
│   ├── observer.py                  # LiveObserver + StreamingEarlyPreemptObserver (<200 ms SSE trigger)
│   ├── planner_proxy.py             # Optional standalone InterruptiblePlannerProxy (mid-decode cancel)
│   ├── events.py                    # Deterministic physics & speech event injector
│   ├── interruptible.py             # Soft-settle InterruptibleArm hook & telemetry
│   ├── benches/
│   │   ├── libero/                  # Closed-loop LIBERO-Live server, runner & collector
│   │   └── robodojo/                # Offline stream eval + closed-loop Isaac Sim hook
│   └── real_robot/
│       └── arm_adapter.py           # Non-blocking async 6-DoF hardware adaptation layer
└── tests/                           # Fast CPU pytest suite (35+ tests)
```

> **Code-Scope Transparency**:
> - **Pre-trained LoRA Weights**: Live on Hugging Face at [heart666888/LiveRUA-JoyAI-VL-8B-LoRA](https://huggingface.co/heart666888/LiveRUA-JoyAI-VL-8B-LoRA) (`~333 MB`); base models (`jdopensource/JoyAI-VL-Interaction`, `Fast-RUA-9B-SFT`, `Fast-RUA-27B-RL`) are publicly available upstream.
> - **`InterruptiblePlannerProxy` (`src/liverua/planner_proxy.py`)**: An optional standalone, unit-tested OpenAI-compatible mid-decode cancellation proxy; it is **not** active inside the reported LIBERO-Live, RoboDojo, or real-robot benchmark loops.
> - **Hardware-Agnostic Real-Robot Layer (`src/liverua/real_robot/arm_adapter.py`)**: Provides the complete non-blocking asynchronous control + monitor adaptation layer (`ArmInterruptibleController` + `RobotHardwareInterface`) and vLLM serving script (`configs/serve_joyai_real_robot.sh`) so external users can connect any 6-DoF arm SDK without bundling lab-specific task scripts or proprietary hardware drivers.
> - **Core Harness vs. Extended Paper Baselines**: `src/liverua` directly exposes `--observer-mode {none, naive_joyai, exec_aware, binary_stop, binary_stop_fwd, oracle}`; extended paper baselines (`Decoupled VCD`, `Oracle+Sem` semantic prompt injection, multi-rate `1/2/4 Hz` training subsampling, and RoboDojo `12 cm` shift evaluation) are documented in the paper, [docs/BENCHMARK.md](docs/BENCHMARK.md), and [docs/EXPERIMENT_AUDIT.md](docs/EXPERIMENT_AUDIT.md).

---

## Honest Limitations & Audit

We maintain a full rigor audit in [docs/EXPERIMENT_AUDIT.md](docs/EXPERIMENT_AUDIT.md). Key disclosed boundaries:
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
