<div align="center">

# LiveRUA

### 迈向实时物理交互的机器人使用智能体（Towards Real-Time, Physically Interactive Robot-Use Agents）

[**English**](README.md) · **简体中文**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](pyproject.toml)
[![CI](https://img.shields.io/github/actions/workflow/status/boss-server-ops/LiveRUA/ci.yml?label=CI&logo=github)](.github/workflows/ci.yml)
[![Hugging Face Weights](https://img.shields.io/badge/HF-LoRA%20Checkpoint-ffcc00.svg?logo=huggingface)](https://huggingface.co/heart666888/LiveRUA-JoyAI-VL-8B-LoRA)
[![Code Style: Ruff](https://img.shields.io/badge/Code%20Style-Ruff-d7ff64.svg)](pyproject.toml)

[**系统架构 (EN)**](docs/ARCHITECTURE.md) · [**训练配方 (EN)**](docs/TRAINING.md) · [**LIBERO-Live 与 RoboDojo 基准 (EN)**](docs/BENCHMARK.md) · [**复现说明与局限性 (EN)**](docs/REPRODUCIBILITY.md) · [**真机适配指南 (EN)**](docs/REAL_ROBOT_GUIDE.md)

</div>

---

## 项目概览

以 **Fast-RUA** 和 **PEAR** 为代表的现代**机器人使用智能体（Robot-Use Agents, RUAs）**已经解决了机器人*如何生成可执行运动代码*的问题，但它们在执行机制上依然受限于严格的**回合制（Turn-Based）**范式：一旦回合制 RUA 规划器输出一条运动指令（如 `robot.goto(...)`），机械臂便会在视觉与听觉均失联的状态下“又盲又聋”地执行完整段轨迹。如果在抓取途中目标发生移动、旁人插话闲聊，或用户临时更改指令目标，回合制 RUA 只能继续跑完过时轨迹直至失败。

**LiveRUA** 提出了一种**异步三环框架（Asynchronous Three-Loop Framework）**，无需对冻结 RUA 规划器进行任何重新训练，即可将**任意原生回合制 RUA**无缝升级为具备持续感知、全双工实时语音交互与安全可中断执行能力的活体智能体：

<p align="center">
  <img src="assets/fig0_liverua_architecture.png" alt="LiveRUA 异步三环总体架构图" width="100%"/><br/>
  <sub><em>图 1：LiveRUA 总体概览——异步三环架构、40 任务仿真与 42 任务零样本迁移提升、跨本体实体真机部署，以及执行中实时响应时间轴（<a href="assets/fig0_liverua_architecture.pdf">矢量 PDF</a> · <a href="assets/fig0_liverua_architecture.drawio">Draw.io 源文件</a>）。</em></sub>
</p>

<p align="center">
  <img src="assets/fig1_method_roadmap.png" alt="LiveRUA 方法对比与技术路线图" width="96%"/><br/>
  <sub><em>图 2：回合制开环执行与 LiveRUA 对比——持续执行感知流式监控（0.99% LoRA）、157 ms 首 Token 软保持及状态保留重规划闭环（<a href="assets/fig1_method_roadmap.pdf">矢量 PDF</a> · <a href="assets/fig1_method_roadmap.drawio">Draw.io 源文件</a>）。</em></sub>
</p>

### 核心亮点

1. **执行感知流式监控器（`2 Hz` 下静默延迟 `85–100 ms`）**：基于 `JoyAI-VL-Interaction`（8B）底座，冻结视觉编码器（Frozen ViT）与多模态投影层（Frozen Multi-Modal Projector），仅通过纯仿真 LIBERO 多阶段轨迹微调 **LoRA（`r=32`，可训练参数仅占 `0.99%`）**（`1,883` 条样本，单卡约 `25` 分钟），结合 `W=8` 帧滑动窗与 `[EXEC_STATE]` 运动学遥测原生输出**三路实时决策**：
   - `</silence>` —— 正常运动期保持静默（跨 9B 与 27B 规划器合计 `0 / 5,153 = 0.00%` 误停）
   - `</response> <reply>` —— **全双工语音回复**：不停臂的同时自然回复闲聊（`100%` 回复率，`0.0%` 误停）
   - `</response> <ack> </delegation> [PREEMPT:reason] <guidance>` —— **语义抢占与重规划委派**：同时传递中断原因与可供冻结 RUA 规划器参考的纠偏语义引导（`<guidance>`）
2. **首 Token 软着陆制动与状态保留回退**：
   - **运动执行期（`StreamingEarlyPreemptObserver` + `install_interruptible_arm`）**：通过 Server-Sent Events（SSE）逐 Token 流式监听流式监控器，一旦捕获**首个非否定抢占 Token** 立即下发保夹持力的速度阻尼软保持（在**实体 6 自由度桌面机械臂上模型首 Token 触发延迟仅需 `156.8 ms`，TTFT `132 ms`**，立即启动软保持制动；仿真中将制动后臂体稳定性从 `0.0%` 提升至 `85.7%`），同时异步完成语音与 `<guidance>` 解码，随后抛出 `CallFailed("Preempted", ...)` 优雅回退失效语句并保留已定义变量。
   - **可选解码期流式取消代理（`InterruptiblePlannerProxy`）**：独立、经单元测试验证的本地 OpenAI 兼容流式代理（`src/liverua/planner_proxy.py`），可在规划器生成代码半途毫秒级断开 stale 请求（`< 1 ms` socket teardown）并带上最新语义引导重采样（作为可选库组件提供，未在论文汇报的 LIBERO-Live / RoboDojo / 真机评测闭环中默认启用）。
3. **结构化语义引导显著优于二值急停**：在全部 40 个 LIBERO-Live 任务上搭配原生未改动的 `Fast-RUA-27B-RL`，LiveRUA 在 3D 验证目标切换上达到 **`55.0%`**，较透传原始人类转写文本的 `Binary-Stop+Fwd`（`37.5%`，且在闲聊场景中仍有 `9.0%` 逐监控步误停且零回复）高出 **`+17.5` 个百分点**，语义真值参考上界 `Oracle+Sem` 为 **`62.5%`**（注：单种子 `N=40` 存在 `±2–5%` 规划器采样波动，详见 [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md)）。在目标突移任务上，LiveRUA 达到 **`62.5%`**（超越 Turn-Based 27B `+22.5` pts，McNemar $p=0.035$），而解耦视觉变化检测 `Decoupled VCD` 漏检全部视觉位移（`0.0%` 召回）。
4. **多频率解耦训练与跨本体零样本迁移**：多频率（`1/2/4 Hz`）训练彻底消除 `4 Hz` 误停（`0 / 396 = 0.00%` FPR，`4 Hz` 目标位移成功率提升 `3.0×`）。在零目标域训练下，同一冻结监控器零样本迁移至**全部 `42/42` 个光追双臂 RoboDojo 任务**（`0.70%` 闭环误停率；`12 cm` 物理目标位移 **`12/12 = 100.0%` 召回且 `0.00%` 误停**），并直接零样本部署到实体 **6-DoF 桌面机械臂**（`156.8 ms` 搬运途中流式早停触发软保持，**`0/211 = 0.00%`** 洁净误停）。

---

## 实验结果汇总

### 1. LIBERO-Live 全 40 任务主评测（`Fast-RUA-9B-SFT`，`2 Hz`）

跨越全部四个 LIBERO 套件（`Spatial`、`Object`、`Goal`、`Long-10`，32 个训练任务 + 8 个严格未见测试任务）搭配未改动的 **`Fast-RUA-9B-SFT`**。综合误停率统计 4 个交互场景的全部洁净监控步（含静态与慢漂移全部 240 回合合计 `LiveRUA` 为 **`0 / 2,855 = 0.00%`**）。

| 方法（`Fast-RUA-9B-SFT`，2 Hz） | 目标突移 SR (召回) | 语音叫停召回 (误停) | 闲聊回复 (误停) | 3D 目标切换 SR (召回) | 4 交互场景总误停率 | 监控延迟 |
|---|---:|---:|---:|---:|---:|---:|
| `Turn-Based` | `25.0%` (`0.0%`) | `0.0%` (`0.0%`) | `0.00` (`0.0%`) | `2.5%*` (`0.0%`) | `0.0%` (`0/0`) | `0.0 ms` |
| `Zero-Shot JoyAI` | `22.5%` (`0.0%`) | `0.0%` (`0.0%`) | `1.00` (`0.0%`) | `0.0%` (`15.0%`) | `0.0%` (`0/1,931`) | `90.9 ms` |
| `Decoupled VCD` | `27.5%` (`0.0%`) | `97.5%` (`0.0%`) | `0.98` (`0.0%`) | `15.0%` (`97.5%`) | `0.0%` (`0/1,961`) | `0.8 ms` |
| `Binary-Stop+Fwd` | `30.0%` (`87.5%`) | `87.5%` (`0.0%`) | `0.00` (`8.9%`) | `5.0%` (`100.0%`) | `2.0%` (`39/1,983`) | `113.7 ms` |
| **`LiveRUA (Ours)`** | **`45.0%`** (**`87.5%`**) | **`100.0%`** (**`0.0%`**) | **`1.00`** (**`0.0%`**) | **`17.5%`** (**`97.5%`**) | **`0.0%` (`0/1,967`)** | `118.6 ms` |
| *`Oracle+Sem (上界)`* | *`45.0%` (`100.0%`)* | *`100.0%` (`0.0%`)* | *`1.00` (`0.0%`)* | *`22.5%` (`100.0%`)* | *`0.0%` (真值)* | *`0.0 ms`* |

> `*` 在单个长程任务（`libero_10_t8`）上的偶然几何靠近重合（召回率为 `0%`）。无扰动 `static` 场景下 `LiveRUA` 保持 `77.5%` 成功率（Turn-Based `80.0%`），`0/425 (0.00%)` 误停。

---

### 2. 即插即用规划器升级（`9B-SFT → 27B-RL`）与 3 种子未见任务泛化

保持**同一份冻结流式监控器权重零重训**，直接接入原生 **`Fast-RUA-27B-RL`** 评测全部 40 个 LIBERO-Live 任务：

<p align="center">
  <img src="assets/fig2_scaling_and_freq.png" alt="全 40 任务 9B 至 27B 即插即用扩展与多频率采样解耦结果" width="90%"/>
</p>

| 方法（全 40 任务，2 Hz） | 静态 SR | 目标突移 SR (召回) | 叫停召回 | 闲聊（回复 / 误停） | 3D 目标切换 SR (召回) | 总体误停率 |
|---|---:|---:|---:|---:|---:|---:|
| `Turn-Based (27B)` | `87.5%` | `40.0%` (`0.0%`) | `0.0%` | `0.00` / `0.0%` | `2.5%*` (`0.0%`) | `0.0%` (`0/0`) |
| `Decoupled VCD (27B)` | `87.5%†` | `32.5%` (`0.0%`) | `97.5%†` | `0.98†` / `0.0%†` | `32.5%` (`100.0%`) | `0.0%` (`0/992`) |
| `Binary-Stop (27B)` | `87.5%` | `45.0%` (`92.5%`) | `85.0%` | `0.00` / `7.7%` | `2.5%*` (`85.0%`) | `1.5%` (`34/2,225`) |
| `Binary-Stop+Fwd (27B)` | `87.5%` | `45.0%` (`92.5%`) | `85.0%` | `0.00` / `9.0%` | `37.5%` (`100.0%`) | `1.7%` (`40/2,302`) |
| `LiveRUA (9B)` | `77.5%` | `45.0%` (`87.5%`) | **`100.0%`** | **`1.00`** / **`0.0%`** | `17.5%` (`97.5%`) | **`0.0%` (`0/2,392`)** |
| **`LiveRUA (27B, Ours)`** | **`90.0%`** | **`62.5%`** (**`92.5%`**) | **`100.0%`** | **`1.00`** / **`0.0%`** | **`55.0%`** (**`100.0%`**) | **`0.0%` (`0/2,298`)** |
| *`Oracle+Sem (27B 上界)`* | *`87.5%`* | *`57.5%` (`100.0%`)* | *`100.0%`* | *`1.00` / `0.0%`* | *`62.5%` (`100.0%`)* | *`0.0%` (`0/993`)* |

> `†` 规划器无关的 ASR+VCD 静态/叫停/闲聊指标复用 9B；目标突移与目标切换在 27B 上全闭环评测（`0/992` 误停）。**误停分母口径说明**：表中所有误停率均为**逐监控步（per-tick）**口径（区别于按回合统计的误停回合比例）；`0/2,392` 为与 27B 对齐的 5 场景口径，计入第 6 场景慢漂移诊断（`463` 步）后 9B 为 `0/2,855`，两代规划器合计 **`0 / 5,153 = 0.00%`**（`2,855 + 2,298`）。

#### 严格未见 8 任务 × 3 随机种子（`Fast-RUA-27B-RL`，每方法 `N = 24`，全方法 `0.00%` 误停）

| 方法（`27B-RL`，8 未见任务 × 3 种子） | 3D 目标切换 SR（均值 ± 标准差） | 目标切换召回 | 目标突移 SR（均值 ± 标准差） | 目标突移召回 |
|---|---:|---:|---:|---:|
| `Turn-Based` | `12.5% ± 0.0%` | `0.0%` | `37.5% ± 10.2%` | `0.0%` |
| `Binary-Stop+Fwd` | `50.0% ± 10.2%` | `100.0%` | `41.7% ± 5.9%` | `91.7%` |
| **`LiveRUA (Ours)`**（`0/591` 误停） | **`66.7% ± 15.6%`** | **`100.0%`** | **`41.7% ± 5.9%`** | **`91.7%`** |
| *`Oracle+Sem (上界)`* | *`69.6% ± 5.3%*`（`N=23`）* | *`100.0%`* | *`45.8% ± 15.6%`* | *`100.0%`* |

---

### 3. 五项核心消融实验（8 个未见 LIBERO 任务 9B + 42 任务 RoboDojo 离线回放）

| 消融维度 | 变体 | 静态 SR / FPR | 位移 SR | 位移召回 | 位移 FPR | 关键次级 / 跨域影响 |
|---|---|---:|---:|---:|---:|---|
| 滑窗长度 (`2 Hz`) | `W = 1` | `50.0% / 0.00%` | `25.0%` | `62.5%` | `1.90%` | 语音打断误停 `2.15%` (`2/93`)；`81.6 ms` |
| | `W = 4` | `50.0% / 0.00%` | `25.0%` | `87.5%` | `0.00%` | 语音打断误停 `0.00%`；`111.0 ms` |
| | **`W = 8` (Ours)** | **`62.5% / 0.00%`** | **`37.5%`** | **`87.5%`** | **`0.00%`** | 语音打断误停 **`0.00%`**；`110.6 ms` |
| 执行状态遥测 | `w/o [EXEC_STATE]` | `50.0% / 0.00%` | `37.5%` | `37.5%` | `0.00%` | **目标位移召回率骤降 `-50.0` 个百分点** |
| 制动机制 | `Hard-Stop (0 步)` | `62.5% / 0.00%` | `25.0%` | `87.5%` | `0.00%` | 制动后稳定性 `0.0%`（SR `-12.5` pts） |
| | **`Soft-Settle (5 步)`** | **`62.5% / 0.00%`** | **`37.5%`** | **`87.5%`** | **`0.00%`** | 制动后稳定性 **`85.7%`**（漂移仅 `1.99 mm`） |
| 视觉主干 | **`Frozen ViT` (Ours)** | **`62.5% / 0.00%`** | **`37.5%`** | **`87.5%`** | **`0.00%`** | RoboDojo 42 误停率 **`0.73%`** (`3/409`)，`79.7 ms` |
| | `Unfrozen ViT` | `50.0% / 0.00%` | `25.0%` | `87.5%` | `0.00%` | RoboDojo 42 误停率 **`3.95%`**（飙升 `5.4×`），`99.5 ms` |
| 采样频率 (`@ 4 Hz`) | `固定频率 (2 Hz) @ 4 Hz` | `50.0% / 3.29%` | `12.5%` | `25.0%` | `2.79%` | 4 Hz 总误停 `3.02%` (`14/464`) |
| | `固定频率 + 推理降采样` | `50.0% / 5.45%` | `12.5%` | `62.5%` | `3.88%` | 4 Hz 总误停 `4.61%` (`20/434`) |
| | **`多频率 (1/2/4 Hz)`** | **`62.5% / 0.00%`** | **`37.5%`** | **`75.0%`** | **`0.00%`** | 4 Hz 总误停 **`0.00%` (`0/396`)**；**`3.0×` SR** |

---

### 4. 全 `42 / 42` 光追双臂 RoboDojo 零样本迁移与 `12 cm` 物理目标位移

在**零 RoboDojo 训练帧**前提下，同一份纯 LIBERO 训练的 LoRA 流式监控器零样本迁移至 Isaac Sim 5.1 **全部 `42/42` 双臂 ARX X5 任务**：

<p align="center">
  <img src="assets/fig3_robodojo_zeroshot.png" alt="全 42 任务零样本 RoboDojo 双臂迁移与 16.1x 误停下降效果" width="90%"/>
</p>

| 评测轨道与方法（零 RoboDojo 训练） | 静态误停率 | 语音叫停召回 | 叫停误停率 | 闲聊回复率 | 闲聊误停率 | 平均延迟 |
|---|---:|---:|---:|---:|---:|---:|
| **闭环 Isaac Sim（42 任务，168 回合，2 Hz）** — `Turn-Based` | `0.00%` | `0.0%` | `0.00%` | `0.0%` | `0.00%` | `0.0 ms` |
| **闭环 Isaac Sim（42 任务，168 回合，2 Hz）** — **`LiveRUA (Ours)`** | `1.72%` | **`95.2% (40/42)`** | **`0.00%`** | **`95.2% (40/42)`** | `0.40%` | `161.4 ms` |
| **离线流回放（42 任务，378 条流）** — `Naive JoyAI` | **`0.00%`** | `61.9%` | **`0.00%`** | `85.7%` | **`0.00%`** | `81.4 ms` |
| **离线流回放（42 任务，378 条流）** — `Zero-Shot JoyAI` | **`0.00%`** | `59.5%` | **`0.00%`** | **`100.0%`** | **`0.00%`** | `76.4 ms` |
| **离线流回放（42 任务，378 条流）** — **`LiveRUA (Ours)`** | `0.73%` | **`100.0%`** | **`0.00%`** | **`100.0%`** | `0.24%` | **`76.1 ms` (中位数)** |

> 2 个闭环回合在 `RT_TRIGGER_STEP=12` 语音注入前提前结束，所有触达注入点的 `40/40` 回合均实现 `100%` 语音叫停与闲聊回复（触发步中断延迟 `0.0` 仿真步）；闭环综合误停率低至 `0.70%`（`24/3,427`，较 `5 Hz` 的 `11.3%` 降低 `16.1×`），静态成功率 `11.9%`（Turn-Based `9.5%`）。离线流回放对录制的 MP4 视频注入合成标称 `[EXEC_STATE]` 并汇报逐调用中位数（`p50`）延迟。

#### RoboDojo 零样本 `12 cm` 物理目标位移（双臂抓取，`N = 12` 随机布局，零语音）

| 方法（`N = 12` 双臂抓取布局） | 位移召回率 | 误停率 | 任务成功率 | 平均步数 | 平均规划轮次 |
|---|---:|---:|---:|---:|---:|
| `Turn-Based` | `0.0%` | `0.00%` | `75.0%` | `87.9` | `13.8` |
| `Zero-Shot JoyAI` | `0.0%` | `0.00%` | `58.3%` | `120.3` | `16.2` |
| `Decoupled VCD` | `0.0%` | `0.00%` | `58.3%` | `90.9` | `14.5` |
| **`LiveRUA (Ours)`**（`153.5 ms`） | **`100.0% (12/12)`** | **`0.00%`** | **`75.0%`** | **`75.9`（`-14%`）** | **`12.2`（`-12%`）** |
| *`Oracle (State)`* | *`100.0%`* | *`0.00%`* | *`66.7%`* | *`52.8`* | *`16.1`* |

---

### 5. 零样本 6-DoF 实体真机部署（零真实训练帧）

直接零样本部署到实体 **6-DoF 桌面机械臂**（零真实机械臂训练数据）：

<p align="center">
  <img src="assets/fig5_real_robot_demo.png" alt="零样本实体 6-DoF 桌面机械臂真机部署演示" width="94%"/>
</p>

| 真机试验（零真实训练数据） | 测试场景 | 相机实测物理结果 | 洁净误停率 | 抢占 / 响应延迟 |
|---|---|---|---:|---:|
| **6-DoF 桌面臂 — 影子验证 (Dry)** | 中英文闲聊 | 双卡实时链路验证通过（`2/2` 语音回复） | **`0.00%` (`0/10`)** | `50.0 ms` 监控 |
| **6-DoF 桌面臂 — 试验 1 (`static`)** | 常规抓放 | 棋子精准落位（夹爪宽 `37.8 mm`） | **`0.00%` (`0/40`)** | `142.1 ms` 监控 |
| **6-DoF 桌面臂 — 试验 2 (`chat`)** | 运动中中文闲聊 | 边回复边落子（`0` 停顿） | **`0.00%` (`0/38`)** | `144.2 ms` / `288 ms` 回复 |
| **6-DoF 桌面臂 — 试验 3 (`switch`)** | 语音改道 A → B | 平滑改道至 B，A 纹丝未动 | **`0.00%` (`0/36`)** | `144.4 ms` / `1.16 s` 重规划 |
| **6-DoF 桌面臂 — 试验 4 (Preempt)** | 空中急停 + 搬运闲聊 | 空中中止 A，持物聊天，放置 B | **`0.00%` (`0/44`)** | `144.1 ms` / `1.15 s` 重规划 |
| **6-DoF 桌面臂 — 首 Token 搬运停机** | 持物飞行时叫停（脚本红车试验） | 启动保夹持软保持、安全归还、重新执行 | **`0.00%` (`0/43`)** | **`156.8 ms` 触发（TTFT `132 ms`） / `1.69 s` 重规划** |

> 6-DoF 桌面臂洁净监控步合计 `0/211`（双语影子验证 `0/10` + 闭环试验 1–4 共 `0/158` + 首 Token 搬运停机 `0/43`）；试验 2 与试验 4 验证了运动中中文闲聊回复（`286–288 ms`）。`156.8 ms` 为流式监控器在早停前缀模式下触发保夹持软保持的模型延迟（TTFT `132 ms`）。

---

## 快速上手

### 1. 环境安装

```bash
git clone https://github.com/boss-server-ops/LiveRUA.git
cd LiveRUA
pip install -e ".[dev]"
pytest -v
```

### 2. 下载权重并启动流式监控器与冻结 RUA 规划器

预训练 Frozen-ViT LoRA 权重已公开托管于 Hugging Face：**[heart666888/LiveRUA-JoyAI-VL-8B-LoRA](https://huggingface.co/heart666888/LiveRUA-JoyAI-VL-8B-LoRA)**。

```bash
# 终端 1：执行感知流式监控器（单卡静默步均约 85 ms）
bash configs/serve_joyai_lora.sh /path/to/JoyAI-VL-Interaction /path/to/LiveRUA-JoyAI-VL-8B-LoRA

# 终端 2：冻结 RUA 规划器 — 原生未微调 Fast-RUA-27B-RL（单张 RTX 5090 或 B200 上以 FP8 运行）
bash configs/serve_fastrua_27b_fp8.sh /path/to/Fast-RUA-27B-RL
```

### 3. 运行 LIBERO-Live 闭环评测

> **前置依赖说明**：LIBERO-Live 与 RoboDojo 闭环评测钩子需搭配上游 `rua_harness`（Fast-RUA 执行框架）与对应仿真 Python 环境；核心单元测试（`pytest -v`）与流式监控器 / 代理组件可在纯 CPU 环境下直接独立运行。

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

## 仓库目录结构与代码范围说明

```text
LiveRUA/
├── assets/                          # 可编辑 Draw.io、矢量 PDF 与论文高清 PNG 图表
├── configs/                         # Frozen-ViT LoRA 配置 YAML 与 vLLM 服务脚本
├── docs/
│   ├── ARCHITECTURE.md              # 异步三环协议、软着陆制动设计与代码范围说明
│   ├── TRAINING.md                  # 多阶段数据采集、Frozen-ViT LoRA 与多频率训练配方
│   ├── BENCHMARK.md                 # LIBERO-Live、Goal-Switch 与 RoboDojo 评测套件及基线范围
│   ├── REPRODUCIBILITY.md          # 数据划分、口径说明、采样方差与已知局限性
│   └── REAL_ROBOT_GUIDE.md          # 硬件无关的 6-DoF 真机适配指南
├── src/liverua/
│   ├── observer.py                  # LiveObserver 与 StreamingEarlyPreemptObserver（<200 ms SSE 触发）
│   ├── planner_proxy.py             # 可选独立组件 InterruptiblePlannerProxy（解码期流式打断代理）
│   ├── events.py                    # 确定性物理扰动与语音事件注入器
│   ├── interruptible.py             # 软着陆 InterruptibleArm 钩子与状态遥测
│   ├── benches/
│   │   ├── libero/                  # LIBERO-Live 闭环服务、评测运行器与数据采集器
│   │   └── robodojo/                # 离线视频流评测与 Isaac Sim 闭环接入钩子
│   └── real_robot/
│       └── arm_adapter.py           # 非阻塞异步 6-DoF 通用真机适配层
└── tests/                           # 快速 CPU 单元测试套件（35+ 项测试）
```

> **代码范围透明披露**：
> - **预训练权重**：LoRA 权重已发布于 [heart666888/LiveRUA-JoyAI-VL-8B-LoRA](https://huggingface.co/heart666888/LiveRUA-JoyAI-VL-8B-LoRA)（约 `333 MB`）；基座模型（`jdopensource/JoyAI-VL-Interaction`、`Fast-RUA-9B-SFT`、`Fast-RUA-27B-RL`）均已在各自上游开源。
> - **`InterruptiblePlannerProxy`（`src/liverua/planner_proxy.py`）**：作为独立、经单元测试验证的可选 OpenAI 兼容解码期取消代理提供，**未**在论文汇报的 LIBERO-Live、RoboDojo 或真机评测闭环中启用。
> - **硬件无关的通用真机适配层（`src/liverua/real_robot/arm_adapter.py`）**：提供完整的非阻塞后台线程异步控制与监控适配接口（`ArmInterruptibleController` + `RobotHardwareInterface`）以及配套 vLLM 服务脚本（`configs/serve_joyai_real_robot.sh`），便于外部用户直接对接任意 6-DoF 机械臂 SDK，不包含实验室特定任务脚本或专有硬件驱动。
> - **完整基线与外部依赖说明**：`src/liverua` 已直接实现全部 8 种 `--observer-mode`（`none`、`naive_joyai`、`exec_aware`、`binary_stop`、`binary_stop_fwd`、`decoupled_vcd`、`oracle`、`oracle_sem`）、多频率 `--hz` / `--hz-choices` 采集（`collector.py`）、RoboDojo `12 cm` 位移评测（`benches/robodojo/eval_shift.py`）以及基于 `piper_sdk` 的 `PiperHardwareInterface`（`real_robot/arm_adapter.py`）。LIBERO 闭环评测需额外安装上游 Fast-RUA 的 `rua_harness` 包。

---

## 诚实局限性与实验审计

我们在 [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) 中记录了数据划分、统计口径、采样方差与已知局限，核心边界如下：
1. **慢速连续漂移（`0.045–0.08 m/s`）**：在机械臂自身显著运动掩盖下，离散 `384×384` RGB 帧轮询即便经过多频率训练仍仅达到 `12.5%` 与 `0.0%` 召回率；将轻量级点跟踪或光流特征接入流式监控器是直接改进方向。
2. **多频率增强与慢漂移过采样权衡**：纯 `1/2/4 Hz` 多频率增强可干净消除 `4 Hz` 误停（`0/396 = 0.00%`），但若同时叠加激进的 `2×` 慢漂移过采样，会抬高 RoboDojo 跨域静态误停率（`0.73% → 3.10%`）。
3. **冻结规划器上限与底层安全护栏**：保持规划器冻结意味着恢复上限受限于规划器自身的空间推理能力，且 `< 200 ms` 真机触发软停仍依赖带速度阻尼与关节限位的底层控制护栏。

---

## 引用方式

如果 **LiveRUA** 对您的研究有所帮助，欢迎引用：

```bibtex
@misc{zhu2026liverua,
  title  = {LiveRUA: Towards Real-Time, Physically Interactive Robot-Use Agents},
  author = {Zhu, Yixiang and Xu, Chenxi and Xu, Jiangtao and Hu, Yusong and Chen, Xinyu},
  year   = {2026},
  url    = {https://github.com/boss-server-ops/LiveRUA}
}
```

## 开源协议

本项目基于 [Apache 2.0 协议](LICENSE) 发布。
