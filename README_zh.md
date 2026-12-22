<div align="center">

# LiveRUA

### 迈向实时物理交互的机器人使用智能体（Towards Real-Time, Physically Interactive Robot-Use Agents）

[**English**](README.md) · **简体中文**

[![arXiv](https://img.shields.io/badge/arXiv-2612.34811-b31b1b.svg)](https://arxiv.org/abs/2612.34811)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Project Page](https://img.shields.io/badge/Project%20Page-LiveRUA--Page-0f766e.svg)](https://boss-server-ops.github.io/LiveRUA-Page/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](pyproject.toml)
[![CI](https://img.shields.io/github/actions/workflow/status/boss-server-ops/LiveRUA/ci.yml?label=CI&logo=github)](.github/workflows/ci.yml)
[![Hugging Face Weights](https://img.shields.io/badge/HF-LoRA%20Checkpoint-ffcc00.svg?logo=huggingface)](https://huggingface.co/heart666888/LiveRUA-JoyAI-VL-8B-LoRA)
[![Demo Videos](https://img.shields.io/badge/Demos-Full%20HD%20MP4s%20(v1.0--demos)-2ea44f.svg)](https://github.com/boss-server-ops/LiveRUA/releases/tag/v1.0-demos)
[![Code Style: Ruff](https://img.shields.io/badge/Code%20Style-Ruff-d7ff64.svg)](pyproject.toml)

[**论文 (arXiv)**](https://arxiv.org/abs/2612.34811) · [**项目主页**](https://boss-server-ops.github.io/LiveRUA-Page/) · [**真机实拍演示**](#demos) · [**系统架构 (EN)**](docs/ARCHITECTURE.md) · [**训练配方 (EN)**](docs/TRAINING.md) · [**评测基准 (EN)**](docs/BENCHMARK.md) · [**复现说明 (EN)**](docs/REPRODUCIBILITY.md) · [**真机适配指南 (EN)**](docs/REAL_ROBOT_GUIDE.md)

</div>

---

## 项目概览

以 **Fast-RUA** 和 **PEAR** 为代表的现代**机器人使用智能体（Robot-Use Agents, RUAs）**已经解决了机器人*如何生成可执行运动代码*的问题，但它们在执行机制上依然受限于严格的**回合制（Turn-Based）**范式：一旦冻结的 RUA 规划器输出一条运动指令（如 `robot.goto(...)`），机械臂便会在视觉与听觉均失联的状态下“又盲又聋”地执行完整段轨迹。如果在抓取途中目标发生移动、旁人插话闲聊，或用户临时更改指令目标，回合制 RUA 只能继续跑完过时轨迹直至失败。

**LiveRUA** 提出了一种**异步三环框架（Asynchronous Three-Loop Framework）**，将任意冻结的回合制 RUA 规划器与 **`0.99%` 冻结视觉 LoRA 遥测监控器**以及 **`20–30 Hz` 首触发软着陆制动框架（带变量保留回退）**相结合，无需对规划器进行任何重训即可赋予其持续感知、全双工实时语音交互与安全可中断执行能力：

<p align="center">
  <img src="assets/fig0_liverua_architecture.png" alt="LiveRUA 异步三环总体架构图" width="100%"/><br/>
  <sub><em>图 1：LiveRUA 总体概览——(a) 跨越 LIBERO-Live、零样本 RoboDojo 与 6-DoF 实体机械臂评测；(b) 将 0.99% 冻结视觉 LoRA 遥测监控器与冻结规划器通过 20–30 Hz 软着陆控制框架解耦的异步三环设计；(c) 关键扩展与零样本增益；(d) 开环、二值急停与 LiveRUA 抢占时间轴对比（<a href="assets/fig0_liverua_architecture.pdf">矢量 PDF</a> · <a href="assets/fig0_liverua_architecture.drawio">Draw.io 源文件</a>）。</em></sub>
</p>

<p align="center">
  <img src="assets/fig1_method_roadmap.png" alt="LiveRUA 方法对比与技术路线图" width="96%"/><br/>
  <sub><em>图 2：开环执行与 LiveRUA 对比——8 帧冻结视觉 LoRA 监控器与冻结规划器异步并行；首个抢占 Token 到达即启动 0.2 s 保夹持软保持、采集新帧并在保留程序变量的前提下回退失效调用（<a href="assets/fig1_method_roadmap.pdf">矢量 PDF</a> · <a href="assets/fig1_method_roadmap.drawio">Draw.io 源文件</a>）。</em></sub>
</p>

### 方法概览：解耦 vs. 统一与 LiveRUA

1. **为何解耦？三大结构性冲突与统一单模型对照实验（§3.1）**：
   - 将持续视觉感知、全双工对话与长程代码规划统一在单一模型中面临三项可检验的结构性冲突：(i) *上下文扩展冲突*（保留多轮程序记忆 `M` 的同时按频率 `f_s` 注入视频帧会使视觉 KV 缓存随时间呈 `O(f_s t)` 线性膨胀、引发二次方注意力开销，而截断历史则会抹除活跃变量）；(ii) *输出分布冲突*（每轮输出多行 Python 代码与 `>90%` 帧静默、运动中闲聊及稀有抢占的目标相互拉扯）；(iii) *容量—延迟耦合*（维持 24K Python 语法需要 27B 级大模型，拖慢高频轮询且单进程在数秒代码生成期间无法持续看帧）。
   - 为直接检验这三项冲突，我们在 **38,544 条零截断 24K 轨迹**（`25,696` 条 RUA 代码轨迹 + `12,848` 条监控流）上联合训练了两类**统一单模型对照**：动作优先的 `Unified-RUA-9B/27B`（基于 `Fast-RUA`）与全模态优先的 `Omni-RUA-7B`（基于 `Qwen2.5-Omni-7B`），并构建 Stage-2 原始 `16 kHz` 音频分支（`Omni-RUA-7B-Audio-S2`：无外部 ASR 达到 **`98.11%`** 准确率、**`77.7%`** 停止召回、`0.9512` F1、`145.9 ms` p50）。
   - **LiveRUA** 通过分离时间尺度的三环并行化解上述冲突：`20–30 Hz` 控制框架 `H`、定长 `W = 8` 帧窗口（恒定 `O(W)` KV 缓存）的 `2 Hz` 流式监控器 `π_fast`，以及仅按需唤醒且完整保留 `M` 的冻结规划器 `π_slow`。
2. **执行感知 `0.99%` 冻结视觉 LoRA 监控器、三路输出语法与 14 槽平衡课程（§3.2）**：
   - 以 `JoyAI-VL-Interaction`（8B）为底座（零样本漏检 `100%` LIBERO-Live 位移与 `96.8%` 的 186 条流停止事件），冻结视觉编码器与多模态投影层，仅微调语言骨干 **LoRA（`r=32, α=64`，`87.3M / 8.85B = 0.99%` 可训练参数，单卡约 `25` 分钟）**。
   - 每步将 `384×384` RGB 帧与结构化 `[EXEC_STATE]` 遥测 `s_t = (op, progress, step, tcp, holding)` 及实时 `[HUMAN]` 语音 `u_t`（文本 / ASR / 原始 16 kHz 音频）配对，禁用隐藏思考前缀（静默步 `85–100 ms`，离线中位延迟 **`87.8 ms`**，11 个模型中最快），原生输出**三路决策语法**：
     - `</silence>` —— 正常运动期保持静默（跨 9B 与 27B 全部 `680` 回合合计 **`0 / 7,911 = 0.0%`** 误停）
     - `</response> <reply>` —— **全双工语音回复**：不停臂的同时自然回复闲聊（`100%` 回复率，`0.0%` 误停）
     - `</response> <ack> </delegation> [PREEMPT:reason] <guidance>` —— **语义抢占**：输出中断原因与单句重规划语义引导
   - 针对仅训练伸臂阶段导致的 `21.4%`（`6/28`）静态误停，构建 **14 槽多阶段平衡课程**（`6` 个完整抓—提—运—放及闲聊负样本槽 + `8` 个可抢占正样本槽，共 `1,883` 条片段来自 32 个 LIBERO 训练任务），将闭环静态误停降至 `0.0%`。
3. **流式机器人监控器的三项跨架构通用原则（§3.2）**：
   - *自身运动解耦（Ego-Motion Disentanglement）*：机械臂运动引发的帧差远超目标位移（像素差 F1 仅 `0.104`）；引入 `[EXEC_STATE]` 遥测有助于区分机械臂自身运动与外部扰动，将 5 种子未见位移召回提升 **`+37.5 pp`**（`50.0% → 87.5%`）。
   - *频率—窗口耦合定律（Frequency–Window Coupling Law）*：固定 `W` 帧窗口覆盖 `W / f_s` 秒，提高轮询频率会使 4–5 Hz 正常轨迹偏离训练分布；带时间戳的多频率 `1/2/4 Hz` 训练彻底消除 4 Hz 误停（**`0 / 396 = 0.00%`**）。
   - *冻结 ViT 跨本体稳定性（Frozen-ViT Cross-Embodiment Stability）*：冻结视觉塔与投影层将零样本 RoboDojo 静态误停降低 **`5.4×`**（`3.95% → 0.73%`），并将单模型 `Omni-RUA` 误停率降低 **`4×`**（`0.36% → 0.09%`）。
4. **`20–30 Hz` 首触发软着陆制动、零重训扩展与跨本体零样本迁移（§3.3）**：
   - 通过 SSE 流式监听 `π_fast`（`StreamingEarlyPreemptObserver` + `install_interruptible_arm`）：首个抢占触发到达（`T_trigger = 156.8–229 ms`，棋类 `132 ms` TTFT，较完整解码快约 `6.5×`）即清空排队航点、锁定夹爪并执行 5 步（`~200 ms / 0.2 s`）速度阻尼软保持（制动后物理稳定率由 `0.0%` 升至 **`85.7%`** 位移 / **`78.1%`** 切换，漂移仅 `2.6 mm`），透明分解总停机预算 `T_stop = T_poll + T_trigger + T_settle`，随后采集新帧 `o_t` 并抛出 `PreemptError(g_prev)` 在保留变量 `M` 的前提下回退失效语句。
   - 零重训从 9B 扩展至 27B（40 任务 × 3 种子 `N=120`）达 **`54.2 ± 6.2%`** 位移与 **`55.8 ± 3.1%`** 3D 目标切换（超越 `Binary-Stop+Fwd` `+17.5 pp`），零样本迁移至 **42 个 RoboDojo 任务**（`3,427` 步误停率 `0.70%`）及 **90 次 6-DoF 真机试验**（**`90/90 = 100%`** 中断成功、**`60/60 = 100%`** 零掉落/零洒豆软停安全、**`0/90 = 0.0%`** 误停）。

---

<a id="demos"></a>
## 实体真机实时演示（1× 原速实拍）

以下全部 6-DoF 实体真机演示均为 **1× 原速实时运行**，使用**零真实机械臂训练帧**，在双卡 32 GB RTX 5090 上运行纯仿真 LIBERO 训练的 `0.99%` Frozen-ViT LoRA 监控器（`23.6 GB` BF16）+ 原生未微调 `Fast-RUA-27B-RL`（`31.1 GB` FP8）。

<p align="center">
  <a href="https://github.com/boss-server-ops/LiveRUA/releases/download/v1.0-demos/LiveRUA_overview_with_cover.mp4">
    <img src="assets/demos/overview_cover.jpg" alt="LiveRUA 三任务实体真机总览演示视频（1× 原速）" width="82%"/>
  </a><br/>
  <strong><a href="https://github.com/boss-server-ops/LiveRUA/releases/download/v1.0-demos/LiveRUA_overview_with_cover.mp4">▶ 观看 / 下载三任务完整总览视频（1280×720 高清 MP4，含实时音频，30 MB）</a></strong><br/>
  <sub><em>1× 原速完整呈现咖啡豆舀取防洒改道、桌面棋类语音回滚与积木规则实时切换（<a href="https://github.com/boss-server-ops/LiveRUA/releases/tag/v1.0-demos">前往 Release v1.0-demos 获取全部高清 MP4</a>）。</em></sub>
</p>

<table>
  <tr>
    <td align="center" width="33%">
      <img src="assets/demos/demo1_coffee_scoop.gif" alt="演示 1：咖啡豆舀取倒豆途中实时改道" width="100%"/><br/>
      <strong>1. 咖啡豆舀取改道</strong><br/>
      <sub>倒豆途中 <code>229 ms</code> 触发 0.2 s 软保持，<strong>零洒豆</strong>且 <code>0/34</code> 误停（<code>30/30</code> 成功）。</sub><br/>
      <a href="https://github.com/boss-server-ops/LiveRUA/releases/download/v1.0-demos/demo1_coffee_scoop.mp4">▶ 高清 MP4 (8.1 MB)</a>
    </td>
    <td align="center" width="33%">
      <img src="assets/demos/demo2_xiangqi_rollback.gif" alt="演示 2：桌面棋类搬运中语音叫停与安全回滚" width="100%"/><br/>
      <strong>2. 桌面棋类语音回滚</strong><br/>
      <sub>持子叫停触发软保持、安全归还并改走吃子（<code>30/30</code> 零掉落）。</sub><br/>
      <a href="https://github.com/boss-server-ops/LiveRUA/releases/download/v1.0-demos/demo2_xiangqi_rollback.mp4">▶ 有声高清 MP4 (14.2 MB)</a>
    </td>
    <td align="center" width="33%">
      <img src="assets/demos/demo3_sort_rule_switch.gif" alt="演示 3：积木分类执行中规则实时切换" width="100%"/><br/>
      <strong>3. 积木分类规则切换</strong><br/>
      <sub>形状→颜色实时切换并回收错放积木，<code>6/6</code> 抓取（<code>30/30</code> 成功）。</sub><br/>
      <a href="https://github.com/boss-server-ops/LiveRUA/releases/download/v1.0-demos/demo3_sort_rule_switch.mp4">▶ 高清 MP4 (11.3 MB)</a>
    </td>
  </tr>
</table>

---

## 实验结果汇总

### 1. 解耦监控 vs. 统一单模型与原生 16 kHz 音频研究（`186` 条流 / `1,220` 轮）

在 186 条未见视频流（`1,220` 轮监控决策）、`64` 次 24K 上下文动作规划保持评测（`<tool_call>` 标签与 Python AST 合法率）以及 `76` 条未见说话人原始 16 kHz `.wav` 音频上的统一对比：

| 模型 / 变体 | 范式与输入模态 | 监控准确率 | Macro-F1 | Speak F1 | Stop P / R | 误停率 (False/N) | 中位延迟 p50 | `<tool_call>` / AST |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `JoyAI-VL-Interaction` (8B) | 零样本 (`RGB + 文本`) | `90.98%` | `0.5156` | `0.5161` | `100.0 / 3.2%` | **`0.00%` (`0/1,126`)** | `90.2 ms` | `N/A（无规划器）` |
| `Qwen2.5-Omni-7B` | 零样本 (`RGB + 文本`) | `89.75%` | `0.5456` | `0.4848` | `55.0 / 11.7%` | `0.80%` (`9/1,126`) | `134.7 ms` | `N/A（无规划器）` |
| `Fast-RUA-27B-RL` | 零样本规划器 | `94.18%` | `0.7607` | `0.7297` | `97.5 / 41.5%` | `0.09%` (`1/1,126`) | `336.5 ms` | Native XML |
| `Qwen3-VL-32B-Instruct` (4×) | 零样本 (`RGB + 文本`) | `94.92%` | `0.8403` | `0.9538` | `81.5 / 46.8%` | `0.89%` (`10/1,126`) | `246.7 ms*` | `N/A（无规划器）` |
| `Unified-RUA-9B` (Full, Ep 2) | 统一微调 (`RGB + 文本`) | `96.56%` | `0.8978` | **`1.0000`** | `100.0 / 55.3%` | **`0.00%` (`0/1,126`)** | `170.5 ms` | **`100.0%`** / `98.4%` |
| `Unified-RUA-27B` (LoRA `r=64`) | 统一微调 (`RGB + 文本`) | `96.31%` | `0.9044` | **`1.0000`** | `82.7 / 66.0%` | `1.16%` (`13/1,126`) | `332.4 ms` | **`100.0%` / `100.0%`** |
| `Omni-RUA-7B` (LoRA `r=64`) | 统一微调 (`RGB + 文本`) | `97.46%` | `0.9197` | `0.9552` | `92.0 / 73.4%` | `0.53%` (`6/1,126`) | `238.1 ms` | `0.0%` / `0.0%` |
| `Omni-RUA-7B` (Full, Frz. ViT Ep 2) | 统一微调 (`RGB + 文本`) | **`98.61%`** | **`0.9651`** | **`1.0000`** | `97.5 / 84.0%` | `0.18%` (`2/1,126`) | `137.4 ms` | `96.9%` / `39.1%` |
| `Omni-RUA-7B` (Full, Unfrz. ViT) | 统一微调 (`RGB + 文本`) | `98.52%` | `0.9586` | `0.9846` | `95.2 / 85.1%` | `0.36%` (`4/1,126`) | `145.0 ms` | `98.4%` / `59.4%` |
| **`Omni-RUA-7B-Audio-S2`** | **统一微调 (`RGB + 原始 16 kHz`)** | `98.11%` | `0.9512` | **`1.0000`** | `97.3 / 77.7%` | `0.18%` (`2/1,126`) | `145.9 ms` | `95.8%†` / `39.6%†` |
| **`LiveRUA (JoyAI-8B, 0.99% LoRA)`** | **解耦监控 (`RGB + 文本`, Ours)** | `97.70%` | `0.9382` | **`1.0000`** | `98.5 / 71.3%` | `0.09%` (`1/1,126`) | **`87.8 ms`** | **冻结规划器** |

> `N/A（无规划器）`：独立零样本 VLM 基线未针对 RUA 动作代码生成进行微调。`*Qwen3-VL-32B-Instruct` 存在显著长尾延迟（`p90 = 2.48 s`）。`†` 在 `48/64` 完成动作评测上统计；离线 `Omni-RUA-7B-Audio-S2` 无需外部 ASR，直接从原始 16 kHz `.wav` 音频与视频达到 `98.11%` 准确率、`77.7%` 停止召回、`0.9512` Macro-F1 与 `0.18%` 误停率（真机部署使用 ASR）。在单卡 RTX 5090 的 8 任务（4 已见 + 4 未见）`132` 次闭环测试中，三个统一 7B–9B 检查点虽保持 `0/1,109`（`0.00%`）误停与 `91.7%` 综合切换召回（`Omni-RUA-7B` Ep 1：`87.5%` 位移、`100%` 切换），但因缺乏重规划训练数据而停滞在 `37.5%` 静态与 `0.0%` 切换成功率；相比之下，解耦 **`LiveRUA`** 以 11 个模型中最快的 **`87.8 ms`** 延迟实现**规划能力零退化**。

---

### 2. LIBERO-Live 全 40 任务主评测与零重训扩展（`9B-SFT → 27B-RL`）

跨越全部四个 LIBERO 套件（`Spatial`、`Object`、`Goal`、`Long-10`；`32` 个训练任务 `t0..t7` + `8` 个严格未见任务 `t8..t9`），包裹原生未改动的 **`Fast-RUA-9B-SFT`**（`1` 种子，`N=40`/场景）与 **`Fast-RUA-27B-RL`**（静态/位移/切换 `3` 种子 `N=120`/项，叫停/闲聊 `1` 种子 `N=40` / `879` 步），监控器**零重训**：

<p align="center">
  <img src="assets/fig2_results_overview.png" alt="全 40 任务 3 种子扩展、186 条流延迟-召回权衡与误停率降低总览" width="100%"/><br/>
  <sub><em>图 3：(a) 全 40 LIBERO-Live 任务零重训 9B→27B 扩展（27B 三种子 N=120），以 Oracle+Sem 为上界；(b) 186 条流上零样本 VLM、统一单模型、原生 16 kHz 音频与解耦 LiveRUA 的延迟-召回权衡；(c) 多频率训练、2 Hz 对齐与 Frozen ViT 带来的误停率显著下降（<a href="assets/fig2_results_overview.pdf">矢量 PDF</a>）。</em></sub>
</p>

#### A. `Fast-RUA-9B-SFT`（1 种子，每场景 `N = 40`，4 交互场景误停率）

| 方法（`9B-SFT`，2 Hz） | 静态 SR | 目标突移 SR (召回) | 语音叫停召回 (误停) | 闲聊回复 (误停) | 3D 目标切换 SR (召回) | 交互误停率 (False/Steps) | 延迟 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Open-Loop (9B)` | **`80.0%`** | `25.0%` (`0.0%`) | `0.0%` (`0.0%`) | `0.00` (`0.0%`) | `2.5%*` (`0.0%`) | `0.0%` (`0/0`) | `0.0 ms` |
| `Zero-Shot JoyAI (9B)` | `75.0%` | `22.5%` (`0.0%`) | `0.0%` (`0.0%`) | `1.00` (`0.0%`) | `0.0%` (`15.0%`) | `0.0%` (`0/1,931`) | `90.9 ms` |
| `Decoupled VCD (9B)` | `72.5%` | `27.5%` (`0.0%`) | `97.5%` (`0.0%`) | `0.98` (`0.0%`) | `15.0%` (`97.5%`) | `0.0%` (`0/1,961`) | `0.8 ms` |
| `Binary-Stop+Fwd (9B)` | `N/A（未测）` | `30.0%` (`87.5%`) | `87.5%` (`0.0%`) | `0.00` (`8.9%`) | `5.0%` (`100.0%`) | `2.0%` (`39/1,983`) | `113.7 ms` |
| **`LiveRUA (9B, Ours)`** | `77.5%` | **`45.0%`** (**`87.5%`**) | **`100.0%`** (**`0.0%`**) | **`1.00`** (**`0.0%`**) | **`17.5%`** (**`97.5%`**) | **`0.0%` (`0/1,967`)** | `118.6 ms` |
| *`Oracle+Sem (9B 上界)`* | *`N/A（无扰动）`* | *`45.0%` (`100.0%`)* | *`100.0%` (`0.0%`)* | *`1.00` (`0.0%`)* | *`22.5%` (`100.0%`)* | *`0.0%` (真值)* | *`0.0 ms`* |

#### B. `Fast-RUA-27B-RL` 零重训扩展（静态/位移/切换 3 种子 `N = 120`，叫停/闲聊 1 种子 `N = 40`）

| 方法（`27B-RL`，2 Hz） | 静态 SR | 目标突移 SR (召回) | 语音叫停召回 (误停) | 闲聊回复 (误停) | 3D 目标切换 SR (召回) | 3 种子误停率 (False/Steps) | 延迟 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Open-Loop (27B)` | `87.5 ± 0.0%` | `35.0 ± 3.5%` (`0.0%`) | `0.0%` (`0.0%`) | `0.00` (`0.0%`) | `2.5 ± 0.0%*` (`0.0%`) | `0.0%` (`0/0`) | `0.0 ms` |
| `Binary-Stop+Fwd (27B)` | `87.5 ± 2.0%` | `37.5 ± 5.4%` (`90.0%`) | `85.0%` (`0.0%`) | `0.00` (`9.0%†`) | `38.3 ± 3.1%` (`100.0%`) | `0.0%‡` (`0/4,117`) | `N/A（未单记）` |
| **`LiveRUA (27B, Ours)`** | **`88.3 ± 2.4%`** | **`54.2 ± 6.2%`** (**`90.0%`**) | **`100.0%`** (**`0.0%`**) | **`1.00`** (**`0.0%`**) | **`55.8 ± 3.1%`** (**`100.0%`**) | **`0.0%‡` (`0/4,177`)** | `113.5 ms` |
| *`Oracle+Sem (27B 上界)`* | *`87.5 ± 0.0%`* | *`60.0 ± 5.4%` (`100.0%`)* | *`100.0%` (`0.0%`)* | *`1.00` (`0.0%`)* | *`64.2 ± 2.4%` (`100.0%`)* | *`0.0%` (真值)* | *`0.0 ms`* |

> `*` 在单个长程任务上切换后的目标区域与原区域重合，开环未重规划即偶然落入（剔除该任务后 39 任务 27B 目标切换保持 `54.7%` vs `0.0%` Open-Loop 与 `37.6%` Binary-Stop+Fwd）。`N/A（无扰动）` / `N/A（未测）`：真值 `Oracle+Sem` 在无扰动静态场景下零触发，9B `Binary-Stop+Fwd` 仅在 4 个交互轨道评测；`N/A（未单记）`：27B `Binary-Stop+Fwd` 复用同一 8B LoRA 监控器后端（约 `113.5 ms`）。`†` `Binary-Stop+Fwd` 在 1 种子闲聊场景产生 `40/445`（`9.0%`）误停（9B 裸 `Binary-Stop` 目标切换为 `0.0%`，闲聊误停率 `7.3%`，`35/479` 闲聊步）。`‡` 3 种子对齐的 360 回合（静态/位移/切换）误停率（LiveRUA 为 `0/4,177`）；计入 1 种子叫停与闲聊后 27B 合计 **`0/5,056`**，与 9B 全部 240 回合（`0/2,855`）合并后跨越全部 **680 回合实现 `0 / 7,911 (0.0% FPR)`**。在 9B 上 LiveRUA 目标切换（`17.5%`，未见任务 `37.5%`）达到 `Stop-Only Oracle`（`5.0%`）的 `3.5×`；在 27B 上四项 40 任务动态增益均通过精确配对 McNemar 检验（$p < 10^{-3}$）：目标突移超越 Open-Loop `+19.2 pp`（$p=1.9\times 10^{-4}$）、超越 Binary-Stop+Fwd `+16.7 pp`（$p=8.2\times 10^{-4}$；已见 `55/96` vs `35/96`，未见受限于规划器为 `10/24` vs `10/24`），目标切换超越 Open-Loop `+53.3 pp`（$p=1.1\times 10^{-19}$）、超越 Binary-Stop+Fwd `+17.5 pp`（$p=1.9\times 10^{-4}$）。

#### C. 严格未见 8 任务 × 3 随机种子（`Fast-RUA-27B-RL`，每方法 `N = 24`，`0/828` 误停）

| 方法（`27B-RL`，8 未见任务 × 3 种子） | 静态 SR | 目标突移 SR (召回) | 3D 目标切换 SR (召回) | 未见任务误停率 |
|---|---:|---:|---:|---:|
| `Open-Loop` | `87.5 ± 0.0%` | `37.5 ± 10.2%` (`0.0%`) | `12.5 ± 0.0%*` (`0.0%`) | `0.0%` (`0/0`) |
| `Binary-Stop+Fwd` | `87.5 ± 0.0%` | `41.7 ± 5.9%` (`91.7%`) | `50.0 ± 10.2%` (`100.0%`) | `0.0%` |
| **`LiveRUA (Ours)`** | **`87.5 ± 0.0%`** | **`41.7 ± 5.9%`** (**`91.7%`**) | **`66.7 ± 15.6%`** (**`100.0%`**) | **`0.0%` (`0/828`)** |
| *`Oracle+Sem (上界)`* | *`87.5 ± 0.0%`* | *`45.8 ± 15.6%` (`100.0%`)* | *`66.7 ± 5.9%` (`100.0%`)* | *`0.0%` (真值)* |

---

### 3. 核心消融实验（`8` 未见任务 × `5` 种子 = `N = 40` + RoboDojo / `4 Hz`）

#### A. 5 种子核心消融（8 个未见 LIBERO-Live 任务，`N = 40` / 项，`Fast-RUA-9B-SFT`，`2 Hz`）

| 消融维度 | 变体 | 静态 SR / FPR | 位移 SR | 位移召回 | 位移 FPR | 关键次级结果 |
|---|---|---:|---:|---:|---:|---|
| 滑窗长度 | `W = 1` | `55.0% / 0.63%` | `20.0%` | `67.5%` | `0.74%` | `19/1,513` 误停（召回 `-20.0 pp` $p=0.039$，SR `-15.0 pp` $p=0.031$） |
| 滑窗长度 | `W = 4` | `52.5% / 0.00%` | `30.0%` | `90.0%` | `0.00%` | `0/1,548` 误停，`106.2 ms` p50 |
| **滑窗 + 制动** | **`W = 8` Soft-Settle (Ours)** | **`60.0% / 0.00%`** | **`35.0%`** | **`87.5%`** | **`0.00%`** | **`0/2,101` 误停；制动后稳定率 `85.7%`（位移）/ `78.1%`（切换）（漂移 `2.6 mm`）；`37.5%` 切换** |
| 执行状态遥测 | `w/o [EXEC_STATE]` | `52.5% / 0.00%` | `22.5%` | **`50.0%`** | `0.00%` | **目标位移召回率骤降 `-37.5 pp`**（`87.5% → 50.0%`，$p=6.1\times 10^{-5}$） |
| 制动机制 | `Hard-Stop (0 步)` | `N/A（无制动）` | `35.0%` | `90.0%` | `0.00%` | **制动后物理稳定率 `0.0%`**，切换 `42.5%`（无显著差异，n.s.，$p=0.727$） |

> `N/A（无制动）`：无扰动静态场景下监控器误停率为 `0.00%`，不会触发制动分支。

#### B. 1 种子视觉主干（`RoboDojo N = 42`）与 `4 Hz` 采样频率（`未见 LIBERO N = 8`）消融

| 消融维度 | 变体 | 静态 SR / FPR | 位移 SR | 位移召回 | 位移 FPR | 跨域 / 4 Hz 结果 |
|---|---|---:|---:|---:|---:|---|
| 视觉主干 | **`Frozen ViT` (Ours)** | **`62.5% / 0.00%`** | **`37.5%`** | **`87.5%`** | **`0.00%`** | RoboDojo 42 误停率 **`0.73%` (`3/409`)** |
| 视觉主干 | `Unfrozen ViT` | `50.0% / 0.00%` | `25.0%` | `87.5%` | `0.00%` | RoboDojo 42 误停率 **`3.95%`**（飙升 **`5.4×`**） |
| 采样频率 (`@ 4 Hz`) | `固定 2 Hz (FIFO / 降采样)` | `50.0% / 3.29–5.45%` | `12.5%` | `25.0–62.5%` | `2.79–3.88%` | 4 Hz 总误停 `3.02–4.61%` |
| 采样频率 (`@ 4 Hz`) | **`多频率 (1/2/4 Hz)`** | **`62.5% / 0.00%`** | **`37.5%`** | **`75.0%`** | **`0.00%`** | 4 Hz 总误停 **`0.00%` (`0/396`)**，**`3.0×` 位移成功率** |

---

### 4. 全 `42 / 42` 光追双臂 RoboDojo 零样本迁移（`168` 回合 / `3,427` 步）

在**零 RoboDojo 训练帧**前提下，同一份纯 LIBERO 训练的 LoRA 监控器零样本迁移至 Isaac Sim 5.1 **全部 `42/42` 双臂 ARX X5 任务**：

<p align="center">
  <img src="assets/fig3_robodojo_zeroshot.png" alt="全 42 任务零样本 RoboDojo 双臂迁移与 16.1x 误停下降效果" width="90%"/><br/>
  <sub><em>图 4：全 42 个双臂 RoboDojo 任务的跨仿真器与跨本体零样本迁移表现（<a href="assets/fig3_robodojo_zeroshot.pdf">矢量 PDF</a>）。</em></sub>
</p>

| 评测轨道与方法（零 RoboDojo 训练） | 静态误停率 | 语音叫停召回 | 叫停误停率 | 闲聊回复率 | 闲聊误停率 | 延迟 |
|---|---:|---:|---:|---:|---:|---:|
| **闭环 Isaac Sim（42 任务，168 回合，2 Hz）** — `Open-Loop` | `0.00%` | `0.0%` | `0.00%` | `0.0%` | `0.00%` | `0.0 ms` |
| **闭环 Isaac Sim（42 任务，168 回合，2 Hz）** — **`LiveRUA (Ours)`** | `1.72%` | **`100.0% (40/40)`** | **`0.00%`** | **`100.0% (40/40)`** | `0.40%` | `161.4 ms` |
| **离线流回放（42 任务，378 条流）** — `Naive JoyAI` | **`0.00%`** | `61.9%` | **`0.00%`** | `85.7%` | **`0.00%`** | `81.4 ms` |
| **离线流回放（42 任务，378 条流）** — `Zero-Shot JoyAI` | **`0.00%`** | `59.5%` | **`0.00%`** | **`100.0%`** | **`0.00%`** | `76.4 ms` |
| **离线流回放（42 任务，378 条流）** — **`LiveRUA (Ours)`** | `0.73%` | **`100.0%`** | **`0.00%`** | **`100.0%`** | `0.24%` | **`76.1 ms` (p50)** |

> 将轮询频率从 `5 Hz` 对齐至 `2 Hz` 使闭环零样本误停率降低 **`16.1×`**（`11.3% → 0.70%`，`24/3,427` 步），静态成功率由 `9.5%` 提升至 `11.9%`，并在所有到达 `RT_TRIGGER_STEP=12` 注入点的回合上实现 **`40/40`（`100%`）**语音叫停召回与闲聊回复（`40/42 = 95.2%`，另有 2 回合提前结束）。离线 378 条流回放实现 `0.00` 次/回合无故发言（Naive / 零样本 JoyAI 分别为 `1.48` / `0.07`）。在 `N=12` 组闭环 **`12 cm` 物理目标位移**（零语音）评测中，`LiveRUA` 零样本实现 **`12/12`（`100.0%`）**召回与 **`0.00%` 误停**（`153.5 ms`），保持 `75.0%` 成功率的同时缩短 `14%` 回合步数（`87.9 → 75.9`）并减少 `12%` 规划轮次（`13.8 → 12.2`），而 `Zero-Shot JoyAI` 与 `Decoupled VCD` 位移召回均为 `0.0%`。

---

### 5. 零样本 6-DoF 实体真机部署（`90` 次实测 + 仪表化 SSE 追踪）

在**零真实机械臂训练图像**条件下，于双卡 32 GB RTX 5090（`23.6 GB` BF16 监控器 + `31.1 GB` FP8 `Fast-RUA-27B-RL`）上以 `30 Hz` 部署到实体 **6-DoF 桌面机械臂**：

<p align="center">
  <img src="assets/fig5_real_robot_demo.png" alt="零样本实体 6-DoF 桌面机械臂真机部署演示" width="94%"/><br/>
  <sub><em>图 5：零样本 6-DoF 真机部署（0.00% 逐监控步误停）——桌面棋类 (a–b)、咖啡豆舀取 (c) 与积木规则切换 (d)。</em></sub>
</p>

#### 90 次零样本真机实测（每任务 `30` 次）

| 零样本真机任务（实时交互事件） | 中断 / 改道成功率 | 软着陆安全性 | 试验误停 (Trial FP) |
|---|---:|---:|---:|
| **桌面棋类**（持子空中语音叫停 + 安全回滚） | **`30/30`** | **`30/30`**（零掉落） | **`0/30`** |
| **咖啡豆舀取**（倒豆途中语音改道） | **`30/30`** | **`30/30`**（零洒豆） | **`0/30`** |
| **积木分类**（执行中形状→颜色规则切换） | **`30/30`** | `N/A（空臂切换）` | **`0/30`** |
| **总计（90 次真机试验，零真实训练帧）** | **`90/90 (100%)`** | **`60/60 (100%)`** | **`0/90 (0.0%)`** |

> `N/A（空臂切换）`：规则切换发生在空臂运动阶段，不涉及持物掉落或洒豆检查。`试验误停` 统计 90 次抢占与制动试验的按试验误停数；下表仪表化 SSE 追踪进一步验证 `0.00%` 逐监控步误停（`0/211`、`0/34`）以及约 `200 ms`（`0.2 s`）软着陆制动前的 `156.8–229 ms` 抢占触发延迟（触发加制动约 `357–429 ms`）。

#### 仪表化 SSE 延迟与逐监控步误停明细

| 仪表化真机追踪 | 测试场景 | 实测物理结果 | 洁净误停率 | 监控 / 抢占触发延迟 |
|---|---|---|---:|---:|
| **桌面棋类 — 影子验证 + 试验 1–4** | 静态、中英文闲聊、改道、空中抢占 + 闲聊 | `2/2` 双语闲聊、`286–288 ms` 搬运中回复、`1.15–1.16 s` 重规划 | **`0.00%` (`0/168`)** | `50.0–144.4 ms` 监控 |
| **桌面棋类 — 首触发急停** | 持子空中语音叫停 | 触发 `0.2 s` 保夹持软保持、安全归还并重新落子 | **`0.00%` (`0/43`)** | **`156.8 ms` 触发（`132 ms` TTFT）** / `1.69 s` 回滚 |
| **咖啡豆舀取 — 倒豆途中改道** | 倒豆过程语音改道 | 触发 `0.2 s` 软保持，**零洒豆** | **`0.00%` (`0/34`)** | **`229 ms` 倒豆触发** |
| **积木分类 — 规则切换** | 形状→颜色实时切换 | 错放回收并完成 **`6/6` 次抓取** | **`0.00%`** | 全双工 `2 Hz` 闭环 |

> 6 组仪表化桌面棋类追踪共覆盖 **`0/211`（`0.00%`）** 洁净监控步误停（影子验证 `0/10` + 试验 1–4 `0/158` + 首触发急停 `0/43`）；`156.8 ms` 为到达制动下发的触发延迟 `T_trigger`（较完整响应解码快约 `6.5×`），随后进入 `0.2 s` 软着陆保持。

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
# 终端 1：执行感知流式监控器（单卡中位延迟约 87.8 ms）
bash configs/serve_joyai_lora.sh /path/to/JoyAI-VL-Interaction /path/to/LiveRUA-JoyAI-VL-8B-LoRA

# 终端 2：冻结 RUA 规划器 — 原生未微调 Fast-RUA-27B-RL（单张 RTX 5090 或 B200 上以 FP8 运行）
bash configs/serve_fastrua_27b_fp8.sh /path/to/Fast-RUA-27B-RL
```

### 3. 运行 LIBERO-Live 闭环评测

> **前置依赖说明**：LIBERO-Live 与 RoboDojo 闭环评测钩子需搭配上游 `rua_harness`（Fast-RUA 执行框架）与对应仿真 Python 环境；核心单元测试（`pytest -v`）与流式监控器 / 适配组件可在纯 CPU 环境下直接独立运行。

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
├── assets/
│   ├── demos/                       # 自动播放轻量 GIF 预览与总览封面（高清 MP4 托管于 v1.0-demos）
│   └── fig{0,1,2,3,5}_*             # 可编辑 Draw.io、矢量 PDF 与论文高清 PNG 图表
├── configs/                         # Frozen-ViT LoRA 配置 YAML 与 vLLM 服务脚本
├── docs/
│   ├── ARCHITECTURE.md              # 异步三环协议、软着陆制动设计与代码范围说明
│   ├── TRAINING.md                  # 多阶段数据采集、Frozen-ViT LoRA 与多频率训练配方
│   ├── BENCHMARK.md                 # LIBERO-Live、Goal-Switch 与 RoboDojo 评测套件及基线范围
│   ├── REPRODUCIBILITY.md           # 数据划分、口径说明、多随机种子统计与已知局限性
│   └── REAL_ROBOT_GUIDE.md          # 硬件无关的 6-DoF 真机适配指南
├── src/liverua/
│   ├── observer.py                  # LiveObserver 与 StreamingEarlyPreemptObserver（<200 ms SSE 触发）
│   ├── events.py                    # 确定性物理扰动与语音事件注入器
│   ├── interruptible.py             # 5 步软着陆 InterruptibleArm 钩子与状态遥测
│   ├── planner_proxy.py             # 可选独立解码期取消工具（未用于任何评测闭环）
│   ├── benches/
│   │   ├── libero/                  # LIBERO-Live 闭环服务、评测运行器、多频率采集与 McNemar 统计
│   │   └── robodojo/                # 离线视频流评测、Isaac Sim 闭环钩子与 12 cm 位移评测
│   └── real_robot/
│       └── arm_adapter.py           # 非阻塞异步 6-DoF 通用真机适配层
└── tests/                           # 快速 CPU 单元测试套件（41 项单元测试）
```

> **代码范围透明披露**：
> - **预训练权重**：LoRA 权重已发布于 [heart666888/LiveRUA-JoyAI-VL-8B-LoRA](https://huggingface.co/heart666888/LiveRUA-JoyAI-VL-8B-LoRA)（约 `333 MB`）；基座模型（`jdopensource/JoyAI-VL-Interaction`、`Fast-RUA-9B-SFT`、`Fast-RUA-27B-RL`）均已在各自上游开源。
> - **完整基线与外部依赖说明**：`src/liverua` 已直接实现全部 8 种 `--observer-mode`（`none`、`naive_joyai`、`exec_aware`、`binary_stop`、`binary_stop_fwd`、`decoupled_vcd`、`oracle`、`oracle_sem`）、多频率 `--hz` / `--hz-choices` 采集（`collector.py`）、RoboDojo `12 cm` 位移评测（`benches/robodojo/eval_shift.py`）以及硬件无关的 `RobotHardwareInterface` + `ArmInterruptibleController`（另附基于 `piper_sdk` 的可选 `PiperHardwareInterface`）。LIBERO 闭环评测需额外安装上游 Fast-RUA 的 `rua_harness` 包。
> - **可选独立工具（`src/liverua/planner_proxy.py`）**：仅作为经单元测试验证的可选独立 OpenAI 兼容解码期取消工具提供，**未**在论文汇报的任何 LIBERO-Live、RoboDojo 或真机评测闭环中启用。

---

## 诚实局限性与实验审计

我们在 [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) 中记录了数据划分、统计口径、多随机种子结果与已知局限，论文明确披露的四项边界如下：
1. **慢速连续漂移（`0.045–0.08 m/s`）**：在机械臂自身显著运动掩盖下，离散 `384×384` RGB 帧轮询仅达到 `12.5%` 与 `0.0%` 召回率；叠加 `2×` 慢漂移过采样会抬高 RoboDojo 跨域静态误停率（`0.73% → 3.10%`）。
2. **统一模型重规划缺口**：测试的统一 7B–9B 模型虽保持 `0.00%` 闭环误停与 `98.11%` 离线 16 kHz 音频准确率，但缺乏抢占后重规划数据时目标切换完成率为 `0.0%`。
3. **评测范围边界**：RoboDojo 零样本基础规划器成功率为 `9.5–11.9%`；90 次 6-DoF 真机统计衡量的是抢占触发与软着陆制动可靠性而非完整重规划成功率；无步进进度遥测的随机扰动时刻评测仍有待进一步隔离纯运动学信号。
4. **部署显存与安全护栏**：恢复上限受限于冻结规划器；27B 部署需要双张 32 GB GPU（`23.6 GB` BF16 监控器 + `31.1 GB` FP8 规划器）；`156.8–229 ms` 快速触发与 `0.2 s` 软着陆制动需依赖底层关节限位护栏。

---

## 引用方式

如果 **LiveRUA** 对您的研究有所帮助，欢迎引用：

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

## 开源协议

本项目基于 [Apache 2.0 协议](LICENSE) 发布。
