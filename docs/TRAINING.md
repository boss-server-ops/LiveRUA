# Training the Frozen-ViT Execution-Grounded Streaming Monitor

> **Pre-trained Weights**: The LIBERO-trained `0.99%` Frozen-ViT LoRA checkpoint (`joyai_lora_v25`) is available on Hugging Face at **[heart666888/LiveRUA-JoyAI-VL-8B-LoRA](https://huggingface.co/heart666888/LiveRUA-JoyAI-VL-8B-LoRA)**.

## Key Design Lessons Learned Empirically

Our controlled ablations (5-seed core ablations across `8` unseen LIBERO-Live tasks, `N=40`/cell, plus 42-task RoboDojo and 4 Hz OOD tests) uncovered five decisive recipes for achieving **`0.0%` False Preemption Rate (FPR)** across `7,911` closed-loop LIBERO-Live ticks while retaining zero-shot cross-simulator and sim-to-real generalization:

1. **Multi-Phase Pick-Lift-Carry-Place Negatives Eliminate Static False Preemptions**:
   - When trained only on single-primitive `holding=False` reaches, closed-loop `static` FPR was **21.4% (6/28)** — 100% of false preempts occurred on the first tick of a new `goto` primitive after an inter-move pause or while the arm carried a grasped object (`holding=True`).
   - Switching to full multi-phase pick-lift-carry-place clips (with real MuJoCo `grip(0.0)`/`grip(1.0)`, `holding=True` carrying trajectories labeled `</silence>`, inter-primitive `wait()` pauses, and `sent` resets) drove closed-loop `static` FPR from **`21.4% → 0.0%`**.
2. **Execution-State Telemetry (`[EXEC_STATE]`) + 8-Frame Rolling Window (`W=8`)**:
   - Conditioning on `[EXEC_STATE]` helps distinguish self-motion from external disturbances: across `5` seeds (`N=40`), removing `[EXEC_STATE]` drops held-out target-shift recall by **`37.5` percentage points** (`87.5% → 50.0%`, $p=6.1\times 10^{-5}$) and shift SR to `22.5%`.
   - Collapsing `W=8` to `W=1` cuts shift recall by **`20.0` pp** ($p=0.039$) and shift SR by **`15.0` pp** ($p=0.031$) while introducing **`19/1,513`** false stops vs **`0/2,101`** for `W=8`.
3. **Disable Thinking Tokens (`qwen3_vl_nothink`)**:
   - Training with default `qwen3_vl` prepends `<think>\n\n</think>\n\n` before every `</silence>`, raising latency to `~132 ms`. Using `qwen3_vl_nothink` + `chat_template_kwargs: {"enable_thinking": false}` restores native **`87.8 ms`** offline median latency (`85–100 ms` silent ticks).
4. **Freeze Vision Tower & Multi-Modal Projector (`0.99%` Trainable Params)**:
   - Setting `freeze_vision_tower: true` and `freeze_multi_modal_projector: true` with LoRA `r=32, α=64` (87.3M trainable / 8.85B total) prevents overfitting to MuJoCo textures and enables zero-shot visual transfer to ray-traced Isaac Sim RoboDojo (`0.73%` offline static FPR, `0.70%` closed-loop overall FPR, `100%` recall on `12 cm` physical shifts) and physical 6-DoF hardware (`0/90` false stops across 90 trials). Unfreezing the ViT inflates RoboDojo 42-task static FPR by **`5.4×`** (`0.73% → 3.95%`).
5. **Multi-Rate Frequency-Aware Augmentation (`1/2/4 Hz`)**:
   - A fixed-rate `2 Hz` monitor deployed at `4 Hz` halves its physical horizon (`4 s → 2 s`), causing `3.02%` false stops and collapsing shift SR to `12.5%` (inference-only downsampling worsens FPR to `4.61%`).
   - Randomly subsampling training clips at `1`, `2`, and `4 Hz` (`--hz-choices 1,2,4`) with explicit elapsed-time telemetry eliminates `4 Hz` false stops (`0/396 = 0.00%` FPR) and triples `4 Hz` shift SR (`12.5% → 37.5%`). Note: combining multi-rate training with aggressive `2×` slow-drift oversampling degrades out-of-distribution RoboDojo static FPR (`0.73% → 3.10%`), so pure multi-rate augmentation is preferred.

---

## Step 1: Collect Zero-LLM Multi-Phase Streaming Data

To check the sample format without MuJoCo or `rua_harness`, run the collector in a separate output directory:

```bash
python -m liverua.benches.libero.collector --dry-run --out-dir ./data/liverua_dry_run
```

Inspect `train.json` for one synthetic example and `manifest.json` for `"num_train": 1` and `"num_val": 0`. The image paths are placeholders. The dry run does not generate frames or training shards.

Collection defaults to 2 Hz (every 10 control steps). Use `--hz 4` for a fixed rate or `--hz-choices 1,2,4` to sample a rate per clip with the shard's seeded RNG.

```bash
# Collect all 4 shards (shard-id 0..3) in parallel across GPUs or sequentially
for sid in 0 1 2 3; do
  python -m liverua.benches.libero.collector \
    --shard-id "$sid" --num-shards 4 --split train --clips-per-task 70 --out-dir ./data/liverua_sft
  python -m liverua.benches.libero.collector \
    --shard-id "$sid" --num-shards 4 --split val --clips-per-task 28 --out-dir ./data/liverua_sft
done

# Merge the 4 shard JSONL files and extract frame tars into ./data/liverua_sft/frames/
cat ./data/liverua_sft/train_shard0*.jsonl > ./data/liverua_sft/train.jsonl
cat ./data/liverua_sft/val_shard0*.jsonl > ./data/liverua_sft/val.jsonl
for t in ./data/liverua_sft/*_frames.tar; do tar -xf "$t" -C ./data/liverua_sft; done
```

Create `./data/liverua_sft/dataset_info.json` registering `liverua_train` and `liverua_val` for LlamaFactory:

```json
{
  "liverua_train": {
    "file_name": "train.jsonl",
    "formatting": "sharegpt",
    "columns": {"messages": "messages", "images": "images"},
    "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user", "assistant_tag": "assistant", "system_tag": "system"}
  },
  "liverua_val": {
    "file_name": "val.jsonl",
    "formatting": "sharegpt",
    "columns": {"messages": "messages", "images": "images"},
    "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user", "assistant_tag": "assistant", "system_tag": "system"}
  }
}
```

- **Strict Train/Val Split**: Tasks `t0..t7` across all 4 LIBERO suites (`32` tasks) for training; `t8..t9` (`8` completely held-out unseen tasks) for validation.
- **14-Slot Balanced Scenario Cycle**:
  - Preempt-free negatives (`6/14`): `normal_multiphase_silent` (×3), `normal_reach_silent` (×1), `human_distractor_reach` (×1), `human_distractor_carry` (×1).
  - Actionable positives (`8/14`): `sudden_shift` (×2), `moving_target` (×2, delayed start so reference frames precede drift), `goal_switch_bargein` (×2, grounded in real secondary scene objects), `human_bargein_reach` (×1), `human_bargein_carry` (×1).
- **Multi-Rate Collection**: Pass `--hz-choices 1,2,4` to `src/liverua/benches/libero/collector.py` to generate multi-rate (`1/2/4 Hz`) training streams with explicit elapsed-time telemetry tags.

## Step 2: Train Frozen-ViT LoRA with LlamaFactory

```bash
llamafactory-cli train configs/joyai_vl_frozen_vit_lora.yaml
```

- **Compute**: Single NVIDIA B200 (183 GB HBM3e) finishes 3 epochs over `1,883` multi-phase clips (`13,691` frames, `cutoff_len=12288`) in **~25 minutes** (`eval_loss = 0.0318` on `186` held-out unseen clips).
- **Storage tip**: Stage the dataset tar into `/dev/shm` before launching training to avoid shared-filesystem random-read stalls.
