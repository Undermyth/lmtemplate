# Language Model Training Template

<p align="center">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch" alt="PyTorch">
  <img src="https://img.shields.io/badge/Lightning-792EE5?style=for-the-badge&logo=lightning" alt="Lightning">
</p>

A lightweight and modular training template for language model pre-training and evaluation.

---

## Project Structure

```
.
├── module/
│   ├── attention.py       # Example Attention mechanism with RoPE and flash attention
│   ├── cache_utils.py     # KV-cache utilities
│   └── modeling.py        # HuggingFace-style architecture (RotaryEmbedding, Layer, LanguageModel, ModelForCausalLM)
├── data/
│   └── stream_parquet.py  # Streaming dataset loader for parquet files
├── model_0.4b.yaml        # Model scale spec: 0.4B
├── model_1.3b.yaml        # Model scale spec: 1.3B
├── train.py               # Training script (Lightning-based)
├── test.py                # Evaluation script (lm_eval-based)
├── model.py               # LightningModule wrapper with optimizer configuration
├── nan_tracer.py          # NanTrap: NaN/Inf 临界点捕捉（首次 NaN 时 dump 现场并中止）
├── reproduce_nan.py       # 离线复现 NanTrap 保存的临界点，定位 NaN 产生的算子
└── train_utils.py         # Training utilities (schedulers, step calculations)
```

---

## Dependencies

- **PyTorch** >= 2.7 (FSDP2 `fully_shard` + DTensor)
- **Lightning** >= 2.6 (`ModelParallelStrategy`)
- **dion** (`microsoft/dion`，统一 Muon 实现；`dion==0.1.0` 已验证)
- **Transformers** >= 4.0
- **lm_eval** (for evaluation)
- **flash-attn** (for efficient attention)
- **fla** (fast linear attention)
- **einops**, **jaxtyping**, **rich**

---

## Training

```bash
python train.py \
    --tokenizer-name meta-llama/Llama-2-7b \
    --parquet-path /path/to/training/data.parquet \
    --model-config model_0.4b.yaml \
    --seqlen 2048 \
    --micro-batch-size 6 \
    --ngpus 4 \
    --checkpoint-tokens 0.5 \
    --eval-per-checkpoint 2 \
    --optimizer muon \
    --lr 0.02 \
    --log-to-wandb \
    --wandb-project my-project \
    --wandb-runname my-run
```

### Key Training Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--tokenizer-name` | Pretrained tokenizer name or path | `meta-llama/Llama-2-7b` |
| `--parquet-path` | Path to training parquet file | **required** |
| `--model-config` | Model scale spec yaml (see below) | `model_0.4b.yaml` |
| `--seqlen` | Training sequence length | `2048` |
| `--micro-batch-size` | Batch size per GPU | `6` |
| `--ngpus` | Number of GPUs for DDP | `4` |
| `--optimizer` | Optimizer type (`adam` or `muon`) | `muon` |
| `--lr` | Learning rate | `0.02` |
| `--log-to-wandb` | Enable W&B logging | `False` |
| `--eval-tasks` | Comma-separated eval tasks | `None` |

### Muon Optimizer

Muon 统一使用 **dion**（`microsoft/dion`）的实现：一个优化器实例内部同时承载
正交更新（`algorithm="muon"`，2D 矩阵参数）与其内置 AdamW（`algorithm="adamw"`，
其余参数），DDP 与 FSDP 共用同一实现 —— DDP 传 DDP 的 `ProcessGroup`，
FSDP 传 1D `DeviceMesh`（与 `fully_shard` 完全相同的子网格）。

`muon.yaml` 中可覆盖的 dion 超参（默认值即对齐旧版 official `muon.py`
数值行为的经验最优组合，见 `parity_fsdp.py`）：

| 键 | 默认 | 说明 |
|----|------|------|
| `muon_nesterov` | `true` | Nesterov 动量（与 official MuonWithAuxAdam 一致） |
| `muon_adjust_lr` | `spectral_norm` | `spectral_norm` / `rms_norm` / `null`（不缩放） |
| `muon_use_polar_express` | `true` | Newton–Schulz 使用 dion 的 Polar Express 调度 |

分组的语义不变：embedding 10x lr、LM head 0.1x lr、2D 矩阵参数走 muon。

### 并行模式（`--parallel`）

| 模式 | 说明 |
|------|------|
| `ddp` | PyTorch DDP，已被大量前期实验验证 |
| `fsdp` | **FSDP2**（torch `fully_shard` / DTensor，经 Lightning `ModelParallelStrategy`）。替代原 ZeRO-1/2（DeepSpeed）：参数/梯度全分片，显存特性优于 ZeRO-2，且数值行为与 DDP 一致（`parity_fsdp.py` + 短训练 parity 验证 loss / param_norm / grad_norm 轨迹重合） |

说明：
- FSDP 模式通过 `configure_model()` 应用标准 `fully_shard` 配方（逐层 → embedding → 根模块），分片/梯度同步发生在 `data_parallel` 子网格上；
- **`--fsdp-reshard-after-forward {auto,true,false}`** 控制 forward 之后参数是否重新分片：

  | 取值 | 语义 | 显存 | 通信 |
  |------|------|------|------|
  | `auto`（默认） | 非根模块 forward 后重分片，根模块保持 | 最小 | backward 前多一次逐层 all-gather |
  | `true` | 所有模块 forward 后重分片 | 最小 | 同上 |
  | `false` | forward→backward 期间保持全量参数 | 多驻留 ≈ 一份未分片参数（bf16 下 0.4B ≈ 0.8GB） | 省去 backward 的重新 all-gather |

  **注意**：该开关只影响"forward 与 backward 之间"的参数驻留；FSDP2 在 backward 结束
  后**总是** reduce-scatter 梯度并重分片参数，因此它**不能**复现 ZeRO-2 的
  "参数/梯度常驻不分片、仅优化器状态分片"的粒度。实测（0.4B、seqlen 2048、mbs 4、
  4×4090/PCIe）：`false` 相比 `auto` 吞吐反而略低（1.41 vs 1.44 it/s，约 -2%）且
  显存更高——参数常驻会推迟下一轮 forward all-gather 的预取重叠。在该开关上寻优
  的收益很小；如需真正的并行粒度选择，见下条。
- **粒度选择的真实旋钮是网格形状**：`ModelParallelStrategy(data_parallel_size, tensor_parallel_size)`
  支持 HSDP（`fully_shard` 传 2D mesh → `(Replicate, Shard)`），dion 的 Muon 也支持
  （把 shard 子网格传给优化器）。但就本项目的目标规模（1.3B / 4×H100）而言，
  **DDP 本身就完全放得下**（参数+梯度+muon 动量 bf16 共 ~8GB + 激活），且是数值行为
  已被前期实验充分验证、通信量最小的路径；FSDP2 的价值在于更大模型时的显存余量与
  统一的实现栈，而非 1.3B 规模下的必需品。
- 中途 eval（lm_eval / niah generate）在 FSDP 模式下会先在 rank0 物化一份全量模型副本再评测（CUDA-graph decode 引擎只支持普通 Tensor 权重）；
- ZeRO 的 `--offload-optimizer` 在 FSDP 模式下不可用（会直接报错）；muon + `--grad-clip` 在两种模式下均可用（`torch.nn.utils.clip_grad_norm_` 原生支持 DTensor 梯度）。
- 数值一致性校验工具：`python -m torch.distributed.run --standalone --nproc_per_node=4 parity_fsdp.py`。

### Checkpointing

Checkpoints are saved every `--checkpoint-tokens` billion tokens. Evaluation runs `--eval-per-checkpoint` times within each checkpoint interval.

#### Resume from a specific checkpoint

Pass the explicit checkpoint path to `--resume-checkpoint`:

```bash
python train.py ... \
    --resume-checkpoint /path/to/checkpoints/0-1000.ckpt
```

- **DDP / FSDP 模式**的检查点都是单个 `.ckpt` 文件（FSDP 保存时在 rank0 物化全量 state_dict），直接传文件路径；
- 旧版 ZeRO（DeepSpeed）检查点目录型格式已随 `--parallel zero1/zero2` 一并移除，
  不再支持读取或续训。

#### Auto-resume to the latest checkpoint

用保留字 `latest` 让脚本自动扫描 `--checkpoint-dir`，找到其中**最新**的检查点并继续训练
（自动扫描目录中的单文件 `.ckpt`）：

```bash
python train.py ... \
    --checkpoint-dir ./checkpoints \
    --resume-checkpoint latest
```

- 目录为空或不存在时自动回退为**从头训练**（等价于不传 `--resume-checkpoint`），并打印提示；
- 按写入时间（mtime）判断新旧，目录型检查点取其内部最新分片文件的时间；
- 写入中的临时文件/目录（`.`、`tmp` 前缀）会被忽略，避免选中未写完的检查点；
- 解析出的实际路径会打印在启动日志中，并体现在配置表中。

---

## NaN 检测与临界点保存 (NanTrap)

训练中 loss / 梯度 / 权重出现 NaN 或 Inf 时，NanTrap 会在**第一次**出现非有限值的临界点
自动保存现场并中止训练，便于离线复现与定位。三个检测点（每步依次执行）：

1. **loss**  —— forward 之后、backward 之前检查 loss（含 aux_loss）
2. **grad**  —— backward 之后、grad clip / optimizer step 之前检查所有参数梯度
3. **weight**—— optimizer step 之后检查权重（兜底：捕捉"有限梯度被优化器污染成 NaN"的 bug）

DDP 下任一 rank 非有限会先跨 rank all-reduce，所有 rank 一起 dump 并中止，避免单 rank 提前退出卡死。
不传 `--nan-dump-dir` 时所有检测均为 no-op，训练零开销、零行为变化。

### 启用

```bash
python train.py ... \
    --nan-dump-dir ./nan_dump \        # 保存现场并中止
    --nan-dump-optimizer               # 可选：一并保存优化器状态（体积可能数 GB）
```

触发后现场保存在 `<nan_dump_dir>/rank{r}_step{s}_{ts}/` 下：

| 文件 | 内容 |
|------|------|
| `model.pt`   | 触发时（尚未被 step 污染）的模型权重 |
| `samples.pt` | 当前梯度累积窗口内的全部 micro-batch 样本 |
| `rng.pt`     | CPU / CUDA RNG 状态（dropout 等随机性复现用） |
| `meta.json`  | 触发类型、step、rank、grad_accum、micro_batch 位置、模型 config、git 版本等 |
| `optimizer.pt` | （可选）优化器状态 |

### 复现与定位

```bash
python reproduce_nan.py <dump_dir> [--anomaly] [--probe-samples 10]
```

脚本会原样重放窗口内样本的 forward / backward：

- forward 出现非有限 loss → 用 forward hooks 定位**第一个**出现 inf/NaN 的算子，并打印各层激活的 `max|.|` 轨迹；
- forward 有限但 backward 非有限 → 列出非有限梯度的参数，用 backward hooks 定位 NaN 产生层，`--anomaly` 可让 torch 直接报出 NaN 算子；
- `--probe-samples N` 用随机样本探测，区分"该样本触发"还是"权重已病态（任意样本都炸）"。

> 注意：若 dump 的权重本身已含 NaN（`meta.json` 中 `params_all_finite_at_dump=false`），说明属于
> optimizer 污染场景或检测点过晚，无法复现"首次" NaN。

---

## Evaluation

```bash
python test.py \
    --tokenizer-name meta-llama/Llama-2-7b \
    --checkpoint-path /path/to/checkpoint.pt \
    --model-config model_0.4b.yaml \
    --tasks hellaswag,winogrande,piqa
```

### Key Evaluation Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--tokenizer-name` | Pretrained tokenizer name or path | `meta-llama/Llama-2-7b` |
| `--checkpoint-path` | Path to model checkpoint | **required** |
| `--model-config` | Model scale spec yaml (see below) | checkpoint metadata, else `model_0.4b.yaml` |
| `--tasks` | Comma-separated list of lm_eval tasks | `hellaswag,winogrande,piqa` |

---

## Model Scale Configuration

The model scale is specified in a yaml file instead of being hard-coded in
`ModelConfig`. Every entry point (`train.py`, `test.py`, `fast_test.py`) selects
it via `--model-config <path>`; the path is resolved as given first (absolute or
cwd-relative), then relative to the repository root.

Default fields (semantics follow `module/modeling.py::ModelConfig`):

```yaml
vocab_size: 32000
n_layers: 24
dim: 1024            # 1.3B spec: 2048
rotary_dim: 128
n_heads: 8           # 1.3B spec: 16
expand_ratio: 4
rotary_base: 10000
```

Behavior and safety:

- Missing keys fall back to the `ModelConfig` dataclass defaults; **unknown keys
  fail loudly at load time** (if a branch's `ModelConfig` has different fields,
  adjust that branch's copy of the yaml instead of relying on silent ignores).
- Structural errors (`dim % n_heads != 0`, `rotary_dim > head_dim`, odd
  `n_layers`) are raised at config-load time.
- `train.py` prints a "Model Configuration" table and records the spec in
  `wandb.config.model` (alongside the optimizer config capture).
- Checkpoints are self-describing: `on_save_checkpoint` stores `model_config`
  in every Lightning checkpoint, so `test.py` rebuilds the matching config
  automatically (precedence: explicit `--model-config` > checkpoint metadata >
  `model_0.4b.yaml` fallback with a printed notice). A scale mismatch still
  fails loudly at the strict state-dict load.
- NanTrap dumps keep working unchanged: `meta.json` records the dataclass as a
  dict and `reproduce_nan.py` rebuilds it directly.
