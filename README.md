# roformer-exp

BS-RoFormer 结构实验的整理仓库。把历史上散落在各实验分支里的模型改动收敛成一套**机制命名**，
代码分别落在三个 submodule 里，本仓库只保留 pin、实验协议、结论和纯文本指标。

## 目录结构

```
roformer-exp/
├── pymss-core/    # submodule, 分支 roformer-exp — 模型与结构变体
├── pymss/         # submodule, 分支 roformer-exp — 推理与权重加载
├── pymsst/        # submodule, 分支 roformer-exp — 训练 / 评估 / NPU 跑法
├── docs/          # 实验过程与结论
└── results/       # median SI-SDR 曲线与成本表（纯文本）
```

三个 submodule 都从 `pymss-project:main` fork 出 `roformer-exp` 分支，只带本实验链需要的改动，
不含权重（`.pt`/`.ckpt`）、训练日志和一次性探针脚本。

## 变体一览

`model.variant` 一行配置切换结构，参数在 `pymss_core.modules.bs_roformer.variants`：

| `model.variant` | 机制 | 参数 | 50k 中位 SI-SDR |
|---|---|---:|---:|
| `baseline` | 原版双轴 6+6 全 attention | 24.59M | 9.295 dB |
| `conv_time` | 时间轴全换 gated DWConv(k=31) | 21.85M | 8.609 dB |
| `conv_time_d8` | 并行空洞卷积 `{1, 8}` + gate dropout | 21.93M | — |
| `conv_time_d16` | 并行空洞卷积 `{1, 4, 16}` + gate dropout | 22.00M | 9.038 dB |
| `pool_kv` | 4 层卷积 + 2 层 KV 4 帧池化 attention | 21.58M | 9.406 dB |
| `static_stride` | `pool_kv` 时间轴 + 频率轴分层降帧率 | 20.27M | 9.103 dB |
| `hourglass` | 时间 + 频率双轴按层降帧率（均衡） | 20.27M | 7.182 @25k |
| `hourglass_fast` | 同上，更激进 | 20.26M | 7.807 @45k |
| `patch_ffn` | `pool_kv` + 瘦身门控卷积 + 单 `bmm` `SlowBandAttention` + 无损时间打包 `PatchSwiGLU` | 11.88M* | **9.473 dB** |
| `patch_ffn_stream` | 同 `patch_ffn`，8s 滑窗 `PooledKV`（`+8 blk` 前瞻）+ 非对称卷积（`23,7`），支持 `StreamingRoformer` 环形缓存流式（~0.37s 前瞻） | 11.88M* | 9.033 dB |
| `patch_ffn_stream_s4` | **定型生产配置**：`stride(1,4×)` FFN + `hop640` + `kv69`（4s 窗）+ 零拷贝 NHWC 流式优化；支持任意 `depth>=2` 次线性缩放与 `SharedMultiStemMaskEstimator`（4~53 轨 $O(1)$） | 12.32M* (`d6`) / 33.44M (`d12`) | **9.117 dB**（**9.60 dB cSDR**） |
| `patch_ffn_causal` | 同 `patch_ffn_stream`，严格纯因果（0 前瞻，仅 46.4 ms 块粒度） | 11.88M* | 8.081 dB |
| `patch_ffn_fast` | 同 `patch_ffn`，更紧凑的卷积/FFN/慢带注意力宽度 | 11.20M* | — |

\* `mlp_expansion_factor=2`（`dim=192` 下 `patch_ffn` 约 `11.88M / 59.2 GF`，`dim=160` 下约 `8.88M / 43.3 GF`），支持 `BSRoformer` 与 `MelBandRoformer`。

变体名接受展示写法（`PoolKV`、`ConvTime-D16`、`Hourglass-Fast` 等），内部统一归一化成 snake_case。

## 用法

训练（`pymsst`）：

```bash
pymsst train --model-type bs_roformer --config-path config.yaml \
  --data-root /path/to/musdb18hq --results-path runs/static_stride \
  --variant static_stride
```

也可以直接写进配置，推理侧同样生效：

```yaml
model:
  dim: 192
  depth: 6
  freqs_per_bands: [...]   # 62 带
  variant: static_stride
```

推理（`pymss`）：配置里带 `variant` 的 checkpoint 直接按 `auto` 加载，无需额外参数。

`patch_ffn*` 变体已支持任意 `depth>=2`（`dim>192` 自动启用次线性缩放，`num_stems>1` 自动启用 `SharedMultiStemMaskEstimator`）；其余早期变体要求 `depth=6`。全部变体均要求 `skip_connection=false`，且不能与 `conformer` / `use_pope` 组合（构造时会显式报错，不会静默降级）。

## 文档

| 文档 | 内容 |
|---|---|
| [`docs/00-overview.md`](docs/00-overview.md) | 命名对照、评测协议、主表、已证伪方向、工程约束 |
| [`docs/01-time-axis.md`](docs/01-time-axis.md) | `conv_time` 系列与上下文消融（为什么卷积补不满长程） |
| [`docs/02-pool-kv.md`](docs/02-pool-kv.md) | `pool_kv`：为什么只留 2 层 attention 能反超 baseline |
| [`docs/03-static-stride.md`](docs/03-static-stride.md) | 频率轴分层重构与冻结权重审计 |
| [`docs/04-hourglass.md`](docs/04-hourglass.md) | 双轴降帧率的 −1.1 dB 悬崖与停止理由 |
| [`docs/05-patch-ffn.md`](docs/05-patch-ffn.md) | `patch_ffn`：从 `SubRoformer` 提取无损时间打包 `PatchSwiGLU` 翻过悬崖 |
| [`docs/06-distillation-and-compression.md`](docs/06-distillation-and-compression.md) | 蒸馏、低秩探针、激活秩审计与 `stride 2→4` 推进战役 |
| [`docs/07-overnight-campaign.md`](docs/07-overnight-campaign.md) | `StepLR` 管道审计、微调天花板、`kv69` 免费午餐与 `hop640` 生产配置 |
| [`docs/08-streaming-scaling-and-multistem.md`](docs/08-streaming-scaling-and-multistem.md) | 零掉分流式布局优化（EPYC 9.69×）、论文 50 首 `cSDR`（9.60 dB）、`d12/dim384` 次线性缩放（10.05×）与 53 轨 `SharedMultiStemMaskEstimator` |

指标：`results/median-sisdr.csv`（逐 5k step 曲线）、`results/cost.csv`（参数/FLOPs/延迟/step 时间）。

## 评测协议

MUSDB18-HQ `test`，45 首 × 4 窗 = **56 窗**，EMA 权重，逐窗 SI-SDR 取中位，所有臂共用同一窗口列表与推理参数
（`dim_t=256`、`num_overlap=4`、`chunk_size=131584`）。

Ascend NPU 参考数值路径：

```bash
S2_DEVICE=npu S2_NPU_SWIGLU=0 S2_NPU_ROPE=0   # 不设 S2_TRITON / S2_SDPA / S2_OPT，AdamW + EMA
```

## 已知坑

- **非连续参数会让 NPU 优化器崩**：`q.T` 直接当参数保存时 `NpuFusedAdamW` 报
  `Tensors to combine must be contiguous.`，所有 `band_up` 一律 `.contiguous()`（有测试守着）。
- **`.mean()` 在 Ascend 上是显性开销**：`ReduceMean + RealDiv` 两条 op，块均值改用 `sum * (1/stride)`。
- **不要用 `repeat_interleave` + 裁剪做块广播**：`index_select` 一次 gather 等价且不过 4 倍中间量。
- **CPU fp32 快路径必须保留**：`FAST["rms_norm"]`、`FAST["rope_no_cat"]`，不要去追 `torch.compile`（实测 1.01×）。
