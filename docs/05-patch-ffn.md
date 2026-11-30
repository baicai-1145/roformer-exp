# `patch_ffn` / `patch_ffn_fast`：用无损时间打包 `PatchSwiGLU` 翻过 `hourglass` 悬崖

## 1. 动机与 `SubRoformer` 启发

`hourglass` 踩到 −1.13 dB 悬崖后，对照 `SubRoformer`（`patch_size=(4, 1)` + 宏观 U-Net + `SiLUFusion`）做了 14 组受控消融（RTX 3080 Ti，MUSDB18-HQ 无损 16-bit FLAC，`l1_multistft`，`bs=4`，`EMA 0.999`，`seed=0`），结论收敛为三条硬定律：

1. **不能破坏 L0–L2 全帧率频率混合与 L0/L4 全帧 `PooledKVAttention`**：直接照搬 `SubRoformer` 宏观 `T/4` U-Net（缺少 L0 全帧长程注意力、压缩 L0–L2 频带帧率）会导致 `p10` 崩塌窗掉 2+ dB。
2. **门控必须在时间卷积之前**：`TemporalConvBlock`（先 `SwiGLU` 后 `DWConv(k=31)`）在频谱分离上显著优于 `TimeMixBlock`（先 `DWConv` 后 `SwiGLU`）；且 `GRN` 在 CPU 上带来 +32% 访存开销，不应保留。
3. **`SubRoformer` 真正可迁移的杀手锏是「无损时间打包（concat 通道换时间，零平均、零广播）」**：把 `static_stride` 中占 60% 算力的 `GELU FFN(mult=4)` 与有损广播 `BlockFeedForward` 替换为 **`PatchSwiGLU`**，就能在保住 L0–L2 全帧率铁律的同时把算力砍掉近一半、质量反而反超！

## 2. 机制

| 轴 / 层 | `static_stride` | `patch_ffn` | `patch_ffn_fast` |
|---|---|---|---|
| 时间轴 L0, L4 | `PooledKVAttention(s=4)` | 同左（全帧 Q，4 帧 KV） | 同左 |
| 时间轴 L1, L2, L3, L5 | `TemporalConvBlock(mult=4, k=31)` | `TemporalConvBlock(mult=1.5, k=31)` | `TemporalConvBlock(mult=1.25, k=31)` |
| 频率路由 L0–L2 | `StaticBandMixer`（全帧） | 同左（全帧） | 同左（全帧） |
| 频率路由 L3–L5 | `SlowBandAttention`（4 次循环 `bmm`） | 单次 `bmm` 融合 `SlowBandAttention`（`0.75×heads`, `v_dim=dim_head//4`） | 同左（`0.5×heads`, `v_dim=dim_head//4`） |
| 频率 FFN L0–L5 | L0–2 `GELU(4×)` + L3–5 `BlockFeedForward(s=4)` | 全层无损 **`PatchSwiGLU`**（stride `(1,2,2,4,4,4)`，隐藏宽 `(7/6, 1, 1, 1, 1, 1)×dim`） | 全层 **`PatchSwiGLU`**（stride `(1,2,2,4,4,4)`，隐藏宽 `(1, 0.75, ... )×dim`） |

同时，`SlowBandAttention` 的 `FAST["band_bmm"]` 路径已升级为将 `stride` 折叠进 `V` 列维的**单次 `torch.bmm`**（与原循环版实测 `max abs diff = 0.00e+00`，`static_stride` 与 `patch_ffn` 共同受益），并且全部变体已统一支持 **`BSRoformer` 与 `MelBandRoformer`**（顺手修复了 `MelBandRoformer` 在 CUDA `bf16` 下 `torch.view_as_complex` 报错的问题）。

## 3. 20k 同口径评测（MUSDB18-HQ 全 50 首 `num_overlap=4` + 164 窗）

统一在 RTX 3080 Ti（`bf16 b=4`）与 8 核 CPU（`fp32`）上标定（`bs_roformer`, `mlp_expansion_factor=2` for `patch_ffn`）：

| 模型 | 参数 | 3s GF (vs base) | 8s GF (vs base) | GPU 8s b4/样本 | CPU 3s (8t) | 164 窗中位 | **50 首全曲中位 SI-SDR** | **50 首中位 SDR** | **Active-3s 曲目中位** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | 24.59M | 336.0 (1.0×) | 1125.8 (1.0×) | 45.19 ms (1.0×) | 1593.2 ms (1.0×) | — | — | — | — |
| `pool_kv` | 21.58M | 187.8 (1.8×) | 507.0 (2.2×) | 31.65 ms (1.4×) | 887.6 ms (1.8×) | 4.778 dB | 4.385 dB | 5.661 dB | 5.402 dB |
| `static_stride` | 20.27M | 98.2 (3.4×) | 267.1 (4.2×) | 21.12 ms (2.1×) | 493.5 ms (3.2×) | 4.736 dB | 4.267 dB | 5.490 dB | 5.418 dB |
| **`patch_ffn` (`dim=192`)** | **11.88M** | **59.2 (5.7×)** | **162.9 (6.9×)** | **14.11 ms (3.2×)** | **229.6 ms (6.9×)** | **5.031 dB** | **4.436 dB** | **5.746 dB** | **5.648 dB** |
| **`patch_ffn` (`dim=160`)** | **8.88M** | **43.3 (7.8×)** | **120.4 (9.4×)** | **12.44 ms (3.6×)** | **199.6 ms (8.0×)** | 4.313 dB | 3.710 dB | 5.182 dB | 5.237 dB |

## 4. 50k 正式 `aw.yaml` 对齐长训结果（Ascend 950PR）

在单卡 Ascend 950PR 上按仓库历史 `aw.yaml` 完整配方（`bs=24`、`masked_loss(q=0.95, coarse=True)`、`grad_clip=0`、`attn/ff_dropout=0.1`、`AdamW(lr=5e-4, wd=0.01)` + `StepLR(40000, 0.9)`、EMA `0.999`、100% 独立随机 4-stem 混音 + `U(0.5, 1.5)` 响度增强）完成 **`patch_ffn`（`dim=192, mlp_expansion_factor=2`, 11.88M）** 50k 步训练。借助 `pymss_core.modules.bs_roformer.npu_fast`（批处理 `BandSplit/MaskEstimator`、Cube-Core `FastGemmSTFT/ISTFT`、NPU 融合 `RMSNorm`/`SwiGLU`/`DWConv`），稳态吞吐达 **`159.1 ms/step`（`150.8 samp/s`）**，全 50k 步仅耗时 **135.0 分钟**。

全部 10 个 EMA 节点均在**原版未包装 `BSRoformer(variant="patch_ffn")`（标准 `fp32` STFT/iSTFT）**上独立严格重载复核（与 `results/median-sisdr.csv` 完全同口径）：

| Step | `patch_ffn` (11.88M, `mlp=2`) | `baseline` (24.59M) | `pool_kv` (21.58M) | `static_stride` (20.27M) |
|---:|---:|---:|---:|---:|
| 5k | 5.2822 | 4.4670 | 5.0659 | 5.2363 |
| 10k | 6.3537 | 6.1826 | 6.8178 | 6.3730 |
| 15k | 7.0189 | 7.2399 | 7.7420 | 7.0883 |
| 20k | 7.6020 | 7.8945 | 7.9724 | 7.7052 |
| 25k | 7.8828 | 8.3216 | 8.2182 | 8.3155 |
| 30k | 8.3674 | 8.4702 | 8.7422 | 8.3774 |
| 35k | 8.8627 | 8.5701 | 8.8067 | 8.6254 |
| 40k | 8.9263 | 8.8119 | 9.0456 | 8.6983 |
| 45k | 9.0833 | 9.0258 | 9.4409 | 8.9329 |
| **50k** | **9.4726**（`fp32: 9.4689`） | **9.2946** | **9.4062** | **9.1030** |

- **56 窗同口径（50k 原版重载）**：中位 SI-SDR **`9.4726 dB`**（均值 `8.4642 dB`，`p10 = 1.874 dB`），以 **−51.7% 参数量、5.7×–6.9× 更低 FLOPs** 同时超过 `baseline`（**+0.178 dB**）、`pool_kv`（**+0.066 dB**）与 `static_stride`（**+0.370 dB**）。
- **MUSDB18-HQ 全 50 首测试集（50k 原版重载，`chunk_size=131584`, `num_overlap=4`）**：中位 SI-SDR **`7.947 dB`**（均值 `7.046 dB`，`p10 = 3.626 dB`），中位 SDR **`8.527 dB`**（均值 `8.191 dB`）。

## 5. 流式变体：`patch_ffn_stream`（~0.37s 前瞻）与 `patch_ffn_causal`（纯因果）

在老旧 x86 CPU（如 EPYC 7532 Zen 2 单节点 8 核）和移动端 CPU 上，直接单次喂入 24s 长音频会产生 `98.5 MB` 主干激活图打穿 L3 缓存（`RMSNorm` + `copy_` 带宽占 58% 总耗时）。将 L0/L4 `PooledKVAttention` 改为 **8s 滑窗环形 KV Cache**、L1/2/3/5 `TemporalConvBlock` 改为 **30 帧环形卷积缓存** 后，通过 `StreamingRoformer.separate_streaming(audio, t_step=64)` 可以把单包主干激活压到 **`3.05 MB`（L3 全驻留）**，EPYC 7532 8 核纯 PyTorch `fp32` 跑 24s 从 `6.89s` 直接砍半到 **`3.45s`（`6.9×` 实时，相对 `baseline` 实测快 `7.3×`）**，且流式切分与整段前向严格等价（`max_wav_diff = 8.48e-6`）。

50k `aw.yaml` 完全同配方实测对比（全 `11.88M, mlp=2`，原生 `BSRoformer` 严格重载）：

| 变体 | 前瞻延迟 | EPYC 7532 8 核 (24s / RTF) | 56 窗中位 (`fp32`) | 56 窗 `p10` | **全 50 首中位 SI-SDR** | **全 50 首中位 SDR** |
|---|---:|---:|---:|---:|---:|---:|
| `patch_ffn`（双向满血） | 整块 (8s) | `5063 ms` (`0.211`, 3×8s) | **9.4689 dB** | `1.874 dB` | **7.947 dB** | **8.527 dB** |
| **`patch_ffn_stream` ⭐** | **`~0.37s`** | **`3450 ms` (`0.145` / 6.9×)** | **`9.0331 dB`** | **`2.921 dB`** | **`7.821 dB`** (`−0.126`) | **`8.415 dB`** (`−0.112`) |
| `patch_ffn_causal` | `0.05s` | `3450 ms` (`0.145` / 6.9×) | `8.0809 dB` | `2.280 dB` | `7.126 dB` (`−0.821`) | `7.882 dB` (`−0.645`) |

## 6. 代码位置与用法

- `pymss_core/modules/bs_roformer/variants.py`：`PatchSwiGLU`、`PATCH_FFN_PROFILES`（含 `patch_ffn_stream` / `patch_ffn_causal`）、单次 `bmm` 融合 `SlowBandAttention`、`_FastNPUAsymDWConv1d`、`forward_roformer_variant_mask_core`
- `pymss_core/modules/bs_roformer/streaming.py`：`StreamingRoformer`、`StreamingState`（8s 环形 KV Cache + 30 帧卷积缓存 + 4 帧对齐前瞻缓冲）
- `pymss_core/modules/bs_roformer/npu_fast.py`：Ascend NPU 训练加速原语（`BatchedBandSplit`、`BatchedMaskEstimator`、`FastGemmSTFT/ISTFT`、`enable_npu_fast_training`、`export_standard_state_dict`）
- `pymss_core/modules/bs_roformer/bs_roformer.py` & `mel_band_roformer.py`：双模型统一支持 `variant="patch_ffn"` / `"patch_ffn_fast"` / `"patch_ffn_stream"` / `"patch_ffn_causal"`
- `pymsst` 训练：`pymsst train --model-type bs_roformer --variant patch_ffn_stream ...`
