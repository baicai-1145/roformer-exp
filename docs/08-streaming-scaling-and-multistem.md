# 08 — 零掉分流式热路径优化、论文 `cSDR` 对齐、`d12/dim384` 缩放法则与 53 轨多轨架构

本文档归档 2026-12-02 晚间定型战役的全部代码改动与 EPYC 7532 / Ascend 950PR 实测数据。

---

## 1. 0.000 dB 零掉分流式热路径优化与集成修复

### 1.1 集成修复
- `pymss_core/modules/bs_roformer/streaming.py`：`STREAMING_VARIANTS` 补全 `patch_ffn_stream_s4` 与 `patch_ffn_stream_s4_k15`。
- `pymss_core/modules/bs_roformer/variants.py`：清理 `PATCH_FFN_PROFILES` 中重复的 `patch_ffn_stream_s4` / `_k15` 定义，补全 `patchffnstreams4k15` 归一化别名。
- `StreamingRoformer.separate_streaming` 正式接入 **`MelBandRoformer`**（`freq_indices` 频带选取、复数 `scatter_add_` / `scatter_add_equivalent` 归约、`num_bands_per_channel_freq` 归一化与 `match_input_audio_length` 对齐）。

### 1.2 零掉分（`< 1e-4` 精确等价）热路径布局优化
1. **NHWC `(N, T, C)` 零拷贝 `TemporalConvBlock` + 单次大 SGEMM**（`variants.py` `_conv_forward_ntc`、`streaming.py` `_step_temporal_conv`）：
   - 在 x86 oneDNN/MKL-DNN CPU 上，连续 `(N, T, C)` 零拷贝视作 `channels_last` `(N, C, 1, T)` 喂给 `F.conv2d`，输出同样零拷贝回到连续 `(N, T_out, C)`；
   - 输出投影由 62 次小 `torch.matmul(weight, h)` 合并为单次大 BLAS `F.linear(h_ntc, w, b)`（单算子实测 2.15× 提速），残差加去掉 `.contiguous()`（保留最内维 `D` 连续 SIMD，1.68× 提速）；
   - 流式 `conv_u_buf` 稳态（`emit_t >= prev_len`）直拼紧凑 `u_work`，卷积缓存搬运量 −43%；
   - 非 oneDNN CPU（如 Apple Silicon）推理走无转置逐 tap `addcmul_`，绕开 PyTorch 逐 group `_slow_conv2d_forward`。
2. **`_step_pooled_kv` 去重计算与防内存泄漏**（`streaming.py`）：
   - 缓存 `kv_xn_pending` 复用归一化结果，消除 L0/L4 每帧第二遍 `RMSNorm` 与第二遍 `transpose`；
   - 新增 `_rotary_cos_sin_positions` 按 chunk 位置计算 RoPE `(cos, sin)`，彻底消除长流下 `rotary._pymss_cos_sin_cache` 按 chunk 递增的 $O(N^2)$ 缓存泄漏（16 chunk 缓存条目 `64 → ≤1`）；
   - KV 环形缓存先切片再 `cat`；滑动窗口掩码按相对偏移缓存复用（`_STREAM_KV_MASK_CACHE`）。
3. **推理态原地激活**：`not torch.is_grad_enabled()` 下启用 `F.silu(u).mul_(v)` 与 `gates.sigmoid_()`。*(实测验证 `SlowBandAttention` 6D 视图融合乘法会破坏 SIMD 反而慢 20%，明确放弃。)*

### 1.3 EPYC 7532 8 核 FP32 实测对比（单 NUMA `taskset -c 0-7`，5 次取最小值，2048 帧）

| 配置 | 最优 `T_step` | Min (ms) | Med (ms) | **Min RTF** | **实时倍数** | **vs Baseline (`1.050`)** | 降幅 |
|---|---:|---:|---:|---:|---:|---:|---:|
| BEFORE `BS patch_ffn_stream_s4` (hop640) | 64 | 3474.6 | 3532.0 | 0.1169 | 8.55× | 8.98× | — |
| **AFTER `BS patch_ffn_stream_s4` (hop640)** | **128 / 64** | **3221.2 / 3234.7** | **3320.9 / 3313.2** | **0.1084** | **9.23×** | **9.69×** | **−7.3%**（`t128` −15.1%） |
| BEFORE `BS patch_ffn_stream` (hop512) | 64 | 3549.0 | 3582.1 | 0.1493 | 6.70× | 7.03× | — |
| AFTER `BS patch_ffn_stream` (hop512) | 64 | 3353.8 | 3388.8 | 0.1410 | 7.09× | 7.44× | −5.6% |
| AFTER `BS patch_ffn_stream_s4_k15` (hop640) | 64 | 3342.7 | 3366.5 | 0.1125 | 8.89× | 9.34× | **比 `k=31` 更慢（证伪）** |
| **AFTER `MelBand patch_ffn_stream_s4` (hop640)** | **128** | **3434.0** | **3513.0** | **0.1155** | **8.66×** | **9.09×** | 流式基准 |

逐模块稳态 Profile（`BS s4 hop640`，`32× t_step=64`）：

| 模块 | BEFORE (ms / RTF) | AFTER (ms / RTF) | 降幅 | 优化后占比 |
|---|---:|---:|---:|---:|
| `time_conv`（L1/2/3/5） | 873.1 / 0.0294 | **613.3 / 0.0206** | **−29.8%** | 19.4% |
| `time_pkv`（L0/4） | 609.1 / 0.0205 | **502.3 / 0.0169** | **−17.5%** | 15.9% |
| `freq_static`（L0–2） | 482.6 / 0.0162 | **428.0 / 0.0144** | **−11.3%** | 13.5% |
| `freq_ffn`（L0–5） | 753.3 / 0.0253 | **702.5 / 0.0236** | **−6.7%** | 22.2% |
| `freq_slow`（L3–5） | 614.6 / 0.0207 | **581.6 / 0.0196** | **−5.4%** | 18.4% |
| `mask_est` / `band_split` | 344.4 / 0.0116 | 339.3 / 0.0114 | −1.5% | 10.8% |
| **稳态合计** | **3677.1 / 0.1237** | **3167.0 / 0.1066** | **−13.9%** | 100% |

> **新增证伪结论**：`k=15`（`patch_ffn_stream_s4_k15`）在 EPYC oneDNN 下实测反而略慢于 `k=31`（`0.1125` vs `0.1084`）且损失 `−0.12 dB`，正式放弃 `k=15`，定型生产配置保留 **`k=31`**（`patch_ffn_stream_s4 + hop640 + kv69`）。

---

## 2. 对齐 BS-RoFormer 原论文的 MUSDB18-HQ 50 首 `cSDR` 实测

在 Ascend 950PR 上对 MUSDB18-HQ `test` 全部 50 首完整立体声曲目跑了严格对齐 BSS Eval v4 口径的 `cSDR`（1s 不重叠窗 `win=44100, hop=44100`、512-tap 立体声 MIMO FIR 失真投影、静音窗跳过 `NaN`、单曲中位 → 50 首中位）并同步输出 SDX 口径 `uSDR` 与 `FULL-50 SI-SDR`：

| 模型 | 参数量 | 推理模式 | EPYC 8 核 FP32 | **论文 `cSDR` (med)** | **`uSDR` (SDX)** | **`SI-SDR` (FULL-50)** |
|---|---:|---|---:|---:|---:|---:|
| `patch_ffn`（离线 50k 参照） | 11.88M | OLA (`131584×4`) | ~4.7× 实时 | **9.719 dB**（mean 8.314） | 8.524 dB | 7.946 dB（p10 3.626） |
| **`patch_ffn_stream_s4 + hop640 + kv69`** | **12.32M** | **OLA (`131584×4`)** | — | **9.596 dB**（mean 8.297） | **8.637 dB**（+0.113） | **8.014 dB**（+0.068） |
| **`patch_ffn_stream_s4 + hop640 + kv69`** | **12.32M** | **单遍流式 (`t_step=64`)** | **9.23× 实时 / 9.69× vs base** | **9.365 dB**（mean 8.086） | **8.581 dB**（+0.057） | **7.969 dB**（+0.023） |

- `uSDR` / `SI-SDR` 与 `docs/05`、`docs/07` 历史记录精确吻合（差值 `≤ 0.003 dB`）。
- 仅 `12.32M`（`d6, dim=192`，50k 步、仅 MUSDB18-HQ）已达 **`9.596 dB cSDR`**（OLA）/ **`9.365 dB cSDR`**（单遍无 OLA 纯流式），且在整曲 `uSDR` 与 `SI-SDR` 上反超离线 `patch_ffn`。

---

## 3. 大参数旗舰尺度（`d12, dim=384`）深度泛化与次线性缩放法则

### 3.1 为什么朴素放大到 `d12, dim=384` 会让单遍加速比从 `9.69×` 掉到 `7.81×`
- 原版 BS-RoFormer 从 `dim=192 → 384` 时 `heads=8, dim_head=64`（内部宽度 512）不变，`d6/192 → d12/384` 总耗时只涨 **`3.27×`**（`RTF 1.050 → 3.4318`）。
- 朴素缩放下我们的 `StaticBandMixer`（`v_width=384` 比 `SlowBandAttention` 宽 4 倍）、`TemporalConvBlock`（`1.5×dim`）、`PatchSwiGLU`（80 MB 权重打穿 EPYC 16 MB L3）全按 $O(\text{depth} \cdot \text{dim}^2)$ 暴涨 8×，导致总耗时涨 **`4.06×`**。

### 3.2 四类缩放原则（已落入 `variants.py`，`dim <= 192, depth == 6` 逐位兼容）
- **随 `depth` 涨**：`patch_ffn*` 泛化至任意 `depth >= 2`（`depth=12`：`PooledKV` 位于 `(0, 4, 8, 10)` 占 1/3、`Static`/`Slow` 对半分 `6/6`、`PatchSwiGLU` stride `(1, 4×11)`）。
- **随 `dim` 涨（核心容量）**：残差流 `dim`、`BandSplit`、`PatchSwiGLU` `hidden`（`dim > 192` 时 L0 趋近 `1.0d = 384`，L1+ 趋近 `2/3 d = 256` 保 L3 缓存）。
- **随 `dim` 次线性 / 封顶（路由带宽）**：
  - `StaticBandMixer` 支持独立 `v_width`，超过 192 时封顶 **`192`**；
  - `TemporalConvBlock` 隐藏宽按 `sqrt(dim / 192)` 次线性缩放（`dim=384 → h=208`）；
  - `SlowBandAttention` 保持固定 **`6` 头（`dv=16, v_width=96`，命中 SDPA 快路径）**、`PooledKVAttention` 保持固定 **`2` 头**；
  - `MaskEstimator` 在 `dim=384` 下推荐 **`mlp_expansion_factor=1`**（中间宽封顶 `384`，避免 24.6M–49.3M 无效 Layer 1 膨胀）。
- **完全固定（音频物理尺度）**：频带数（62 / 60）、`hop=640`、`stride=(1,4...)`、`kv_win=69`、`la=6`、`rpad=6`、`conv_k=31`。

### 3.3 EPYC 7532 8 核 FP32 `d12, dim=384` 实测演进

| 配置（`d12, dim=384`） | 参数量 | 最优 `T_step` | Min RTF | 实时倍数 | **vs Baseline 8s (`3.4318`)** |
|---|---:|---:|---:|---:|---:|
| 原版 `BS baseline` (`hop512, mlp4`) | 98.19M | 8.0s 块 | 3.4318 | 0.29× | 1.00× |
| 朴素缩放 `BS s4` (`mlp=2`) | 53.96M | 64 | 0.4396 | 2.27× | 7.81× |
| 8/3 头缩放 `BS s4` (`mlp=1`) | 34.58M | 32 | 0.3792 | 2.64× | 9.05× |
| **固定 6/2 头缩放 `BS s4` (`mlp=1`)** | **33.44M**（−66%） | **64** | **0.3683** | **2.72×** | **9.32×** |
| **固定 6/2 头缩放 `MelBand s4` (`mlp=1`)** | **37.54M** | **64** | **0.3413** | **2.93×** | **10.05×** |

---

## 4. 多轨（4 轨 → 53 轨）$O(1)$ 共享基底掩码与紧致稀疏推理

### 4.1 痛点
原版 BS-RoFormer / Mel-Band-RoFormer 对每轨独立复制一整套 `MaskEstimator` 并对所有轨执行 `iSTFT`。扩展到 53 轨（如大词表多乐器分离）时：
- `d6, dim=192` 下参数量暴涨至 **415.43M（1.66 GB）**，`MaskEstimator` 反占 85%+ 耗时；
- `d12, dim=384` 下更会膨胀到 **653M–2.61B 参数**。

### 4.2 `SharedMultiStemMaskEstimator`（`pymss_core/modules/bs_roformer/multistem.py`）
对 `patch_ffn*` 变体且 `num_stems > 1` 自动启用（单轨与 `baseline` 不受影响，零额外内存构造，不先分配 `S` 份原生 `MaskEstimator`）：
1. **共享频带 Layer 1 主干（$O(1)$）**：全轨共享单次 `grouped_linear` + `Tanh`，稀缺乐器共享全数据频谱特征；
2. **多头全分辨率复数基底 GLU（$O(1)$）**：每频带生成 `K=16 × 32 = 512` 通道复数基底掩码，保住 Layer 2 精细频率分辨率；
3. **帧级频带池化 `StemPresenceGate` 回注**：只沿频带池化（严格保持流式等价 `< 1e-4`），将活跃乐器集合广播回所有频带路由层抑制跨乐器串扰，同时输出端抑制静音轨泄露并暴露 `last_presence_logits` 供 BCE 辅助监督；
4. **全程紧致稀疏流式推理**：设置 `presence_threshold > 0`（如 `0.05`）时，通过 `forward_active` 与 `StreamingRoformer.separate_streaming(..., return_active_only=...)` 全程仅对活跃轨执行路由、`bmm`、`scatter_add_` 与 `iSTFT`，消除静音轨零张量拷贝与 `iSTFT`。

### 4.3 EPYC 7532 8 核 FP32 端到端全链路实测（含 `STFT + 流式 + 还原 + iSTFT`，14.86s 立体声）

| 规格与配置 | 参数量 | 端到端 Min (ms) | **端到端 RTF** | **实时倍数** | 相对原生 53 轨 / 相对单轨 |
|---|---:|---:|---:|---:|---|
| `d6_192` BS `S=1`（单轨参考） | 12.32M | 1663.2 | 0.1119 | 8.93× RT | 1.00× |
| `d6_192` BS `S=4` 原生 | 35.58M | 2255.1 | 0.1518 | 6.59× RT | +35.6% |
| **`d6_192` BS `S=4` 共享头（稠密 4/4）** | **15.11M**（−58%） | **2128.7** | **0.1433** | **6.98× RT** | +28.0% |
| `d6_192` BS `S=53` **原生** | **415.43M** | 9199.2 | 0.6191 | 1.62× RT | 原生基准（+453%） |
| `d6_192` BS `S=53` 共享头（稠密 53/53） | **15.22M**（27.3× 小） | 4242.1 | 0.2855 | 3.50× RT | **2.17× 快** |
| **`d6_192` BS `S=53` 共享头（稀疏 6/53，完整 53 轨）** | **15.22M** | **2139.1** | **0.1439** | **6.95× RT** | **4.30× 快（≈4 轨速度）** |
| `d6_192` Mel `S=53` 共享头（稀疏 6/53） | 19.78M | 2623.7 | 0.1766 | 5.66× RT | — |
| `d12_384` BS `S=1`（单轨旗舰 `mlp=1`） | 33.44M | 5963.1 | 0.4013 | 2.49× RT | 1.00× |
| **`d12_384` BS `S=4` 共享头（稠密 4/4）** | **37.83M** | **6267.8** | **0.4218** | **2.37× RT** | **仅 +5.1%** |
| `d12_384` BS `S=53` 共享头（稠密 53/53） | 37.95M | 8751.2 | 0.5889 | 1.70× RT | +46.7% |
| **`d12_384` BS `S=53` 共享头（稀疏 6/53，完整 53 轨）** | **37.95M** | **6625.7** | **0.4459** | **2.24× RT** | **仅 +11.1%** |
| **`d12_384` BS `S=53` 共享头（稀疏 6/53，`active_only`）** | **37.95M** | **6586.8** | **0.4433** | **2.26× RT** | **仅 +10.5%** |
| `d12_384` Mel `S=53` 共享头（稀疏 6/53，`active_only`） | 43.04M | 6950.2 | 0.4677 | 2.14× RT | — |

---

## 5. 待验证训练清单（架构与速度已闭环，剩余均为训练验证）
1. **4-stem / Drums 瞬态验证**：验证 `hop=640 + stride=4` 对鼓点 2–5 ms 瞬态及 Bass/Other 的质量影响，并验证 `SharedMultiStemMaskEstimator` 相对独立多头在 4-stem 上的质量表现。
2. **`Mel-Band-RoFormer` 50k 实训**：验证 `patch_ffn_stream_s4 + hop640` 在 60 重叠 Mel 带上的质量表现。
3. **`d12, dim=384` 旗舰实训**：验证次线性缩放法则在 12 层大规格上追平/超越原论文 MUSDB18-HQ `10.1–10.5 dB cSDR`。
4. **纯净从零 StepLR 50k 闭环**：脱离热启动链直接从零复现 `patch_ffn_stream_s4 + hop640`。
