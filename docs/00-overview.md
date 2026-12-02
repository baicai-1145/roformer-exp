# BS-RoFormer 结构实验总览

本仓库把散落在多个实验分支里的 RoFormer 结构改动整理成一套**可复用的机制命名**，代码落在三个包里，这里只保留
实验协议、结论和量化结果。

- `pymss-core`（submodule，分支 `roformer-exp`）— 模型与模块，所有结构变体在这里
- `pymsst`（submodule，分支 `roformer-exp`）— 训练 / 评估 / Ascend NPU 跑法
- `pymss`（submodule，分支 `roformer-exp`）— 推理与权重加载
- 本仓库 — submodule pin、文档、`results/` 纯文本指标

## 1. 命名对照

历史实验用 `S / S2 / H2 / H3 / H4 / H4s` 这类代号，代码里统一改成机制名，代号不再出现在标识符里：

| 历史代号 | 机制名（`model.variant`） | 参数量 | 机制一句话 |
|---|---|---:|---|
| A / baseline | `baseline` | 24,591,340 | 原版 BS-RoFormer，6 层时间 + 6 层频率全 attention |
| S | `conv_time` | 21,852,956 | 时间轴 attention 全部换成 gated DWConv(k=31) 卷积块 |
| — | `conv_time_d8` | 21,926,684 | 同上，并行空洞卷积 `{1, 8}` + gate dropout（未训练到 50k） |
| S2 | `conv_time_d16` | 22,000,412 | 同上，并行空洞卷积 `{1, 4, 16}` + gate dropout |
| H2 | `pool_kv` | 21,582,624 | 4 层卷积 + 2 层 KV 4 帧池化的时间 attention（第 0、4 层），频率轴不动 |
| H3 | `static_stride` | 20,274,048 | `pool_kv` 时间轴 + 频率轴分层重构（前 3 层静态带混合，后 3 层 4 帧 block 路由） |
| H4 | `hourglass` | 20,267,200 | 时间轴与频率轴都按层分配 stride / 潜带数，均衡档 |
| H4s | `hourglass_fast` | 20,264,896 | 同 `hourglass`，更激进的 stride 分配 |
| — | `patch_ffn` | 19,626,234（`mlp=4`）/ 11,882,490（`mlp=2`） | `static_stride` + 全层无损 4 帧 `PatchSwiGLU` + 精简时间卷积(`mult=1.5`) + 单 BMM 融合 `SlowBandAttention`（同时支持 `BSRoformer` 与 `MelBandRoformer`） |
| — | `patch_ffn_stream` | 19,626,234（`mlp=4`）/ 11,882,490（`mlp=2`） | 同 `patch_ffn`，8s 滑窗 `PooledKV`（`kv_la=8 blk`）+ 非对称卷积（`23,7`，~0.37s 前瞻），支持 `StreamingRoformer` L3 缓存驻留流式推理 |
| — | `patch_ffn_causal` | 19,626,234（`mlp=4`）/ 11,882,490（`mlp=2`） | 同 `patch_ffn_stream`，严格纯因果（0 前瞻，`conv_rpad=0, kv_la=0`） |
| — | `patch_ffn_fast` | 18,940,916（`mlp=4`）/ 11,197,172（`mlp=2`） | 同 `patch_ffn`，时间卷积 `mult=1.25`，面向极致速度档 |

参数量的指纹式一致（逐位相同）是迁移正确的直接证据：`2350 -> 20,274,048` 等数字与历史实验记录完全对齐。

## 2. 评测协议

- 数据：MUSDB18-HQ `test`，45 首，每首 4 个窗口 → **56 个窗**（其余窗口因长度不足被跳过）
- 权重：EMA 权重，不微调
- 指标：逐窗 SI-SDR（dB）取**中位**
- 推理参数在所有臂之间完全一致（`dim_t=256`、`num_overlap=4`、`chunk_size=131584`）
- Ascend NPU 参考数值路径：`S2_DEVICE=npu S2_NPU_SWIGLU=0 S2_NPU_ROPE=0`，不用 `S2_TRITON / S2_SDPA / S2_OPT`，
  AdamW + EMA

主表见 `results/median-sisdr.csv`，成本见 `results/cost.csv`。50k 汇总：

| 变体 | 50k 中位 dB | vs baseline | 参数 | 单次前向（NPU, b=1, 131584 采样） |
|---|---:|---:|---:|---:|
| `baseline` | 9.295 | — | 24.59M | — |
| `conv_time` | 8.609 | −0.69 | 21.85M | — |
| `conv_time_d16` | 9.038 | −0.26 | 22.00M | — |
| `pool_kv` | 9.406 | +0.11 | 21.58M | — |
| `static_stride` | 9.103 | −0.19 | 20.27M | 97.1 GFLOP / 10.9 ms |
| `hourglass` | 7.182 @25k | −1.13 @25k | 20.27M | 58.1 GFLOP / 7.7 ms（−40.2%） |
| `hourglass_fast` | 7.807 @45k | −1.13 @45k | 20.26M | 51.8 GFLOP / 7.1 ms（−46.7%） |
| `patch_ffn` | **9.473** | **+0.18** | **11.88M**（`mlp=2`） | **59.2 GFLOP / 5.2 ms**（−39.0%，950PR） |
| `patch_ffn_stream` | 9.033 | −0.26 | 11.88M（`mlp=2`） | 59.2 GFLOP / EPYC 8 核流式 6.9× 实时（~0.37s 前瞻） |
| `patch_ffn_causal` | 8.081 | −1.21 | 11.88M（`mlp=2`） | 59.2 GFLOP / EPYC 8 核流式 6.9× 实时（纯因果） |

`hourglass` 与 `hourglass_fast` 的对照必须按同 step 比较，见 `docs/04-hourglass.md`。

## 3. 文档索引

| 文档 | 内容 |
|---|---|
| `docs/01-time-axis.md` | 时间轴：`conv_time` / `conv_time_d8` / `conv_time_d16`，以及「S 为什么落后 A」的上下文消融 |
| `docs/02-pool-kv.md` | `pool_kv`：4 层卷积 + 2 层池化 KV attention，超越 baseline 的原因 |
| `docs/03-static-stride.md` | `static_stride`：频率轴分层重构，以及频率轴冻结权重审计 |
| `docs/04-hourglass.md` | `hourglass` / `hourglass_fast`：双轴降帧率，−1.1 dB 悬崖与停止理由 |
| `docs/05-patch-ffn.md` | `patch_ffn` / `patch_ffn_fast`：突破 hourglass 悬崖，50 首完整测试集胜出 `pool_kv` / `static_stride` 且 GFLOP 再降 40%+ |
| `docs/06-distillation-and-compression.md` | 蒸馏证伪、低秩与激活秩审计、`stride 2→4` 质量反超 |
| `docs/07-overnight-campaign.md` | `StepLR` 管道审计、微调天花板、`kv69` 零训练免费午餐与 `hop640` 生产定型 |
| `docs/08-streaming-scaling-and-multistem.md` | 0.000 dB 流式热路径优化（9.69×）、论文 `cSDR`（9.60 dB）、`d12/dim384` 缩放法则（9.32×–10.05×）与 53 轨共享基底多轨头 |

## 4. 已被证伪的方向

这些改动都实测过、明确掉分，不要再做：

| 方向 | 结果 |
|---|---|
| 时间池化 `L0.freq_ffn` | 占残差的 0.94，不能池化 |
| 时间池化 `L1` 的 MSC | 细瞬态 MSC 不能池化 |
| 池化 3–5 层 freq-attn 的 query（`gavg31` / `gavg12`） | −1.82 / −4.33 dB |
| K/V 都用 31 组池化（`xres`） | −0.67 dB，p10 −3.49 dB |
| block 内广播代替插值（`ffinterp4_all`） | −13.17 dB |
| 62 带压成 8–12 组 / BandUNet | −5 ~ −9 dB |
| 频率轴 0–2 层降帧率（`hourglass`、`hourglass_fast` 都踩到） | −1.1 dB 悬崖 |
| 时间卷积核 `k=31 → 15`（`patch_ffn_stream_s4_k15`） | EPYC 实测反慢（RTF `0.1125` vs `0.1084`）且掉 `−0.12 dB` |
| `SlowBandAttention` 6D 视图融合门控乘法 | 破坏 CPU SIMD 向量化，单算子慢 20% |

## 5. 工程约束

- CPU fp32 快路径必须保留：`FAST["rms_norm"]`、`FAST["rope_no_cat"]` 等开关在 `pymss_core.modules.bs_roformer.transformer`
- 不依赖 `torch.compile`（实测 1.01×）；不做孤立 DRAM-bound elementwise 微优化
- RoPE 的 `cached_rotary_cos_sin` 与 `npu_rotary_mul(interleave)` 表必须一起失效，
  `clear_runtime_cache` 负责清 `_pymss_cos_sin_cache` 与 `_pymss_cos_sin_il_cache`
- 变体产生的所有参数必须 contiguous——`NpuFusedAdamW` 会拒绝 `band_up` 这类 `q.T` 视图
  （历史 bug：`convs.{0,2,3,5}.band_up` stride `(1, 62)` 直接崩训练）
