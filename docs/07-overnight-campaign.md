# 07 — 2026-12-01/02 战役: 管道审计、微调天花板与 10x 冲刺

本文档固化 24 小时连续实验的全部结论。核心主题：训练管道审计（lr schedule 实锤）、
微调天花板定位、streaming 微调判死、KV 窗口免费午餐、EPYC 实测 RTF、成本结构 profiler。

## 1. 事故与审计：蒸馏中毒事件

stride4 从零 50k 第一次训练（cosine schedule）意外携带 mask 蒸馏（`--no-teacher` 漏写，
`--lambda-mse/cos` 默认 1.0），损失被 cos 项主导（cos 项是 recon 的 167 倍），50k 步训练
+ 续训 25k 步全部作废。已修复：默认值改为 0.0，teacher 按需构建，发射前检查日志首行
`mse=0.00000` 成为强制流程。

**附带发现：mask 蒸馏的指标虚假性**——中毒版 56 窗 8.415 反而高于纯净版 8.173，
但 FULL-50 反转（7.450 < 7.487）。蒸馏教的是窗口统计模仿，不是真实分离能力。
判决必须以 FULL-50 整曲为准。

## 2. lr schedule 是从零训练的命门

同一 stride4 架构从零 50k，只差 lr schedule：

| schedule | 56窗 | FULL-50 | 说明 |
|---|---|---|---|
| cosine (第 1 步即衰减) | 8.173 | 7.487 | 高 lr 探索期被掐死 |
| **StepLR (40k 才 ×0.9)** | **8.941** | **7.865** | aw.yaml 原配方, +0.77 dB |

结论：aw.yaml 的 StepLR 是深刻设计——从零训练需要完整的高 lr 探索期。
stride4 从零 8.94 vs aw50k 9.03，**架构税仅 ~0.09 dB**，之前说的「0.92 退化」
大部分是管道债。热启动不再是 stride4 的唯一合法生产路径。

## 3. 微调天花板 ~9.19 与 9.4 之问

| 实验 | 56窗 | FULL-50 |
|---|---|---|
| aw50k 基线 | 9.027 | 7.821 |
| ctrl: aw50k 纯微调 20k (lr 1e-4) | 9.188 | 8.042 |
| stride4 hotstart 续训 20k (lr 5e-5) | 9.164 | 8.067 |
| **patch_ffn offline 50k (参照系)** | **9.473** | **8.046** |

两条独立路径收敛到同一高度（9.16-9.19），互证为真天花板。**微调到不了 9.4**。
注意：offline 9.47 的 FULL-50 本来就是 8.046——微调组的「提升」大部分是恢复基线。
checkpoint 验明：`patch_ffn_192_m2_aw50k/ema-50000.pt` 是 9.47 真身
（train.log: OLA-56 med=9.4783）；`patch_ffn_192_m2_50k` 是较弱对照 run。

## 4. streaming 微调判死（计算图异构）

从 offline 9.47 权重出发套 streaming 补丁微调 20k（lr 1e-4）：

```
2.5k: 7.52 (补丁冲击谷底) → 20k: 8.99 (收敛)  FULL-50 7.67
```

**打不过 streaming 从零训练的 9.03**。offline 权重学到的是全注意力特征，
streaming 滑窗是结构性不同的计算图——带着 offline 包袱微调不如从零学原生 streaming。
与 stride 改造完全相反（同构图热启动占便宜）。教训：**架构改造的权重兼容性
取决于计算图是否同构**。

## 5. hop 晶格迁移的 lr 敏感性

hop640+stride4 微调（同一权重起点 hop640_s4_30k）：

| lr | 56窗 | FULL-50 | 说明 |
|---|---|---|---|
| 5e-5 (两段式 10k+20k) | 8.741 | 7.867 | 收敛不足 |
| **1e-4 (一口气 20k)** | **8.928** | **8.014** | +0.19 dB, 晶格税从 0.42 缩到 0.24 |

hop 迁移是同构图适应（权重含义不变，输入统计平移），理论上高度可训——
「晶格税」约一半是 lr 不足造成的假象。

## 6. KV 窗口免费午餐（零训练探针）⭐

hop640+stride4 权重，推理时仅改变 kv 窗口（零训练）：

| kv tokens | 物理窗 | 56窗 | 变化 |
|---|---|---|---|
| 138 (训练配置) | 8s | 8.928 | 对照 |
| **69** | **4s** | **9.117** | **+0.19 反超训练配置!** |
| 34 | 2s | 8.991 | 仍高于训练配置 |
| 17 | 1s | 8.726 | 才开始掉 |

机制：训练时大窗口里全是历史噪声，注意力被迫学「什么该忽略」；推理缩窗等于
强制聚焦近场——长窗远端上下文更多是干扰而非帮助。**推理时配置，不需要训练**。

## 7. EPYC 7532 8 核实测 RTF（FP32, taskset 单 NUMA）

| 配置 | RTF | 速度 | 质量 (56窗) |
|---|---|---|---|
| baseline stride2 kv172 hop512 | 0.144-0.150 | 6.7-6.9x | 9.027 |
| stride4 kv172 hop512 | 0.141-0.147 | 6.8-7.1x | 9.164 |
| stride4 kv138 hop640 | 0.116 | 8.6x | 8.928 |
| **stride4 kv69 hop640** | **0.114** | **8.8x** | **9.117** |
| stride4 kv34 hop640 | 0.116 | 8.6x | 8.991 |

**stride4 的速度收益≈0**（FFN token 减半只值 ~2%，FFN 非瓶颈）；
stride4 的价值在质量反超而非速度。**hop640 是唯一真实速度杠杆（1.22x）**。
kv 窗口减半实测收益≈0——原因见 profiler。

## 8. Profiler 成本结构（hop640, RTF 0.120 口径）

```
freq attn (频率轴注意力)   33.3%   ← 最大头, 与 kv 窗口无关!
temporal conv (时间混合)   31.0%   ← L0/L4 的 kv 注意力只占其中一部分
freq ffn                  23.1%
mask_est                   7.0%
band_split+norm+resid      5.5%
```

kv 窗口只影响【时间轴】注意力（占 temporal conv 的一部分），而成本大头是
【频率轴】注意力（逐帧 62 带间混合，与时间窗无关）——**这就是 kv 调参不动的原因**。

## 9. 当前最佳生产配置

```
速度优先 (推荐):  stride4 + hop640 + kv69
                  质量 9.117 @56窗 (反超 aw50k streaming 基线 9.027!)
                  实测 8.8x @ EPYC 8核 FP32
                  checkpoint: /workspace/runs/hop640_lr1e4/ema-20000.pt
                  部署: kv_window_tokens=69, hop=640, la=6, rpad=6

质量优先:         stride4 hotstart 续训 (s4_ft40k)
                  9.164/8.067, 实测 ~7x
                  checkpoint: /workspace/runs/s4_ft40k/ema-20000.pt
```

## 10. 未关闭的问题

1. **10x 缺口**: RTF 0.114 → 0.105 还差 8%。剩余手段全是小收益叠加
   （mask depth1 ~3.5% / k15 ~3-4% / lowrank r64 ~3-4% / kv69 ~2%），
   叠加质量损失是否超线性未知。
2. **freq attn 33%** 是唯一大肉但所有结构性剪枝已判死（带状 -0.98dB）。
   低秩是唯一绿灯方向但未集成验证。
3. **EPYC 测量噪声 ±3-5%**：kv 系列差异在噪声量级，需要 5 次重复取最小值
   的严格测量才能定论。
4. hop640 的血统仍是 hotstart 链后代；从 stride4 StepLR 从零 50k (8.94)
   重新热启动 hop640 的起点更正实验未做。


## 11. 生产部署指南（2026-12-02 集成）

### 速度优先部署（推荐生产配置）

```python
from pymss_core.modules.bs_roformer import BSRoformer

model = BSRoformer(
    dim=192, depth=6, stereo=True, num_stems=1,
    time_transformer_depth=1, freq_transformer_depth=1,
    heads=8, dim_head=64, mask_estimator_depth=2,
    mlp_expansion_factor=2,
    variant="patch_ffn_stream_s4",   # stride(1,4,4,4,4,4) + kv69 + la6 + rpad6
    stft_hop_length=640,             # hop640 晶格
)
ckpt = torch.load("hop640_lr1e4/ema-20000.pt", weights_only=False)
model.load_state_dict(ckpt["state_dict"], strict=False)  # missing=0 验证过

# 实测: 9.117 @56窗 / 8.014 FULL-50 / RTF 0.114 @EPYC 8核 FP32 (8.8x)
# 对比基线 patch_ffn_stream: 9.027 / 7.821 / RTF 0.145 (6.9x)
# → 质量反超 + 速度 +27%
```

### 可选压缩叠加（需重训验证叠加损失）

```python
from pymss_core.modules.bs_roformer.lowrank import lowrank_compress_model
model = lowrank_compress_model(model, rank=64)   # mixer_proj+mask_l1, 探针 -0.02~-0.04 dB

# k15 变体 (卷积核减半, 探针 -0.12 dB):
# variant="patch_ffn_stream_s4_k15"
```

### 部署参数速查

| 参数 | hop512 传统 | hop640 生产 |
|---|---|---|
| kv_window_tokens | 172 (8s) | 69 (4s) ← 质量更高 |
| kv_lookahead_blocks | 8 | 6 |
| conv_right_pad | 7 | 6 |
| ffn_strides | (1,2,2,4,4,4) | (1,4,4,4,4,4) |
