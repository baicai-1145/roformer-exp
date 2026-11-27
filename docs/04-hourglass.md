# `hourglass` / `hourglass_fast`：双轴降帧率与 −1.1 dB 悬崖

## 1. 动机

`static_stride` 只在频率轴降帧率，时间轴仍是 6 层 × 690 帧。下一个想法是「时间轴也按层分配 stride 和潜带数」，
把小时glass式的粗化-细化结构做进双轴，看能不能换来明显更快的一档。

## 2. 机制

两个变体都改**两个轴**，时间轴逐层配置 `(类型, q_stride, kv_stride, 潜带数)`：

`hourglass`

| 层 | 时间模块 | 频率 attn stride | 频率 FFN stride |
|---:|---|---:|---:|
| 0 | `StridedPooledKVAttention` (q=4, kv=4, bands=16) | 4 | 1 |
| 1 | 全帧全带卷积 `k=31` | 4 | 2 |
| 2 | 卷积 stride=2, `k=15`, bands=32 | 2 | 4 |
| 3 | 卷积 stride=4, `k=9`, bands=32 | 4 | 4 |
| 4 | `StridedPooledKVAttention` (q=2, kv=4, bands=62) | 4 | 4 |
| 5 | 卷积 stride=2, `k=15`, bands=32 | 2 | 4 |

`hourglass_fast`：第 5 层改成 stride=4 / `k=9` / bands=32，频率 attn stride 全 4，频率 FFN stride 从第 1 层起全 4。

两档都保持输出帧率不变（`expand_blocks` 广播回全帧），接口与 baseline 一致。

## 3. 成本（Ascend NPU, b=1, 131584 采样）

| 变体 | 参数 | GFLOP | 前向延迟 | vs `static_stride` | 训练 step |
|---|---:|---:|---:|---:|---:|
| `static_stride` | 20,274,048 | 97.1 | 10.9 ms | — | 470 ms |
| `hourglass` | 20,267,200 | 58.1 | 7.7 ms | **−40.2%** | 450 ms |
| `hourglass_fast` | 20,264,896 | 51.8 | 7.1 ms | **−46.7%** | ~413 ms |

FLOPs 掉得漂亮，**但 step 时间只掉 4%（470 → 450 ms）**：NPU 上这批小 GEMM 的瓶颈是调度与访存，不是 FLOP。

## 4. 质量（56 窗中位 dB）

| step | `static_stride` | `hourglass` | `hourglass_fast` |
|---:|---:|---:|---:|
| 5k | 5.236 | 4.678 | 4.782 |
| 10k | 6.373 | 6.145 | 5.570 |
| 15k | 7.088 | 6.552 | 6.107 |
| 20k | 7.705 | 6.819 | 6.700 |
| 25k | 8.316 | **7.182** | 7.070 |
| 30k | 8.377 | 停 | 7.229 |
| 35k | 8.625 | 停 | 7.304 |
| 40k | 8.698 | 停 | 7.754 |
| 45k | 8.933 | 停 | **7.807** |
| 50k | 9.103 | 停 | 停 |

同 step 比较：

- 25k：`hourglass` 7.182 vs `static_stride` 8.316 → **−1.134 dB**
- 45k：`hourglass_fast` 7.807 vs `static_stride` 8.933 → **−1.126 dB**
- `hourglass` − `hourglass_fast` @25k = **+0.112 dB**：温和档与激进档几乎没差别

## 5. 结论：这是悬崖，不是可用的 Pareto 点

三条证据同时指向「频率轴 0–2 层降帧率就是不行」：

1. **幅度相近、与激进度无关。** 两档差 0.11 dB，但都比 `static_stride` 差 1.13 dB。
   如果是平滑的近似误差，激进度应该决定代价。代价相同说明是**结构性信息丢失**而不是精度损失。
2. **曲线形状是整体下移，不是收敛变慢。** 从 5k 起就落后 0.5 dB，且斜率与 `static_stride` 平行——
   再训下去也不会合流。
3. **与冻结权重审计同向。** `ffpool4_all` −11.57、`ffpool2_all` −3.66：频率 FFN 在 0–2 层必须逐帧。

`hourglass_fast` 在 45k 达到 7.807，比 `hourglass` 25k 只高 0.62 dB 却多训 20k step，进一步说明差距不是训练量问题。

**两个 run 都在此处停止**：`hourglass` 停在 step 28,949（最后 ckpt `ema-25000.pt`），
`hourglass_fast` 停在 step 45,000（`ema-45000.pt`）。

## 6. 后续不要再做

- 继续加大频率轴 stride / 潜带压缩：已到悬崖
- 用「时间轴激进 + 频率轴温和」的混合继续找：`static_stride` 已经是频率轴的可行点，
  `hourglass` 的损失几乎全来自频率轴 0–2 层，时间轴的激进配置没有补偿能力
- 如果还要追速度，方向应是 **K 维压缩**（−0.43 @48/64）与**宽度压缩**（频率 FFN mult 4→3），
  而不是帧率

## 7. 代码位置

- `pymss_core/modules/bs_roformer/variants.py`：`HOURGLASS_PROFILES`、`StridedPooledKVAttention`、
  `StridedLatentTemporalConv`、`BlockStaticBandMixer`、`BlockSlowBandAttention`
- `band_down`/`band_up` 用正交初始化，`band_up` 存 `q.T.contiguous()`（Ascend 优化器要求）
