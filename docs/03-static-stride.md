# `static_stride`（BS-BandMixFormer-PKV）：频率轴分层重构

## 1. 动机

`pool_kv` 把时间轴的 attention 砍到 2 层就反超了 baseline，说明「按层分配算力」有效。频率轴还没动：
6 层全 attention，每层 Q/K/V 都是 62×62 全局路由。问题是每层都在做全局路由吗？——冻结权重审计说不。

## 2. 机制

时间轴沿用 `pool_kv`（4 `TemporalConvBlock` + 2 `PooledKVAttention`）。频率轴按层拆成两半：

| 层 | 路由 | FFN |
|---:|---|---|
| 0–2 | `StaticBandMixer`：`RMSNorm → to_v → 每头 (62×62) 固定混合矩阵 → sigmoid 门 → to_out` | 每帧（不池化） |
| 3–5 | `SlowBandAttention`：Q/K 来自 4 帧 block 均值，V 与输出宽度压到 128，RoPE 保留 | `BlockFeedForward`（4 帧 block 均值上做，再广播回全帧率） |

关键实现点：

- `block_mean` 用 `sum(2) * (1.0 / stride)` 而不是 `.mean()`：Ascend NPU 上 `.mean()` lowers 到 fp32
  `ReduceMean + RealDiv`，这两条是 profile 里的显性开销，倒数是编译期常量。
- `expand_blocks` 用一次 `index_select`（`arange(frames) // stride`）而不是 `repeat_interleave` + 裁剪，
  后者要过两遍最多 4 倍数据（profile 里 streak 第一的 `Slice`）。
- `band_up` / `band_down` 保存为 contiguous 参数。历史 bug：`q.T.clone()` 在 Ascend 上产生 4 个非连续参数
  （`convs.{0,2,3,5}.band_up`，stride `(1, 62)`），`NpuFusedAdamW` 直接
  `RuntimeError: Tensors to combine must be contiguous.`。

## 3. 结果（56 窗中位 dB）

| step | `pool_kv` | `static_stride` |
|---:|---:|---:|
| 5k | 5.066 | 5.236 |
| 10k | 6.818 | 6.373 |
| 15k | 7.742 | 7.088 |
| 20k | 7.972 | 7.705 |
| 25k | 8.218 | 8.316 |
| 30k | 8.742 | 8.377 |
| 35k | 8.807 | 8.625 |
| 40k | 9.046 | 8.698 |
| 45k | 9.441 | 8.933 |
| 50k | **9.406** | 9.103 |

- 5k 领先，10k–40k 落后 0.2–0.45，50k 收敛到 −0.30（`pool_kv` 45k 出现过 9.441 的高点，按同 step 比较更公平）。
- 参数量 20.27M，单次前向 97.1 GFLOP / 10.9 ms（NPU, b=1, 131584 采样）。
- 结论：**频率轴降帧率是可行的，代价约 0.3 dB；但它没把训练成本降到能改变结论的程度。**

## 4. 频率轴冻结权重审计（支持上述设计的证据）

在 50k baseline / `pool_kv` 权重上直接做近似，不训练：

| 改动 | Δ dB |
|---|---:|
| K 维压到 48/64 | −0.43 |
| V 维压到 24/64 | 无损 |
| 局部窗口替代全局 attention | −0.43 |
| 静态 BandMixer 替代 attention | 5k +0.72 / 10k −0.80 / 25k −1.73 |
| `ffpool4_L3.4.5`（只在 3–5 层池化 FFN） | −0.31 |
| `D3`（= `static_stride` 的形状） | −0.55，p10 −1.41（频率 GEMM 353 → 124.5 GFLOP，−65%） |
| `ffpool2_all` | −3.66 |
| `ffpool4_all` | −11.57 |
| `ffinterp4_all` | −13.17 |
| `xres`（K/V 都 31 组池化） | −0.67，p10 −3.49 |
| `gavg31` / `gavg12`（3–5 层 query 池化） | −1.82 / −4.33 |

低秩 oracle（对 6 层累积的频率侧更新做 SVD 后按频带路由基投影）：rank 8 / 12 / 16 / 24 / 32 分别是
−0.40 / −0.20 / −0.11 / −0.045 / −0.022 dB。**累积更新的有效秩约 8–16，但单层内部的输入相关路由不能省**。

频带池化/复用：12 组学到的路由 oracle −5.21 / −5.46 dB；频率复用 uniform −9.23、adaptive −8.20 dB。
**62 带的 token 数不能减。**

结论链条：

1. 频率轴要全局、依赖输入的路由 → 后 3 层保留 attention 是必须的
2. 前 3 层换成静态混合，代价只在长训练后显现（−1.7 @25k），用 block 帧率把它摊平
3. V 和帧率可省，K 维与 62 带 token 数不可省

## 5. 代码位置

- `pymss_core/modules/bs_roformer/variants.py`：`StaticBandMixer`、`SlowBandAttention`、`BlockFeedForward`、
  `block_mean`、`expand_blocks`、`STATIC_STRIDE_*` 常量
- 频率层在 `freq_4d=True` 时直接吃 `(b, t, band, dim)` 网格——帧池化需要 `t` 这一维
- 变体名 `static_stride`（历史代号 H3；`bs_bandmixformer_pkv` 作为别名保留）
