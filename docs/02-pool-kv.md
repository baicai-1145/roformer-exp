# `pool_kv`：4 层卷积 + 2 层池化 KV attention

## 1. 动机

`conv_time` 证明了纯卷积补不满长程上下文（−0.69 dB），距离分布又指出瓶颈集中在第 0、4 层（≥128 帧质量
0.620 / 0.464，而第 2 层有 57.6% 的质量落在 ≤3 帧）。那就只留下少数几层 attention，并把它们的 K/V 降帧率。

## 2. 机制

时间轴 6 层变成：

| 层 | 模块 |
|---:|---|
| 0 | `PooledKVAttention` |
| 1 | `TemporalConvBlock` |
| 2 | `TemporalConvBlock` |
| 3 | `TemporalConvBlock` |
| 4 | `PooledKVAttention` |
| 5 | `TemporalConvBlock` |

`PooledKVAttention`：2 头 × 64 维，frame 级 query，K/V 用 `avg_pool1d(stride=4, ceil_mode=True)` 压到 1/4 帧率，
RoPE 只加在 query 与 block 中心对应的 key 上（`cached_rotary_cos_sin` + `apply_rotary_emb_fast`），
`F.scaled_dot_product_attention` 出结果后乘 `sigmoid` 门控再 `Linear` 回来。

频率轴**完全不动**：仍是 6 层全 attention + FFN。

## 3. 结果（56 窗中位 dB）

| step | `baseline` | `conv_time` | `pool_kv` |
|---:|---:|---:|---:|
| 5k | 4.467 | 4.110 | **5.066** |
| 10k | 6.183 | 6.209 | **6.818** |
| 15k | 7.240 | 6.859 | **7.742** |
| 20k | 7.895 | 7.520 | **7.972** |
| 30k | 8.470 | 8.112 | **8.742** |
| 50k | 9.295 | 8.609 | **9.406** |

- 50k 时 `pool_kv` 反超 baseline **+0.11 dB**，参数量 21.58M（baseline 24.59M）。
- 从 5k 起就领先 0.6 dB，全程不掉队：说明「4 层卷积 + 2 层池化 attention」不是压缩妥协而是更合适的分配。
- 对照 `conv_time_d16`（9.038）：同样是 22M 级别参数，换成 attention 就多 0.37 dB —— **长程上下文必须靠 attention 拿。**

## 4. 为什么能赢

1. **省下的层本来就在做局部工作。** 第 2 层 57.6% 的注意力质量在 ≤3 帧，用 `k=31` 卷积无损替代。
2. **留下的两层承担全部长程需求。** 第 0 层 62% 的质量在 ≥128 帧，第 4 层 46.4%，池化 K/V 不改变它们的
   全局可达性，只改变分辨率。
3. **V 与帧率可以省，K 维不能省。** 冻结权重审计（`docs/03-static-stride.md` §4）里 K 维压到 48/64 就 −0.43 dB，
   V 维压到 24/64 无损 —— 池化 K/V 帧率正好利用了这条性质。

## 5. 代码位置

- `pymss_core/modules/bs_roformer/variants.py`：`PooledKVAttention`、`POOL_KV_ATTENTION_LAYERS = (0, 4)`
- 该模块的 `heads/head_dim` 默认跟随 `model.dim_head`，不要写死 64
- 变体名 `pool_kv`（历史代号 H2，仓库里不再使用代号）
