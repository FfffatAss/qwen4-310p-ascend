# 性能：测到的、算出来的、以及被证伪的路线

所有数字都是**同一台 8×310P3 机器、同一个定版配置**上测的：
W8A8、TP8（dev 0-7，全 HCCS 互联）、`--max-num-batched-tokens 2048`、
`--max-num-seqs 8`、`--gpu-memory-utilization 0.90`、`--num-gpu-blocks-override 1800`、
`cudagraph_mode=FULL_DECODE_ONLY` + `cudagraph_capture_sizes=[1,2,8]`、
MTP `num_speculative_tokens=1`、`--no-enable-prefix-caching`。

## 稳态数字

| 指标 | 值 | 备注 |
|---|---|---|
| Prefill | 951–1,041 tok/s | 4k–32k 提示词；`bench/prefill_sweep.py` |
| Decode N=1 | 31.8–32.8 tok/s | 图内（CAPS 覆盖 1,2,8） |
| Decode N=2 | 44.8 tok/s 聚合 | |
| Decode N=4 | 83.4–90.8 tok/s 聚合 | |
| Decode N=8 | ~28 tok/s 聚合，TTFT 最大 48.6 s | 掉出 graph |
| 每步解码耗时 | **≈54 ms** | |
| 每步设备 op 数 | **≈12,900** | 平均 4.2 µs/op ⇒ **纯派发开销** |
| 每步解码字节量 | 0.24 GB | ⇒ 不是带宽瓶颈（标定有效带宽 ≈84 GB/s） |
| 每步 prefill 字节量 | 125.6 GB，其中 **49.35 GB(39%) 是 all_reduce** | |

单流要翻倍，唯一出路是把每步 12,900 个 op 砍一半——这就是为什么下面这些"看起来该有用"的
路线全都失败后，速度基本就卡在这里了。

## 被证伪的路线（负结果，省时间用）

| 路线 | 结果 |
|---|---|
| EP8（`all2all` 专家并行） | `npu_moe_init_routing_v2 Kernel GetWorkspace failed opType 49` |
| 把 prefill 也放进图 | AttentionCGSupport 门 + 每设备 1024 个 hardware event id 上限 |
| aclnn 融合 HC（hyper-connection） | 无收益；且"删掉 HC 才有 10×"说明算术根本不是瓶颈（下游 DCE） |
| 减少 HC 字节量 | 0 收益（`fathc1cn` 探针证明 FAT 真执行了） |
| 换掉 int64 collective 模拟 | 无收益（310P 把 int64 all_reduce 模拟成 8×empty_like + all_gather + stack + sum） |
| 加宽 `cudagraph_capture_sizes` | `no event resource` 直接炸 |
| `enable_npugraph_ex` | 无收益 |
| `--async-scheduling` | 无收益 |
| 投机解码 n≥2 | 接受长度 2.25/2.33 好看，但**长上下文 prefill −42%** ⇒ 双刃剑，定版只用 n=1 |
| "砍 aten 换 prefill" | `_wy16_leaf_inv_sub` 12,864 op/step（28% 的 op）删掉后 prefill 756/795/799，与对照 748–817 同档 ⇒ **null** |
| GDN 全家（含 vendor chunk）优化 | 只占 prefill 墙钟 ~10%（`probe_fla3` 实证）；`chunk_size=32` 在 vendor 路径上炸 aicore 507015 |
| bf16 matmul 当算力上限 | `bf16 mm 2048³ = 184 GFLOP/s`（这张卡上等于报废），所以 FLOPs/MFU 推出来的"上限"是错的 |

另外一条**方法学**教训：我们曾把 54 ms/步 的 decode 归因到带宽。差分标定之后是
**op 派发**：字节量 0.24 GB/步 ÷ 54 ms ≈ 4.4 GB/s，远低于 84 GB/s 的有效带宽 ⇒ 结论要反过来写。

## TP 与拓扑

- 8 卡全 HCCS 互联；TP8 把 `moe_intermediate` 切到每卡 64 宽是 prefill 的头号嫌疑，
  TP4 曾被认为值得试（外部同族模型 4 芯 40 tok/s ≈ 10 tok/s/芯，我们 4.3/芯），
  但每片只允许一个进程 ⇒ 任何 A/B 都要停机窗口。
- 同 NUMA 选卡对 TP4 有明显收益（在同代 310P 机型上 all_reduce 14.67 ms → 11.96 ms，
  N=1 +55%，N=2 +90%）；TP8 下没有这个自由度。
