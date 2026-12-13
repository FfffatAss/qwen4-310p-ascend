# 性能：测到的、算出来的、以及被证伪的路线

所有数字都是**同一台 8×310P3 机器、同一个定版配置**上测的：
W8A8、TP8（dev 0-7，全 HCCS 互联）、`--max-model-len 262144`、
`--max-num-batched-tokens 2048`、`--max-num-seqs 8`、`--gpu-memory-utilization 0.90`、
`--num-gpu-blocks-override 1000`（12-12 起，见下）、
`cudagraph_mode=FULL_DECODE_ONLY` + `cudagraph_capture_sizes=[1,2,8]`、
MTP `num_speculative_tokens=1`、`--no-enable-prefix-caching`。

> 12-12 之前这个头写的是 `--num-gpu-blocks-override 1800`。改成 1000 不是为了速度，
> 而是长上下文根因修复的代价：混合模型的 recurrent 状态张量必须按**全局 block id 上界**
> （= `num_blocks`）建行，否则 `_310p/ops/fla/gdn_310.py` 里的 `index_copy_` /
> `npu_causal_conv1d_310(cache_indices=…)` 会越界读写显存（详见 `LONG_CONTEXT.md`）。
> 状态行数 = 块数 ⇒ 每块要同时付 attention 页和 30 层状态页，于是块数被迫减半。
> 修复后的定版实测（同机同栈）：prefill 998–1,027 tok/s、**N=1 31.4 / N=2 42.5 /
> N=4 82.0**、判分 16/16×3、needle 一直到 **203,114 token 逐字符命中**。

> **12-13 实测推翻了上面"块数被迫减半"这个推算。** 定版（`BLOCKS=1000`）跑起来每卡只有
> **21.9/44.2 GiB**，而引擎自己报告每卡 KV 预算还能给到 **28.64 GiB**（现在只用了 9.16 GiB）。
> 于是把块数抬到 **2600** 重测一整行：
>
> ```
> NPU KV cache size: 992,102 tokens, Maximum concurrency for 262,144 tokens per request: 3.78x
> HBM 36.3/44.2 GiB per chip, 零 OOM；判分 16/16；agg_decode 32.3 tok/s；
> needle 206,282 token PASS(250.8s)（与 BLOCKS=1000 时的 247.7s 同档）
> ```
>
> ⇒ **上下文容量 384,000 → 992,102 token 是白拿的**，速度/质量都没有代价；"状态行 = 块数"
> 只是让每块同时付 attention 页 + 30 层状态页（≈9 MB/块/卡），并没有把可用块数压到 1000。
> 上限大致是 3,000 块（28.64 GiB ÷ 9.16 GiB × 1000），2600 留了 ~8 GiB 余量所以选它。
> 唯一的前置条件是并发缺口必须先修好——池越大，两条长请求同时 admission 越容易，见
> `LONG_CONTEXT.md` 的"并发长 prefill"一节。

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
| 每步 prefill 字节量 | **96.6 GB**（copy/move 52.0 + layout 17.3；gemm 只有 5.9、通信只有 **0.29**） | 去重后的口径；旧版这里写的"125.6 GB / 其中 49.35 GB 是 all_reduce"是**把复合 op 的嵌套记录重复计了 3–4 遍**的假数，作废 |

单流要翻倍，唯一出路是把每步 12,900 个 op 砍一半——这就是为什么下面这些"看起来该有用"的
路线全都失败后，速度基本就卡在这里了。

> **并发数字必须注明调度器补丁的状态**（12-13 起，见 `LONG_CONTEXT.md`）：上表的 N=2/N=4 是
> **无 cap** 时代的定版测值。加上 partial-prefill cap（`Q4_MAX_PARTIAL_PREFILLS=1`）以后
> 同一台同一栈是 **N=2 42.3 / N=4 62.2，N=4 TTFT 1.81/2.99 s** —— 因为 cap=1 连 11-token 的
> 短 prefill 也强制串行（四次 admission 分四步）。把阈值放开（`Q4_PP_LONG_TOKENS=1024`）能到
> **N=1 32.7 / N=2 44.9 / N=4 106.6**（比无 cap 还高，因为短 prefill 可以结伴进步），
> 但那个配置**不再安全**（200K needle 在两种并发形状下答错）。安全与并发的这个取舍是本项
> 目前唯一未闭合的性能决策，定版暂取"安全"那一侧。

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
| 投机解码 n≥2 | 接受长度 2.25/2.33 好看，但当时测到**长上下文 prefill −42%（~1,000→500）** ⇒ 定版只用 n=1。**⚠ 这条否证的证据链不可靠**：那批测量做在"状态行越界正在踩显存"的引擎上（见 `LONG_CONTEXT.md`），而只加一层 MTP（≈+2.5 % FLOPs）不可能换 −42 % ⇒ 已在修复后的几何上重排复测，并检查一种具体解释：**开 spec 后整个模型是否退出 inductor 编译路径** |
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

## 把"单流 ≥65 tok/s 为什么在 310P3 上做不到"算成一条可核对的式子

实测（`:8019` 定版）：**N=1 = 30.6–31.4 tok/s**；设备端普查给出
**每步 54 ms、每步 12,900 个 op、平均 4.2 µs/op**（派发开销主导，字节量只有 0.24 GB/步 ≈ 4.4 GB/s，
远低于标定有效带宽 84 GB/s）。于是：

```
18.5 步/s × 1.66 token/步(MTP n=1 实测接受长度) ≈ 30.8 tok/s     ← 与实测吻合
```

要 65 tok/s，只有三条路，且每条都能量化：

1. **接受长度不变 ⇒ 每步必须 25.5 ms ⇒ 每步 op 数 12,900 → ≈6,070（砍一半）**。
   4.2 µs/op 是 310P3 的 aicore 定长派发成本，不可调；能调的只有 op 个数
   ⇒ 需要自研 AscendC 融合大核（40 层 × ~320 op 级别的重构），不是补丁能到的量级。
2. **加深 MTP 也补不齐**：n=2 / n=3 实测接受长度只有 **2.25 / 2.33**（不是线性），
   对应仍需 35.8 ms/步（op 数砍 1/3）；而且 n≥2 时长上下文 prefill **−42%**，
   与"上下文 ≥200K"这条验收直接冲突 ⇒ 已判死。
3. **换硬件档**：910B4 实测 fp16 matmul 247 TFLOPS/卡（310P3 的 bf16 mm 只有 184 GFLOP/s 量级
   的报废水平），派发与算力都高一个档；这是最省工程量的路。

已经试过并证伪的 cheap lever（都不要再碰）：EP8、prefill-in-graph、aclnn 融合 HC、
砍 HC 字节、int64 集合模拟、加宽 `cudagraph_capture_sizes`、`enable_npugraph_ex`、
`--async-scheduling`、spec n≥2、TP8→TP4（W8A8 下 PLE/权重放不下）、
`chunk_size=32`（炸 aicore 507015）、砍 aten 换 prefill（−8~11k op/步 换不到时间）。
