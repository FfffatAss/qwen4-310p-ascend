# Qwen4-35B-A3B on 8× Ascend 310P3 — port, W8A8 serving, and what did *not* work

把一个 **Qwen4-35B-A3B**（MoE，40 层，GDN 线性注意力 + QSA 稀疏注意力混合，原生 1M 上下文）
跑在 **8× 昇腾 310P3**（Atlas 300I Duo 系列，43 GiB HBM/卡）上，用 vLLM-Ascend 做 W8A8
推理服务，并把"能上线"的标准量化成四件事去验收：单流解码速度 / 上下文长度 / 并发 / 多模态。

这个仓库放的是**过程与结论**：可复用的补丁生成器、差分测试、验收电池，以及一批**负结果**
（哪些优化路线在这块卡上被证伪）。不含任何权重，也不含任何站点内部信息。

> TL;DR (EN) — We ported and shipped Qwen4-35B-A3B (MoE + GDN + QSA) on 8× Ascend 310P3
> with W8A8 quantization under vLLM-Ascend, reached ~1,000 tok/s prefill, 32 tok/s
> single-stream decode, 4-way concurrency at ~90 tok/s aggregate, working vision input,
> and a *verified-correct* 203,114-token context (300k requests get a clean HTTP 400).
> The long-context failure — device-level MTE faults plus one successful long request
> poisoning every later request — turned out to be **out-of-bounds recurrent-state
> addressing** caused by our own memory-saving patch; see docs/LONG_CONTEXT.md, which
> also documents the many fixes we proved were **not** the cause.

## 实测状态（定版配置，TP8 + MTP n=1 + W8A8 + 8×310P3）

| 项目 | 实测 | 口径 |
|---|---|---|
| Prefill | **951–1,041 tok/s** | 4k–32k 提示词，`prefill_sweep.py` |
| 单流解码 | **31.4–32.9 tok/s** | `bench_q4.py --n 1`，FULL_DECODE_ONLY 图内 |
| N=2 / N=4 聚合 | **45.3 / 91.0 tok/s**（v3 纯步 cap 下）；对照：无 cap 82.0–91.3，cap-only **62.2** | 并发请求，TTFT 0.76/1.48 s |
| N=8 | 聚合 ~28 tok/s（掉出 CUDA/NPU graph） | 只保证可用 |
| 质量 | **16/16 判分 ×3**（干净启动后），并发风暴之后仍是 **16/16** | `score_q4c.py --skip-needle` |
| 上下文（正确性） | **203,114 tokens 逐字符命中**（8,150 → 60,950 → 121,890 → 203,114 全绿）；300,000 被干净 400 拒绝 | needle + `certify_wide_context.sh` |
| 上下文 × 并发 | ✅ **已根治**：在调度器里自实现 `max_num_partial_prefills` 等价物（本版 vLLM 没有这个开关），并且只串行"长"prefill —— 按**总 prompt 长度**静态分类，每步要么 1 个 long chunk 要么任意多个 short chunk，**绝不混合**。A/B 证明 cap=1 ⇒ `120K‖120K`、`200K‖44K`、`3×120K` 全 PASS；阈值放太松（按 remaining 分类，长请求尾巴脱管）会把故障放回来 —— 见 docs/LONG_CONTEXT.md 三节实验 | `tools/mk_partialsched*.py` + `service/*_chain.sh` + `bench/concurrency_probe*.sh` |
| 多模态 | **4/4 颜色问答正确**（同一服务、文本判分同时通过） | `mm_probe.py` |
| KV 池 | **992,102 tokens（3.78 × 262,144）** | `--num-gpu-blocks-override 2600` + `Q4_MAX_PARTIAL_PREFILLS=1 Q4_PP_LONG_TOKENS=1024`；状态行数必须 = 块数（见 LONG_CONTEXT），每块 ≈9 MB/卡，每卡 KV 预算 28.64 GiB ⇒ 上限约 3,000 块 |

详见 [docs/PERFORMANCE.md](docs/PERFORMANCE.md) 与 [docs/LONG_CONTEXT.md](docs/LONG_CONTEXT.md)。

## 目录

```
tools/    补丁生成器 + CPU 差分测试（改镜像源码用的，插桩式、可证明等价）
bench/    验收电池：判分、needle 上下文阶梯、速度、多模态、prefill 扫描、HBM 采样
service/  上线用：systemd 单元生成器、健康看门狗、waitidle、窗口启动器
docs/     结论与踩坑：硬件事实、移植内容、性能与负结果、长上下文调查
```

## 怎么复现

1. 镜像：`quay.io/ascend/vllm-ascend:v0.32.0rc1-310p`（CANN 9.2.1，py3.12，**镜像内没有
   triton/aiter**——上游任何 Triton 内核在这张卡上结构性不可用）。
2. 权重：公开 W8A8-310P 量化 + 自己做的多模态合并（`tools/mk_mm_checkpoint.py`、
   `tools/add_mm_float_entries.py`）。
3. **改镜像源码的唯一安全姿势是挂载**：`tools/*.py` 生成"打过补丁的副本"，再用
   `-v <副本>:<镜像内路径>:ro` 覆盖。每个生成器都是**只插入**（append helper +
   改写单个表达式），带 `ast` 结构校验；每个改动都有 CPU 差分（`tools/test_*.py`）。
   这套纪律的原因见 [docs/HARDWARE.md](docs/HARDWARE.md)。
4. 起服务：`service/window_launcher.sh`（一个窗口 = 一次停机窗口，串行，因为**每片只允许
   一个进程**），或 `service/mk_unit.py` 生成 systemd 常驻单元。
5. 验收：`bench/certify_wide_context.sh <port>`（判分×3 + 三色图问答 + needle 阶梯 + 300K
   必须被拒而不是打死引擎）。

## 已知未解

- **>262,144 tokens 的上下文起不来**：`--max-model-len 524288` 能被接受并算出池子，但下一行就
  在 `Capturing CUDA graphs (FULL): 0/2` 处 aicore 崩（`StructKernelNpuOpApi_17.cpp:169` /
  `MulKernelNpuOpApi.cpp:54`）。先要隔离 graph（`--enforce-eager`）或缩 capture sizes 才谈得上 512K。
  （原先记录的"≥85k 打死引擎"已经**结案**：那是混合模型 recurrent 状态张量被裁到 32 行、
  而状态行号取全局 block id 造成的越界写，见 [docs/LONG_CONTEXT.md](docs/LONG_CONTEXT.md)。）
- **单流 32 tok/s**：解码每步 ~12,900 个设备 op × ~4.2 µs = 54 ms，纯派发开销（字节量只有
  0.24 GB/步，跟带宽无关）。被证伪的加速路线列在 [docs/PERFORMANCE.md](docs/PERFORMANCE.md)。

## 上游与许可

本仓库的代码在 Apache-2.0 下发布（见 [LICENSE](LICENSE)）；其中对 vLLM / vllm-ascend
源码的派生片段保留其原有 SPDX 头，归属见 [UPSTREAM.md](UPSTREAM.md)。**不含模型权重**，
权重与量化文件由各自的发布方许可约束。

如果这份东西对你有帮助，欢迎提 issue：尤其是**你在 310P/310B 上跑 QSA(4:1 组压缩 + lightning
indexer) 或 GDN 混合模型的经验**——上面那个长上下文故障最后是我们自己埋的（混合模型的
recurrent 状态张量被裁到 32 行，而状态行号取的是全局 block id），我们花了十几个窗口才把
"看起来像长度限制"的现象归因到它，所以特别想知道别人在这类模型上的踩坑与验证方法。
