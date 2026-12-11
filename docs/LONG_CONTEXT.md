# 长上下文故障：数据、已证伪、下一步

**症状**：请求长度超过某个阈值后，要么引擎直接死（HTTP 500 + `EngineDeadError`），要么
"活着但吐垃圾"（`ity((((((` 之类）。设备侧报：

```
[aicore exception] error code = 0x800000
errorStr: MTE accesses an invalid GM address or the cross-device memory access times out
RuntimeError: ACL stream synchronize failed, error code:507015
```

## 实测悬崖（8×310P3，W8A8，TP8，MTP n=1，BLOCKS=1800，KV 池 686,840 tokens）

needle 测试 = 在长文里埋一个产品码，问回来（`score_q4c.py --needle-tokens N`）。
判"通过"要求**逐字符**命中，不是"提到过"。

| max_model_len | 注意力路由 | 块大小 | 通过 | 故障 |
|---|---|---|---|---|
| 262,144 | GBSA-everywhere | 384（310P 下限） | **44,714** | 48,762 = 活着但垃圾；**≥48,768 = 崩** |
| 262,144 | FIA-always | 384 | **71,114** | ~85,000–86,000 = 崩 |
| 262,144 | FIA-always | 768 | 边界基本不变 | |
| 262,144 | 平台默认（24K 分流） | 384 | 60,950 | 121,890 = 活着但垃圾；200,000 = 崩 |
| 73,728（定版护栏） | FIA-always | 384 | 32,526 | **60,000 = 崩** |

要点：

- 48,768 = **127 × 384 = 381 × 128**（两个单位系统都能凑出这个数，所以它当时骗了我们）。
- 悬崖**随 `max_model_len` 移动**（73,728 → 死在 60,000；262,144 → 死在 85,000），
  但**不随 KV 池大小移动**（自适应 323,959 tokens 与固定 686,840 tokens 边界完全相同）。
- **不单调**：121,890 活着（垃圾），200,000 崩，85,000 崩 ⇒ 不是干净的"索引越界 = 长度上限"。

## 已证伪的根因（都是看起来很像的）

1. **`aclnnSearchSorted`**：win18 那次 85,000 崩溃的现场被点名为 searchsorted（310P 上它是
   生成的 StructKernel，不是原生核）。于是把热路径 6 处 device-side 调用全部换成
   `(sorted <= value).sum(dim=1)`（`tools/mknoss.py`，CPU 差分逐位一致，
   含并列值 / 0 长度 / `-1` 哨兵 / int32×int64）。
   ⇒ **重跑，悬崖一点没动，但被点名的算子换成了 `aclnnInplaceCopy`**。
   ⇒ 教训：**"current working operator name" 只是故障被抓到时恰好在跑的核**，
   在这个故障类别里它不能作为肇事者证据。
2. **页单位错配**：FIA/GBSA 用 `table_width × 128`（写死 `GBSA_PAGE_SIZE=128`）当可寻址长度，
   而块表一列是一个分配块（内含 `block_stride` 页）。把每列展开成它覆盖的 `block_stride` 页
   （`tools/mkpage.py`，差分证明 384/512 块世界旧式必错、`block_stride==1` 时逐位恒等）。
   ⇒ **补丁确认加载（进容器 grep 命中），悬崖仍然不动**。
3. **HC（hyper-connection）归一化写法**、**int64 collective 的模拟实现**、**KV 池大小**、
   **MTP 开/关**（关掉 MTP 只是把"崩"变成"垃圾"）、**块大小 384/768**、
   **自己的 kv-cache 分组补丁**：A/B 后都**不改变边界**。

## 还活着的假设

- **显存耗尽 / 泄漏**：每步长 prefill 分配的东西没有完全回收，撞限后 CANN 分配器给出重叠/
  非法地址 ⇒ 既解释"垃圾 vs 崩"的不单调，也解释为什么点名算子在变。
  ⇒ `bench/hbm_sampler.sh` 正在采：needle 台阶之间空闲 HBM 若单调下降，就是它。
- **每-chunk 寻址**：`--max-num-batched-tokens`（当前 2048）决定每个 prefill chunk 的行数；
  把 chunk 变小看悬崖是否跟着动 ⇒ 能区分"全局长度相关"还是"每块偏移相关（32 位？）"。
- **QSA 单位系统仍未钉死**：需要 `table=(rows,width)`、`states_per_page`、`ratio` 三个运行时
  数字（`tools/mk_qsa_units_probe.py`）。注意 worker 的 `print()` 进不了日志（见 HARDWARE.md），
  探针必须走 logger 或直接写文件。

## 上线侧的临时口径

在根因修掉之前，定版把 `--max-model-len` 设成**低于**已知崩溃阈值的值，让超长请求被
干净地 400 拒绝而不是打死引擎（`bench/certify_*.sh` 里那条 "over MAXLEN must 400" 就是
守这个的）。注意这**只是护栏**：实测 73,728 的护栏在 60,000 仍然会死，所以真正的可用口径
是"验证过正确的长度"（FIA-always 下 71,114，定版实测到 32,526）。
