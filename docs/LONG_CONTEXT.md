# 长上下文故障：数据、已证伪、下一步

**两种不同的故障，别再混在一起看**：

**A. 硬悬崖**——单条请求长度超过某个阈值后引擎直接死。设备侧报：

```
[aicore exception] error code = 0x800000
errorStr: MTE accesses an invalid GM address or the cross-device memory access times out
RuntimeError: ACL stream synchronize failed, error code:507015
```

**B. 跨请求污染**（12-12 新定性，比 A 更普遍）——一条长请求**成功**返回之后，
同一引擎里**后续所有请求都吐垃圾**，包括只有 11 个 token 的 canary。

```
needle 44,714 tok  -> PASS   "The secret product code is ZEBRA-4417-KX."
needle 44,714 tok  -> fail   "orz mand “的技巧 LOraNA Borrernet微illailen小妹 Calculate pers1…"
canary  11 tok     -> fail   "ize mutations direction.?什么都1…"
needle 130,000 tok -> DEAD   (aicore 507015)
同一个 checkpoint 冷启动后，206,150 tok 的 needle 答对。
```

引擎 `/health` 始终 200、判分测试仍 16/16、HBM 平坦、`kv_cache_usage_perc` 回零。
污染与内容无关（换 filler 换 needle 深度照样毒）、与 `max_model_len` 无关
（131,072 一样毒）、与 MTP 无关（关掉照样复现）、与 cudagraph 无关（eager 复现）。

## 实测悬崖（8×310P3，W8A8，TP8，MTP n=1，BLOCKS=1800，KV 池 686,840 tokens）

needle = 在长文里埋一个产品码问回来（`score_q4c.py --needle-tokens N`），
判"通过"要求**逐字符**命中，不是"提到过"。

| max_model_len | 注意力路由 | 块大小 | 通过 | 故障 |
|---|---|---|---|---|
| 262,144 | GBSA-everywhere | 384（310P 下限） | **44,714**（但毒后续） | 48,762 = 活着但垃圾；**≥48,768 = 崩** |
| 262,144 | FIA-always | 384 | **71,114** | ~85,000–86,000 = 崩 |
| 262,144 | FIA-always | 768 | 边界基本不变 | |
| 262,144 | 平台默认（24K 分流） | 384 | 60,950 | 121,890 = 活着但垃圾；200,000 = 崩 |
| 73,728（定版护栏） | FIA-always | 384 | 32,526 | **60,000 = 崩** |

要点：

- 48,768 = **127 × 384 = 381 × 128**（两个单位系统都能凑出这个数，所以它当时骗了我们）。
- 悬崖**随 `max_model_len` 移动**（73,728 → 死在 60,000；262,144 → 死在 85,000），
  但**不随 KV 池大小移动**（自适应 323,959 tokens 与固定 686,840 tokens 边界完全相同）。
- **不单调**：121,890 活着（垃圾），200,000 崩，85,000 崩。

## 活路径（census + 分支图，12-12 定案）

GDN 侧真正在跑的是 `vllm_ascend/_310p/ops/fla/gdn_310.py::AscendGatedDeltaNetAttention310._forward_core`
和 `vllm_ascend/ops/gdn_attn_builder.py::AscendGDNAttentionMetadataBuilder.build`。
一次 44K prefill 的分支签名：

```
(num_prefills=1, num_decodes=0, spec_sequence_masks=None, has_initial_state=[False])  ×21 层链第一步
(num_prefills=1, num_decodes=0, spec_sequence_masks=None, has_initial_state=[True])   ×21 个续块
(num_prefills=0, num_decodes=0, spec_sequence_masks=<t>, has_initial_state=None)      aclgraph decode
```

状态 I/O 是 aclnn 算子而不是 Python 内核：

```python
torch.ops._C_ascend.npu_causal_conv1d_310(..., conv_states=conv_state,
    cache_indices=non_spec_state_indices_tensor,
    initial_state_mode=has_initial_state, run_mode=0)          # conv 状态
initial_state = ssm_state[non_spec_state_indices_tensor].contiguous()
initial_state.masked_fill_(~has_initial_state.view(-1,1,1,1), 0)  # ssm 状态
```

**探针方法教训**（三个窗口才学会）：在 `torch.compile(fullgraph=True)` 覆盖的函数体里插
Python 副作用（`open()`/`print()`）**不可靠**——同一函数 import-time 包装产生 192 行日志，
体内插桩产生 0 行。体内 0 行时先怀疑探针机制，别判代码死。

## 已证伪的根因

1. **`aclnnSearchSorted`**：换掉热路径 6 处调用（CPU 差分逐位一致）⇒ 悬崖不动，点名算子变成
   `aclnnInplaceCopy` ⇒ **"current working operator name" 只是故障被抓到时恰好在跑的核**。
2. **页单位错配**：把块表每列展开成它覆盖的 `block_stride` 页（差分证明旧式在 384/512 块世界必错）
   ⇒ 补丁确认加载，悬崖不动。
3. **挂载表回归**：12-09 与 12-11 挂载表逐项 diff + 三档回退 A/B ⇒ 无差别。
4. **显存耗尽/泄漏**：10 s 采样，needle 台阶之间 HBM 平坦（194,699→194,701 MiB）。
5. **KV 块泄漏**：`kv_cache_usage_perc` 每轮回到 0。
6. **KV 残留字节**：强制 `_needs_kv_cache_zeroing_310p` 为真（新块全部清零）⇒ 污染照旧，
   代价是 prefill 250→397 s。
7. **MTP / cudagraph / 内容 / `max_model_len`**：各自 A/B 后都不改变"第二条请求被毒"。
8. **死代码类**：`ops/triton/fla/chunk.py` 从未被 import（import 标记证明，可靠）；
   `GDNAttentionMetadataBuilder310::build` 与基类 `qwen_gdn_linear_attn.py::_forward_core` 零调用
   （同样是 import 标记 + 包装，可靠）；rope / staged-write 回退路径不参与本 checkpoint。
   ⚠ 但**早期"QSA/indexer 是死代码"的判断已经作废**：那是体内插桩 0 行得出的，
   而换 import-time 包装后同一函数有日志。而且换注意力路由会移动悬崖，QSA 显然在参与。

## 根因（12-12 已确认，单变量 A/B 闭合）

活路径上的状态行号探针（win49）显示：GDN 每层的 conv/ssm 状态张量只有 **32 行**
（`Mamba backing 139264 bytes/block instead of padded 393216 (32 rows …)`），
但每个 prefill 步实际使用的行号是 **块表第 0 列的 block id**，而这些 id 来自与 attention
共用的**全局 BlockPool**：

```
短请求   own=[1] [3] [6] [7] [8] [9]        在范围内
needle1  own=[3]      needle2 own=[119]
needle3  own=[7]      needle4 own=[161]     ← 32 行张量被索引到 119/161
```

写这些行的代码是 `_310p/ops/fla/gdn_310.py` 里的
`state_rows.index_copy_(0, non_spec_state_indices_tensor, last_recurrent_state)` 和
`npu_causal_conv1d_310(cache_indices=non_spec_state_indices_tensor)` —— **NPU 上没有边界检查**，
状态张量只在引擎启动时 `torch.zeros` 一次，之后没有任何复位路径（`MTP n=1` 下
`_needs_kv_cache_zeroing_310p` 返回 False，`new_block_ids_to_zero` 被主动置 None）。
⇒ 请求落在高 id 上时，它的 recurrent state 读写**打到张量之外**：请求自己仍然自洽
（读写同一错地址），但被踩到的邻居让**之后所有请求**变垃圾；踩得更远就落到未映射页
⇒ `MTE accesses an invalid GM address` / aicore 507015。

这统一解释了：污染与内容/`max_model_len` 无关、win40 强制 KV 清零无效、悬崖随注意力路由
（决定每请求吃多少 attention 块）移动、以及"有时好好的、越长越坏"的间歇性
（id 取决于 free list 回收顺序）。

`rows=32` 这个裁切来自我们自己的省显存补丁（`Q4_MAMBA_ROWS=auto`：
`need = (1+num_spec_blocks) × 簇内组数 × (并发+1) + 1 → 32`），
配套给 mamba 簇建了 32-id 的独立 BlockPool（`patch_kv_cache_coordinator.py`），
但**到达 worker 的那个 id 并不在那个池里**——错配就是这么来的。

**修复与归因（chain50，同一挂载表、同一 BLOCKS=1000，只改一个开关）**：

| `Q4_MAMBA_ROWS` | 44,714 | 44,714（连跑） | 121,890 | 200,000 |
|---|---|---|---|---|
| `off`（状态行数 = `num_blocks` = 全局 id 上界） | PASS | **PASS** | **PASS** 134 s | **PASS** 245 s |
| `auto`（32 行，控制组） | PASS | **垃圾** | **垃圾** | **HTTP 500 / 引擎死** |

两行的判分（15/16）与 decode（32.1 / 31.6 tok/s）同档 ⇒ 没有速度混淆项。
控制组复现的正是历史上每一次现场：第一条长请求成功 → 第二条同长度吐
`角度有 representation有志刚hal…` → 120K 吐 `<|fim_prefix|> The 3 fully aranglerangle…` → 200K 打死引擎。

## 定版口径（修复后）

`--max-model-len 262144`、`--num-gpu-blocks-override 1000`、`Q4_MAMBA_ROWS=off`。
重认证（`bench/certify_*.sh` 同级电池，全绿）：

```
needle 8,150 PASS(8.7s) → 60,950 PASS(63.7s) → 121,890 PASS(136.1s) → 203,114 PASS(247.7s)
300,000 tok → HTTP 400 干净拒绝，health_after=200，引擎存活（护栏仍在）
判分 16/16 ×3；prefill 998–1,027 tok/s；N=1 31.4 / N=2 42.5 / N=4 82.0；N=8 并发存活；多模态 4/4
```

代价：状态行数 = 块数 ⇒ 30 层 × 1000 行 × 139 KB ≈ 4.18 GB 从 KV 预算里拿走，块数 1800→1000
（KV 池 691,200 → 384,000 tokens，仍可 8×45,056 或单条 262,144）。

## 修复之后仍然开放的第二个问题：并发长 prefill（12-12）

把状态行越界修掉之后，**顺序**长上下文是安全的（连打 4 种 payload 变体的 44K、再加 120K 与 200K，全部逐字符命中，服务零重启）。但只要**两条长请求共享同一个调度步**，故障就回来：

```
120K || 120K  -> 一条 PASS(169s)，另一条垃圾
200K || 44K   -> 引擎死（RemoteDisconnected），后续请求 Connection refused
```

对照事实：`npre=2` 本身无害（两条**短** prefill 进步一直存在、判分 16/16），致命的是**两条"还在分块续跑"的长 prefill 进步**。

零代码缓解（已验证）：把 KV 池缩到 **`--num-gpu-blocks-override 600`**（230,400 token）⇒ 一条 120K 需要 318 块，`2×318=636>600`，两条长请求不可能同时被 admission，只能串行：

```
120K-a PASS 135.2s │ 120K-b PASS 269.8s │ 44K PASS 45.9s │ 200K PASS 290.6s
三条 120K 同时提交：135.1 / 269.8 / 404.4s 全部 PASS（排队而非串线）
```

代价与局限：并发容量下降（8×45K 勉强、两条 ≥115K 不行），且这是**软边**——两条 ~105K 仍可进步。因此真正的修法是在调度器里实现等价于 `max_num_partial_prefills=1` 的限制（本版 vLLM 无此开关），使"每步最多一个未完成 prefill"，保留并发解码，从而把 KV 池恢复到 384,000 token。

## 根治补丁：自己实现 partial-prefill cap（`tools/mk_partialsched.py`）

这版 vLLM(0.32) 的 `SchedulerConfig` 只有 `long_prefill_token_threshold`（token 预算防饿死，
且注释明确"batch 里只有它自己时不生效"）、`long_prefill_token_threshold_adaptive`、
`max_num_queued_reqs`——**没有** `max_num_partial_prefills`。所以 cap 自己写，6 个插入点、只追加、
`Q4_MAX_PARTIAL_PREFILLS` 门控（不设 = 逐位等价）：

| 位置 | 作用 |
|---|---|
| A counters | `schedule()` 开头取一次 env，初始化 `cap/prefills/decodes/deferred` |
| B running-defer | RUNNING 循环里，**在 `num_new_tokens` 与 `allocate_slots` 之前**：已达 cap 且它还在 prefill ⇒ `req_index += 1; continue`（不分配任何块，请求留在 `self.running`） |
| C running-count | chunk 提交后才计数 ⇒ "先烧槽位再 defer"不可能发生（反饿死证明） |
| D waiting-defer | WAITING 循环里用内建 `skip_request()` 停车，末尾 prepend 回到队首（FCFS 不变） |
| E waiting-count | 用 pre-chunk 的 `num_computed_tokens` 计数 |
| F report | 限速一行 `Q4PP STEP cap= npre= ndec= deferred= …`；首次调用另打一行 `Q4PP GATE env=… cap=…`——**这行是挂载生效（且没有子类覆盖 `schedule()`）的判据** |

谓词是 **prompt 相对**而不是 `num_tokens` 相对：解码态的不变式是
`num_computed_tokens == num_tokens - 1`（最后一个采样 token 已计入但未计算），所以
`num_tokens`-相对会把**每一个解码请求**当成 partial prefill，cap=1 就会冻结解码；
`num_prompt_tokens` 入队后不再变，MTP 草稿被拒回滚 `num_computed_tokens` 也不会把它推回 prompt 之下。
CPU 逻辑测试（纯 python，直接 `exec()` 生成器里的 helper 文本）覆盖：谓词在 MTP/异步占位/抢占回滚/
invalid-block 重算下的取值、24 路解码不被 cap、`2×120K` 从 15 步变 30 步、deferral 不丢请求不泄漏块、
`threshold` 与 cap 各自只管各自的东西、cap=2 允许两条但禁止第三条。

**注意本版的一个坑**：`Scheduler` 上没有 `kv_holding_waiting` 与 `_inflight_prefills`，
而 report 整体在 `try/except` 里 ⇒ 直接属性访问会把所有探针行吞掉，看起来就像 cap 没生效。
helper 用 `getattr(..., None) or ()` 取，才有活性证明。

## A/B 判定（chain56，12-13）：cap 成立

同一挂载表（`mounts200sched.txt`）、同一几何（`BLOCKS=2600`，池 992,102 tokens），
只改 `Q4_MAX_PARTIAL_PREFILLS`：

| 并发形状 | cap=1 | cap=0（控制行，补丁挂着但不生效） |
|---|---|---|
| `120K ‖ 120K` | a PASS 169.9s / b PASS 270.3s | a PASS 171.1s / b PASS 270.9s |
| `200K ‖ 44K` | **200K PASS 290.8s**，44K PASS 78.2s | **200K fail**（44K PASS 78.5s） |
| `3×120K` 超订 | x0/x1/x2 = 305.0 / 167.7 / 405.5s 全 PASS | x1 PASS 171.2s / x2 PASS 309.8s / **x0 fail 406.2s** |
| 判分（探针前后各一次） | **16/16 ×2**，agg_decode 32.5 | **15/16 ×2**，agg_decode 32.0 |
| 补丁活性 | `Q4PP GATE env=1 cap=1`；`Q4PP STEP` 里 `npre` **只出现 0/1** | `Q4PP GATE env=0 cap=0`（无 STEP 行） |

（判分那一栏的 15/16 是 `fib(n)` 被 224 token 截断的"答得太长"软失败，不是垃圾输出，
属于历史 15–16/16 抖动带；**决定性证据是 needle**：控制行两次把 200K 与 x0 答错，
而 cap=1 一行不漏。）

⇒ 长 prefill 一旦被限制成"每步一个"，同一批里的第二条就只会排队，不会串线；
解码并发完全不受限（同一行里 `ndec` 正常增长）。控制行必须**也能复现故障**，
否则"挂载本身改变了行为"就无法排除——它复现了（2 条 needle fail + 判分从 16/16 掉到 15/16）。

定版因此直接采用：`--num-gpu-blocks-override 2600` + `Q4_MAX_PARTIAL_PREFILLS=1` +
挂载打过补丁的 `scheduler.py`。切换后的重认证（`:8019`）：
needle 8,150 → 60,950 → 121,890 → **203,114 全 PASS**，300,000 仍是 HTTP 400 干净拒绝，
多模态 **4/4**，N=8 并发存活，prefill 958–973 tok/s，N=1 31.3 tok/s。

## 阈值的负结果：`Q4_PP_LONG_TOKENS=1024` 把速度拿回来但把故障放回来（12-13）

`cap=1` 不区分长短，副作用很实在（定版重认证 + 复测两次一致）：

| | cap=1（无阈值） | 无 cap |
|---|---|---|
| N=2 / N=4 聚合 | 42.3 / **62.2** | 42.5 / **82.0–91.3** |
| N=4 TTFT | 1.81 / 2.99 s | <1 s |
| canary 等待 | 最长 ≈ 一条 200K 的 prefill（~250 s） | 立即 |

（后者还不是纸面问题：看门狗在 60 s 超时下连续两次没拿到 canary，就把一个**健康但繁忙**的引擎
`systemctl restart` 了，把在跑的探针全部打断。看门狗因此加了 saturation 豁免：
canary 不答时若 `/health=200` 且 `num_requests_{running,waiting}>0` 就记 `SATURATED` 不计失败。）

于是加了 `Q4_PP_LONG_TOKENS`（`tools/mk_partialsched2.py`）：只有"剩余 prompt ≥ 阈值"的请求才占额度/被拦，
`threshold=0` 可证明与上一节逐位等价。**阈值取 1024 的结果**（`BLOCKS=2600`，`cap=1`）：

```
N=1 32.7 / N=2 44.9 / N=4 106.6 tok/s (TTFT 0.84s)      ← 比无 cap 的 82–91 还高
判分 15/16 ×2
200K || 1K   : 1K PASS(34.2s)   200K FAIL(245.9s)
120K || 120K : 两条 PASS
200K || 44K  : 44K PASS(79.9s)  200K FAIL(289.4s)       ← 只有 44K 的 <1024 token 尾巴允许与 200K 同步
3×120K       : 全 PASS
```

（`15/16` 与上一节一样是 `fib(n)` 被 224 token 截断的软失败，属历史 15–16/16 抖动带；
决定性证据是两条 200K needle 答错。）

⇒ **"两条 partial prefill 同步"本身就是触发条件，chunk 量级只改变表现**：44K 的最后一段
（<1024 token）与 200K 的块同步进步，就足以让 200K 整条答错。所以阈值不能靠"足够小就安全"来论证，
除非把混合窗口压到实测无害的量级（历史上 `70‖70` 是无害的）。
后续实验是把阈值降到 128（混合块 ≤127 token）；若仍失败，则正确语义应是
**"本步已有 long 在飞 ⇒ 任何 pending 请求都拦"**（短请求也要等，代价是队头阻塞回来）。

## 把混合窗口压到 128：`Q4_PP_LONG_TOKENS=128` 实测（12-13）

同一 v2 补丁文件，阈值从 1024 降到 128（`BLOCKS=2600`，`cap=1`）：

```
N=1 32.7 / N=2 45.4 / N=4 107.9 tok/s (TTFT 0.76s)      prefill 968    SCORE 15/16（fib TRUNC）
200K || 1K    : 两条 PASS(247.0 / 36.6s)
120K || 120K  : 两条 PASS(169.7 / 270.0s)
200K || 44K   : 两条 PASS(290.7 / 78.1s)                 ← 上一节在这里 fail
3×120K        : 全 PASS(169.6 / 304.7 / 405.1s)
200K || 10 短问答: 200K PASS(252.6s) 且 10 条短问答全部正确
200K || 142tok: 200K PASS；142tok needle fail             ← 见下
```

⇒ 把允许的重叠压到 ≤127 token 之后，**所有历史致命形状都变绿**，而 N=4 保持 107.9。
唯一失败是一条 142-token 的 needle：142 ≥ 128 因此它算 long，且只需一块就能跑完，
几乎不可能与 200K 同步进步 —— 更像"这个尺寸的 needle 测试本身不可靠"。
为了把"测试退化"和"并发串线"分开，探针（`bench/concurrency_probe_shortmix.sh`）加了
**T0 单发对照**：同一个尺寸先单独跑一次。

## v3：按总 prompt 静态分类 + "纯步"规则（`tools/mk_partialsched_purestep.py`）

v2 的漏洞是**用 remaining 分类**：一条长请求的最后一段会变成"短"，从而与另一条长请求同步进步
（chain59 正是这样失手的）。v3 改两条：

1. **静态分类**：`short = num_prompt_tokens < threshold` —— 与已算多少无关，长请求的尾巴永远在额度内；
2. **纯步规则**：一步之内要么 ≤cap 个 long chunk，要么任意多个 short chunk，**绝不混合**
   （`LONG gated if prefills>=cap or shorts>=1`；`SHORT gated if prefills>=1`）。
   `threshold<=0` 时没有 short，规则逐位退化成 v1（672 组门控对拍 + 7 条 v1 场景轨迹一致）。

CPU 逻辑测试（76 项）里显式复现了 v2 的致命步 `{"A":1024,"B":700}` 并证明 v3 会把 B 推迟；
长跑 31 步 `max_pre=1 / impure=0 / empty=0`。残留风险：八个 <threshold 的 short 同步进步最坏
≈ 8×(threshold−1) token/步，这个量级没实测过；`_pause_state`、DP 的 `defer_prefills`、encoder
请求没有在模拟里覆盖。上线判定要看机器侧的**纯度统计**：日志里"同一步既有 `npre>0` 又有 `nshort>0`"
的次数必须为 0。

### chain61 判定：v3 全绿，成为新定版

`mounts202sched3.txt` + `cap=1` + `Q4_PP_LONG_TOKENS=1024` + `BLOCKS=2600`：

```
Q4PP GATE env=1 cap=1 longthr=1024 short_below=prompt      ← 静态分类被 announce
T0 单发 934tok needle        PASS(1.8s)
T1 8× ~935tok short 并发     8/8 PASS(13.3–15.4s)          ← v3 新允许的量级，实测无害
T2 200K || 44K               两条 PASS(290.0 / 77.9s)
T3 120K || 120K              两条 PASS(269.3 / 169.3s)
T4 3×120K 超订               全 PASS(169.3 / 301.9 / 404.2s)
T5 200K || 8 short           9/9 PASS（短的最长 20.9s，未被饿死）
T6 判分                      16/16（风暴之后）
纯度：同一步 long+short 混跑的步数 = 0；`npre>=2` = 0
N=1 32.6 / N=2 45.3 / N=4 91.0 tok/s (TTFT 0.76/1.48s)
```

⇒ 定版从"cap-only（N=4 62.2）"切到"**v3 纯步 cap + longthr=1024**"：短请求可以结伴进步
（N=4 回到 91，比无 cap 时代的 82–91 更好），长请求与任何东西都不同步进步。
未闭合的部分仍然诚实列着：真正的原因（为什么两条 partial prefill 同步会串线）还没定位，
这里给的是**语义层**的修复而不是根因；`_pause_state` / DP / encoder 路径没有覆盖。

### 上线后的实机复验（`:8019`，v3）

```
conc5 重跑在定版上：T2 200K‖44K 两条 PASS、T3 120K‖120K 两条 PASS、
T4 3×120K 全 PASS、T5 200K‖8 short 9/9 PASS、T6 风暴后判分 16/16
纯度（同一步 long+short）= 0；npre 只有 0/1
速度 N=1 31.6 / N=2 43.6 / N=4 79.5，prefill 969.8
```

T1（8× ~935 token short 并发）出现过 **1 次**失败。为判断这是不是"短请求结伴"的代价，
做了速率测量而不是靠单样本：**并发 10×8 = 80/80 PASS，串行 10×8 = 80/80 PASS**，
单发对照 12/12 PASS ⇒ 累计 108 个短 needle 样本里 1 个失败（≈1%），
与串行基线没有差别 —— 那条失败是这类"短 filler needle"本身的偶发不稳定，不是并发串线。


`--max-model-len 524288`（配 `BLOCKS=2600`）能被接受并算出
`NPU KV cache size: 994,999 tokens / Maximum concurrency 1.90x`，但下一行就是
`Capturing CUDA graphs (FULL): 0/2` → **aicore exception（retCode=0x26）**，点名
`StructKernelNpuOpApi_17.cpp:169`（inductor 融合核）与 `MulKernelNpuOpApi.cpp:54`，
伴随 `aclrtAllocatorGetByStream failed / stream is not registered`，最终
`Engine core initialization failed`。

⇒ 262,144 之上不是"请求被拒"而是**引擎起不来**，且崩在编译图而不是运行时寻址，
像是按 `max_model_len` 生成的形状把 StructKernel 的定长参数撑爆。这跟 QSA 的页容量无关
（还没跑到请求；而且那对 65,536/262,144 常量后来被证伪，见"仍然开放"）。要上 512K 得先隔离 graph（`--enforce-eager`）或缩 `CAPS`；
定版保持 **262,144**。

## 仍然开放

- **把这 4.18 GB 换回来**：真正的错配是"状态行号取块表第 0 列"与"mamba 组本应有自己的紧凑 id 空间"
  （`ops/gdn_attn_builder.py:826` vs `patch_kv_cache_coordinator.py` 的 32-id 池）。
  把行号改成紧凑 id，就能把状态行降回几十行、块数恢复 1800。
  试过加大块数粒度换显存（`patch_mamba_config_310` 只在 `block_size < attn_block_size` 时改写，
  显式更大值会保留）：`BS=768 / BLOCKS=500` 确实把状态显存减半（4.18→2.09 GB）、判分 16/16、
  44K×2 与 121,890 干净、还把 N=4 聚合抬到 91.3，**但 203,114 的 needle 超过探针的每请求超时**
  （BS=384 时 248 s 完成）⇒ "200K 可证"这条会退化，所以定版仍是 BS=384 / BLOCKS=1000。
  `BS=1536` 更极端：prefill 正常（955 tok/s）、44K 干净，但 120K/200K 都超时。
- **越界写的落点**没有单独追（修复后已无关紧要）；`Q4_STATE_ID_CHECK` / `Q4_STATE_ID_GUARD`
  两个探针已实现（打印 `max(state_id)` vs `rows`；把越界 id 折到 scratch 行），可作同类问题的通用保险。
- **indexer 容量疑点：已查证并作废**。把那 5 个 QSA 融合算子的 `def.cpp` 读完，
  常量其实是 `MISS_CAPACITY = 32768`、`MAX_SOURCE_CAPACITY = 2^21`，块表上限
  `<= 16384 blocks`（host 侧硬校验，超了是报错而不是静默越界），全树里没有 65,536/262,144
  这对值。更关键的是这 5 个算子（`compressor*`、`indexer_compress_epilog_v2`、
  `fused_lightning_indexer_manage`、`fused_scatter_copy_sparse_flash_attention`）
  **根本不注册 `ascend310p`**（只有 910B / 910_93 / 950）⇒ 它们不在我们的执行路径上。
  310P 上真正跑的 QSA 内核是 `npu_lightning_indexer_v2(+_metadata)`、
  `npu_fused_infer_attention_score_v2`（FIA，逻辑 KV ≤24K）与
  `generic_block_sparse_attention`（GBSA，更长），加上 `ops/triton/qwen4_exp/qsa.py` 那几个 kernel。
- **FIA 页地址疑点：同样已证伪**（把它写死在这里，是为了省掉下一个人重走一遍的时间）。
  `prepare_qsa_fia_paged_kv` 的 `page_count` 确实来自
  `seq_lens_cpu_upper_bound = optimistic_seq_lens_cpu`，但按构造它伤不到人：
  QSA 组块表（`worker/block_table.py`）里存的已经是**逻辑 128-token 页号 `phys*3+k`**，
  而 `fia.py:82-86` 的视图 `physical_pages = 6N-1` 恰好覆盖整个 slab（最大合法 id `6N-2`）；
  未分配列填 **0 而不是 -1**（`PAD_SLOT_ID` 只用于 `slot_mapping`）⇒ `clamp_min(0)` 是空操作；
  且 FIA 只管逻辑 KV ≤24,576（`attention_dispatch.py:11`）⇒ `page_count ≤ 208 ≪ 7800`。
  选组侧全部按长度钳制，KV 在 attention 之前就已写入。更致命的是
  **长 prefill 的块走 GBSA 而不是 FIA**，跟"两条长 prefill 同时在飞"这个触发条件对不上。
- **⚠ 但上面整条 QSA 线索对本部署是死代码：定版根本不走 QSA。**
  checkpoint 的 `text_config` 里**没有任何 `indexer_*` 键** ⇒
  `models/qwen4_exp/model.py:247` 的 `use_qsa = getattr(config, "indexer_n_heads", None) is not None`
  为 False ⇒ 注意力层是稠密 `Qwen3NextAttention`，
  `attention_dispatch.py`/`fia.py`/`gbsa.py`/`lightning_indexer.py` **一行都不执行**
  （这也正是 310P 上唯一可行的选择：`lightning_indexer`、`generic_block_sparse_attention`、
  `fused_infer_attention_score_v2` 在 310P 的 tiling 普查里全部不存在）。
  实测证据：给这三处挂上探针后，**探针模块装上了（`QSA_INSTALL` 每 worker 一条）但一次都没触发**，
  而同一挂载表里的 GDN 探针正常出货 ⇒ 不是挂载失败，是路径不存在。
  连带结论：我们挂在 `attention_dispatch.py` 里的 `QSA_FIA_MAX_LOGICAL_KV_LENGTH = 1e9`
  （"所有 prefill 走 FIA"）**是惰性的**，对上下文悬崖没有任何作用 —— 之前把它当定版事实是错的。

定版速度参考（修复后、`:8019`）：prefill 998–1,027 tok/s、N=1 31.4、N=2 42.5、
N=4 82.0 tok/s 聚合、判分 16/16。

## 并发根因窗口 chain62：空手而归，但错在探针形状（教训值得写下来）

`chain62`（`:8096`，cap OFF + SEG/CGDR/DIFF/QSA 探针挂载）跑了
`120K` 顺序对照、`120K‖120K` ×2、`44K‖44K`：**8/8 全 PASS**、canary 全对、本轮日志
0 条 aicore。回头看 chain56 的 A/B 表就知道原因：**`120K‖120K` 在 cap=0 那一侧本来就 PASS**，
cap=0 真出错的行是 `200K‖44K`（200K fail）、`3×120K`（x0 fail）和判分 16/16→15/16。
⇒ **做故障复现窗口时，形状必须复刻"已知会失败的那一行"，不能自己另挑看起来更对称的形状。**

顺带修掉两个探针缺陷（都会让窗口"看起来全绿"）：

1. `SEG` 默认预算 300 行/worker，被顺序对照阶段前 ~20K token 吃光 ⇒ 并发阶段一行没打
   （`SEG=2400` 全是 `npre=1`）。现在 `npre>=2` 的步用独立 tag `SEG2` + 独立预算
   `Q4_SEG2_BUDGET`，另加零 readback 的 `SEGHIST` 直方图（`Q4_SEG_HIST_EVERY`）。
2. `DIFF outside_own` 把 421/3299 条 **MTP 解码行**误报成"外来行"：MTP on 时解码请求的
   state 行在 `spec_state_indices_tensor`，不在 `non_spec_state_indices_tensor`。
   ownership 现在取两者并集。⇒ chain62 那批 DIFF 行不构成串线证据，GDN scatter 通道仍未证实。

一个值得单独记的观测：chain62 的 2,400 条 SEG **全都是 `npre=1`**，而两条 120K 各自耗时
恰好是顺序时间的 2 倍。这两件事合起来说明：**并发请求可能只是在"交替地各占一个单-prefill 步"，
而不是同步进步**。如果 `SEGHIST` 在下一轮证实这点，那"每步最多一个 prefill"这个 cap 的语义
就要重新表述：它真正拦的是"两条 prompt 同时在 running 集里"，而不是"两步合并"。

## chain63：并发串线**复现成功并定量**，同时证明"同步进步"确实存在

`chain63`（`:8097`，cap OFF，`mounts205fiaseg.txt` = 定版挂载 + GDN/QSA/FIA/dispatch 四组探针）：

| 形状 | 结果 |
|---|---|
| `203,114` 顺序对照 | **PASS**（256.8 s） |
| `200K‖44K` 抽 1 | 44K PASS(83.2s)；**200K FAIL**(305.4s) |
| `200K‖44K` 抽 2 | 两条都 PASS(305.7 / 85.5s) |
| `3×120K` 抽 1 | x0 PASS(180.0s)、**x1 FAIL**(325.9s)、x2 PASS(427.0s) |
| `3×120K` 抽 2 | y1 PASS(180.0s)、**y0 FAIL**(323.3s)、y2 PASS(426.7s) |

⇒ **并发 9 条错 3 条、顺序 0 条错**；而且失败总是**完成顺序第二**的那条 —— 这个非对称性
是目前最强的线索（"两条 prefill 互相影响"是对称的，解释不了为什么只有第二个输）。
全程无崩溃标记（`markers=0`），错误是"答得像但答案错"。

- **`SEGHIST`（零同步直方图）一锤定音**：`hist=[((0,0),120), ((1,0),21625), ((2,0),180)]`
  ⇒ 确有 `num_prefills=2` 的步（180 个层调用处、对应 1,440 条 `SEG2`），且这些步
  `num_actual_tokens` 恒=2048：两条 prefill **瓜分同一个 MBT 预算**（样本 `seglens=[339,1709]`）。
  上一轮"两条 120K 各耗时 2× ⇒ 也许只是交替单-prefill 步"的猜想被否掉。
- **GDN 调用点在这 1,440 步里干净**：`non_spec_state_indices_tensor` 恒 2 行且互不相同
  （无 pad/无重复/无 0）、无零长段、`ntok == Σseglens`、池差分 **0 条 foreign 行**
  （chain62 那 421 条"外来行"确认是 MTP 解码行，属误报）。
- 探针挂载本身没问题：`q4mountcheck.sh` 用 `docker run --rm --entrypoint bash` 直接
  `wc -c`/`grep -c _Q4_` 证明容器里看到的就是探针副本 —— 于是 QSA 三处零输出只能解释为
  **代码路径不存在**，进而发现"定版不走 QSA"这条大事实（见上节）。

方法学小结：一个窗口的价值不在"跑没跑绿"，而在**能不能排除整条假设**。chain62 因选错形状
只花时间；chain63 一次窗口同时做到"复现 + 定量 + 排除 GDN + 排除 QSA 全族"。

## chain64：把嫌疑犯拉进窗口做 A/B，结果**修了没用**（rank-2 证伪，rank-1 仍未定罪）

两行都 cap OFF、同一几何（BLOCKS=2600），第一次挂载 `_310p/attention/attention_v1.py`：

| 行 | 挂载内容 | 并发 5 抽 / 9 抽结果 |
|---|---|---|
| A | 探针副本 | `200K‖44K`：**200K FAIL**(291.1s)；`3×120K`：**x1 FAIL**(406.0s)，x0/x2 PASS |
| B | 修复+探针（`Q4_PREF_ROUTEMIX=1`：多行 PrefillNoCache 步改走 chunked-prefill 路径） | 顺序对照 PASS；`200K‖44K`：**200K 仍 FAIL**(291.7s)；`3×120K` ×2 **全 PASS** |

不修 5/14 失败（36%）、修了 1/9（11%），**Fisher 精确检验 p≈0.23 ⇒ 差别不显著**；
而 `200K‖44K` 这一形状在两行里都失败 ⇒ 这条修复不对症。

探针顺手给出两条硬事实：
- **`PREF`（PrefillNoCache 路径）2,112 行全部 `nreqs=1`** ⇒ 本部署不存在"多条请求同一步首块"
  的情形（MBT=2048 下一次只放一条新 prefill），所以"平铺三角 + padding 甩最后一行"
  这条嫌疑**没有触发条件**，出局；同时没有任何 `delta≠0` 或 `agree=MISMATCH` 行。
- 两-prefill 步确实存在且走 `ChunkedPrefill`（`qsl=[0,339,2048] qlens=[339,1709] ctx=[339,44717]
  mask=(2048,2048)`），且**同一张步级 mask 跨步复用**（`maskreuse>=2` 共 1,400 / 2,192 行）；
  但这组字段读的是形状与一致性，**没有读 mask 内容**，所以还不能定罪 rank-1。
  要定罪需要 mask 内容级探针：按行取"允许列的前沿"，与按段因果应有的前沿对比。

⇒ 并发正确性目前仍由**调度器 cap=1**（语义隔离）保证；根因未结，但已经系统性排除：
QSA/FIA/GBSA 全族（不在执行路径）、GDN 调用点几何与状态行（实测干净）、
PrefillNoCache 平铺三角（无触发条件）。

## chain65：把"批式 vs 逐段"直接做数值对照 —— **rank-1 否证**，同时暴露一个方法学陷阱

行 A 挂 XCHECK 探针：对 `npre>=2` 的 `ChunkedPrefill` 步，先按正常方式批式调用，
再**逐段**用同样的算子单独调用（结果写进 scratch，不参与模型），然后比对。
结果：`seg=0` 64 条 + `seg=1` 64 条，**worst `maxdiff=0.0`、`meandiff=0.0`、`repmax=0.0`**
⇒ 把两条 prefill 塞进同一次算子调用与逐段调用**逐位相同**，
"步级平铺 mask 破坏第二段因果"这条嫌疑**被直接否证**。

但这一行同时 **0/9 失败**（历史同形状 5/15 失败），而行 B（`Q4_PREF2_PERSEG=1`，把多段步真的改成逐段调用）
也 0/10 失败。既然逐段调用数值上不变，PERSEG 就不可能是"修复"，
最合理解释是**探针里额外的算子调用改变了故障发生率**（Heisenbug）。

⇒ 结论要保守：本轮只买到一条硬否证（注意力算子的批处理无害），
以及一条纪律：**修复 A/B 必须配一行"无额外算子调用"的 control**，
否则会把"探针掩盖 bug"误读成"bug 已修复"。

下一步只测最后一个没测过的别名通道：**两条请求的块表行是否有交集**，以及
`Q4_MAMBA_ROWS=off` 下状态行号（= `block_table[req,0]`）**是否在不同步里被两条请求先后使用**
—— 后者会直接让两条请求的 GDN 递归状态互相覆写：静默、不崩，且只伤害"仍在 prefill 的那条"。

## ⚠ 验收结论更正（12-14）：200K needle 只在**顺序**使用下可靠；cap=1 挡不住并发

在定版（`Q4_MAX_PARTIAL_PREFILLS=1`）上、**variant 完全配对**的实测：

| 用法 | 结果 |
|---|---|
| `200K v1` 顺序单发 ×2 | **2/2 PASS**（246.8 / 246.9 s） |
| `200K v1 ‖ 44K v2` 并发 ×5 | **4/5 FAIL**（失败抽 292.8–293.1 s；唯一 PASS 的耗时也是 292.9 s） |
| `3×120K v3/v4/v5` 并发 ×2 | 6/6 PASS |
| `200K v1` ‖ 纯 decode 伴侣（12 tok→4000 tok，重叠 ~120 s）×3 | 3/3 PASS |

⇒ 触发条件不是"同一步两条 prefill"（cap=1 已经排除），也不是"prefill 与 decode 混步"
（纯 decode 伴侣不触发），而是 **有另一条 prompt 也进入 running set**（即便被 cap 错峰到不同步）。
⇒ 之前"并发串线已由 cap=1 根治"的说法**作废**；正确表述是：
**长上下文检索在顺序/低并发下可靠（200K–203K PASS），在有另一条 prompt 同飞时失败率 ~80%。**

同时记下一条测试纪律：`--needle-variant K` 会把针的深度设为 `31+7*(K%9)` %，
所以任何并发 A/B **必须 variant 配对**，并用 **n≥5 的比率**而不是单次 pass/fail；
另外**请求耗时不能当故障指标**（失败与成功耗时相同）。


## ✅ 12-14 03:44：第一个把故障挡住的机制 —— 调度器 v4.1「排队期就武装排他锁」

`chain68 row B`（port 8107，scheduler v4.1，`Q4_EXCL_LONG_TOKENS=65536 Q4_EXCL_HOLD_WAIT=1`），
探针与上面那张表**同一形状、同一 variant 配对**：5 抽 `200K v1 ‖ 44K v2`。

| 配置 | 结果 |
|---|---|
| 定版 cap=1，无守卫（上表） | 并发 4/5 **FAIL** |
| 历史累积（chain62-67 同形状族） | **13/18 FAIL** |
| **v4.1 `HOLD_WAIT=1`** | **10/10 针全 PASS**（`NEEDLE_FAILS=0`，canary 391 ×5） |

每一抽两条请求墙钟几乎相等（288.6–288.8 s）⇒ 它们确实同飞，不是被串行化到不同批次。
调度器证据（`q4_partial_prefill4.txt`）：`Q4PP STEP … excl=1 exclN=65536`，长请求**还在 waiting 时**就出现
`hold=1 exclwait=1`。这就是 chain67 的 v4 与 v4.1 的唯一差别：v4 要等长请求进入 running 才武装，
伴侣已经白跑了约 43 s，结果 3/5 仍失败。

⇒ 0/10 对 13/18 的单侧 Fisher ≈ 3e-4。**结论从"并发不可靠"升级为"有一条已测有效的守卫"**；
但**尚未**在生产 :8019 上验证（下一步：把 v4.1 + 两条 env 装进 systemd unit，再跑同一 5 抽）。
cap=1 暂不动，两个改动不叠加。

## ✅ 12-14 05:52：守卫已在**生产端点**验收 —— ② 结论升级

`q4ladder8019.sh` 在 :8019（v4.1 已写进 systemd 定版 unit）跑同一套 5 抽 `200K v1 ‖ 44K v2`：

| 配置 | 结果 |
|---|---|
| 无守卫（定版 cap=1） | 4/5 FAIL；历史累积 13/18 FAIL |
| **v4.1 排队期武装排他锁，生产端点** | **10/10 PASS**（每抽两条墙钟一致 290.6–291.6 s ⇒ 确实同飞） |

调度器证据 `Q4PP STEP … excl=1 exclN=65536`；重启后判分 16/16、canary 391；回滚件
`/etc/systemd/system/qwen4-310p.service.bak-20261214-pre-v41`。

⇒ 现在的正确表述：**200K–203K 长上下文检索在"顺序"和"带守卫的并发"两种用法下都可靠**；
无守卫的并发仍然是 ~80% 故障率，别把守卫关掉。

两条操作教训：
① 同机跑 CPU 重量化会把引擎启动从 9 分钟拖到 ~25 分钟 ⇒ **就绪等待给 3 倍余量**
（我那条 30 分钟等待就是这么超时把梯跳过的）；
② 长跑梯的日志管道里带 `tail` 会缓冲，中途看不到 NEEDLE ⇒ 判活看 `c*.log`/`ps`，别用带 tail 的管道。
