# 移植内容：310P3 上缺的是什么

结论先说：**310P 上跑不起来的原因不是"缺昇腾内核"，而是缺"这一档模型定义 + 没有 Triton"**。

- 上游 vLLM main 已经注册了 `Qwen4ExpForCausalLM`（`vllm/models/qwen4_exp`，common / nvidia /
  amd / xpu 四套分支，12-06 还在做 SM90/SM100/gfx1151 优化），但**没有任何 ascend 分支**
  ⇒ 在 310P 上会掉进 nvidia 分支然后炸在 Triton。
- 我们的镜像（v0.32.0rc1-310p）里 `qwen4_exp` 不在 vLLM 注册表内 ⇒ 架构本身要自己挂进去。
- 镜像内**没有 triton/aiter** ⇒ 上游 amd/xpu 分支里凡是 `kernel[(grid,)]` 的都要重写成 torch。
  好消息：amd 主干和 `xpu`/`ngram_embedding` 路径里 **Triton 调用为零**，可以直接当模板。

## 必须自己写的东西

| 部件 | 状态 |
|---|---|
| QSA 语义（4:1 组压缩、lightning indexer 选 top-k 组、残差 3 token） | 自己实现 torch 版 metadata + indexer |
| GBSA（generic block sparse attention） | aclnn 符号存在但**无 310P 内核** ⇒ 用 torch 复刻（gather + bmm + softmax，分块控内存） |
| FIA（稠密那一路）| 走 `npu_fused_infer_attention_score_v2`，自己写 mask 构造 + 零拷贝页视图 |
| MTP 投机解码 | v0.32.0rc1-310p 自带 Triton-free 的 `RejectionSampler310V2`，但 Qwen4 的 `get_model_state_cls` 优先于平台默认 ⇒ 落到上游 Triton sampler ⇒ 自己 mount 一个 40 行的 custom_sampler |
| 多模态（qwen3_vl 视觉塔）| 需要每个 Linear 都在量化描述里（`FLOAT` 表示不量化），且不能缺 packed q/k/v 分片 |
| W8A8 量化 | 自己做全量 W8A8（`per_token + per_channel`，exclude `mtp*` 与 `self_attn.o_proj`），dense 一起量化不掉质量 |

## 关键语义（QSA）

- 一个 **logical group = compress_ratio(4) 个原始 token**；indexer 输出 `compact_indices`
  = 选中的组 id（按分数排序，`-1` 填充）+ 3 个残差槽。
- 可见组数 `visible_groups = min((pos+1)//compress_ratio, total)`；超出部分填 `-inf`；
  slot = `block_table * page_size + off`；组内对 raw 行与环形 state 做均值混合。
- 每行**按设计只 attend `512 × 4 = 2,048` 个 token**（`_TOKEN_TOPK=2048 → block_topk=512`，
  `GBSA_MAX_SPARSE_BLOCKS=512`）。这是速度换来的代价，也是长上下文质量的上限来源之一。
- `decode` 在我们的实现里**永远走 GBSA**（dispatch 的 `request_plan is None` 哨兵）。

## 单位系统（尚未完全钉死，别照抄）

FIA 与 GBSA 都把 `key_cache.shape[1]` 与写死的 `GBSA_PAGE_SIZE = 128` 比较，并用
`table_width × 128` 当"可寻址 KV 长度"；而块表一列命名的是一个**分配块**，块内含
`block_stride = stride(0)/page_elements` 个页。我们把展开写成了
`tools/mkpage.py` 的 `_q4_expand_page_table`（差分 `tools/test_page.py`：384/512 块世界里
旧表达式必错，block_stride==1 时逐位恒等），**补丁确实加载了，但长上下文悬崖一点没动**
——所以这条要么不是崩因，要么真正的单位并不是 128/384（`bench/` 里的 QSA 单位探针就是
为了回答这个，见 LONG_CONTEXT.md 的"下一步"）。
