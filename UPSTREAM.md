# 上游与归属

这个仓库里的代码分两类：

1. **我们新写的东西**：补丁生成器（`tools/`）、验收与测量脚本（`bench/`）、服务化脚本
   （`service/`）、以及全部文档（`docs/`）。这些以 Apache-2.0 发布（见 `LICENSE`）。
   如果你所在组织对职务作品有具体要求，请把 `LICENSE` 里的版权人改成你的组织再发布。
2. **对上游源码的派生片段**：我们不改上游仓库本身，而是生成"打过补丁的副本"再以只读挂载
   覆盖镜像内文件。凡是抄自上游的注释、语义约定或测试参照，都保留原有 SPDX 头。

上游项目：

- vLLM：<https://github.com/vllm-project/vllm>（Apache-2.0）
  — `qwen4_exp` 模型族与 v1 worker / kv-cache 语义。
- vLLM-Ascend：<https://github.com/vllm-project/vllm-ascend>（Apache-2.0）
  — 310P 支持、`_310p` worker、量化加载、`generic_block_sparse_attention` / FIA 的 aclnn 接口。
  我们使用的镜像 tag：`quay.io/ascend/vllm-ascend:v0.32.0rc1-310p`（CANN 9.2.1，py3.12）。
- CANN / torch_npu / MindIE 相关运行时：华为昇腾软件栈。
- 模型与量化权重：**不在本仓库内**，也不在这里分发。我们测试用的是公开可获取的
  W8A8 / BF16 检查点（含视觉塔的合并由 `tools/mk_mm_checkpoint.py` 完成），
  其许可由各自的发布方约束。

我们**没有**向上游提交这些改动（310P 上的 QSA/GDN 适配还带着未解决的长上下文故障，
见 `docs/LONG_CONTEXT.md`）。如果你把其中任何一块修好了，非常欢迎回来提 PR 或 issue。

## 版本可追溯性

- 本仓库的第一版快照对应我们在 8×310P3 上做定版验收的那一轮（判分 16/16 ×3、
  多模态 4/4、上下文 needle 到 71,114 通过 / ~85,000 故障）。
- 所有 `tools/mk_*.py` 都打印补丁前后的 md5 与行数变化，并带 `ast` 结构校验；
  差分测试（`tools/test_*.py`）只依赖 torch，可以在镜像容器里以纯 CPU 运行，不占 NPU。
