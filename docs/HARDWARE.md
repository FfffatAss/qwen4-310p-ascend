# 硬件与运行时事实（Ascend 310P3 / Atlas 300I Duo 系列）

这一页全是**踩出来的**，文档里没有或者写得含糊。每条都烧过机器时间。

## 卡与进程

- 每片 310P3 **只允许一个进程持有**：新容器里 `torch_npu` 一初始化就
  `Resource_Busy`。⇒ **同一台机器上不能并跑两个测试实例**，所有 A/B 必须先停服务再排队。
- 容器必须 `--privileged`（外加 `--shm-size` 与大 `/dev/shm`）。只给 `--device` 会
  `ascend_hal device count=0` / `init SoC failed`（v0.23 与 v0.26 都中）。
- `docker stop` 之后驱动会**继续占住 HBM 与 event id 好几分钟**。任何"停一个服务、起下一个"
  的动作之间必须 `service/waitidle.sh`（轮询到 HBM 回落），否则新进程起不来或者拿到脏状态。
- `aclgraph` 每设备 event id 上限约 1024：`cudagraph_capture_sizes` 加宽（例如 [1,8,16,32]）
  会 `no event resource` 直接炸。定版用 `[1,2,8]`。

## 镜像内缺什么

- **也带着意外的"多"**：`vllm-ascend` 的 `csrc/` 里有
  `csrc/moe/chunk_gated_delta_rule_fwd_h_vllm/` 与 `csrc/moe/chunk_fwd_o_vllm/` —— GDN
  分块前向那两个 **AscendC 核的完整源码**（`op_host/*_tiling.cpp`、`op_kernel/*.cpp`、
  `tiling_base/*.h`、`op_api/aclnn_*.cpp`）。所以 310P 上"闭源核"的 tiling/索引逻辑其实
  **可以静态读**：把目录 `tar` 出来（≤1 MB）就能离线分析，不必只靠插桩猜。
  查混合模型在 310P 上的数值/越界问题，先去看这两个目录。

- `quay.io/ascend/vllm-ascend:v0.32.0rc1-310p` 里**没有 triton、没有 aiter**。于是上游
  `kernel[(grid,)]` 这种写法在 import 阶段就是 `TypeError: 'function' object is not
  subscriptable`。凡是走 Triton 的分支必须自己写成 torch 版（本仓库 `tools/` 里几个就是这么来的）。
- `aclnn` 符号存在 ≠ 有 310P 内核。判断依据是 `.o` 而不是头文件：
  `ops_transformer` 里其实**有** MoE 内核（`grouped_matmul`、
  `quant_grouped_matmul_dequant`、`moe_gating_top_k_softmax`、`moe_init/finalize_routing_v2`、
  `moe_token_unpermute`、`matmul_all_reduce`），所以 310P 上 MoE 不是"缺内核"，是缺**模型定义档**。
- 但 **310P 的量化 `MUL_MAT/MUL_MAT_ID` 确实未实现**（llama.cpp×CANN 路线因此只能 F16）。
- `searchsorted` 在 310P 上没有原生核，走生成的 StructKernel
  （`opapi/StructKernelNpuOpApi_23.cpp`）。我们热路径上有 6 处 device-side 调用；把它换成
  `(sorted <= value).sum()` 之后行为逐位一致（`tools/mknoss.py` + `tools/test_noss.py`），
  但**并没有**修好长上下文故障（见 LONG_CONTEXT.md）。

## 观测与插桩

- **worker 进程里的 `print()` 不会出现在 serve 日志里**。我们先用 `print(..., flush=True)`
  做了两次插桩都是 0 输出，还一度误判成"编译期被 DCE"；后来证明挂载确实生效（进容器
  `grep` 命中），只是 stdout 被吞。⇒ 诊断要么走 vllm 的 logger，要么直接写文件。
- 在 `torch.compile`/inductor 区域内，**任何 Python-only 语句（字符串拼 `%`、`print`）会直接
  abort 编译而不是 graph-break**（`fullgraph=True`）。要插桩必须
  `if not torch.compiler.is_compiling():` 包起来；离线复现 dynamo 行为也要开 `fullgraph=True`。
- `torch_npu.profiler` / `msprof` 在这条栈上拿不到设备端 ms（mode 1/2/4 都试过）。
  设备端时间轴最后是靠"每步 op 数 × 单 op 派发成本"标定出来的。

## 自编 AscendC 算子：闸门可以**不占窗口**测

关键操作事实：**编译是 CPU-only 的**，不需要 `--privileged`、不需要任何 chip，
所以可以在定版服务照常跑的时候反复试编译 —— class-C 的迭代成本比"每个想法一次停机"低一个数量级。

```bash
docker run --rm -v /home/user/qwen4-port:/work --entrypoint bash \
  quay.io/ascend/vllm-ascend:v0.32.0rc1-310p -c "cd /work && bash q4fuseB_minikernel/build.sh {probe|tiling|kernel}"
```

实测（2026-12-14，`q4mcprobe{,2,3,4,5}.out`）：

- **bisheng 在**，而且六个根都有：`…/cann-9.2.1/tools/bisheng_compiler/bin/bisheng`、
  `…/cann-9.2.1/aarch64-linux/bin/bisheng`、`…/cann/toolkit/tools/{bisheng,ccec}_compiler/bin/*`、
  `…/cann/tools/ccec_compiler/bin/*`；`bishengir-compile 2.0.0`、`ccec` 也在；clang 15.0.5（2026-10-23 构建）。
  此前判"bisheng ABSENT"用的是 `importlib.util.find_spec("bisheng")` —— **对可执行文件毫无意义**，别再犯。
- **flag 不是 `--soc=`**：`bisheng -x cce --soc=Ascend310P3` 直接
  `error: unsupported option '--soc=Ascend310P3'`。`--help` 里是
  **`--npu-arch=<value>` 与 `--npu-soc=<value>` 两个**；`--npu-arch=ascend310p|Ascend310P3|…` 全部
  `Unsupported NPU architecture or soc`。⇒ 310P3 的名字大概率走 `--npu-soc=`（正在逐一试拼写）。
- **host tiling `.so` 已经能编出来**（`g++ -std=c++17` 直接吃 CANN 9.2.1 头文件）。
  唯一障碍是枚举名：**tiling TU 里 `ge::DT_BFLOAT16` 不存在**（include 树别处同时能 grep 到
  `DT_BF16` 与 `DT_BFLOAT16` 两个串，但 tiling 那套头只认 `DT_FLOAT16`）⇒ 本部署 fp16 到底，闸门改成 float16-only。
- **tikcpp 不在 bisheng 旁边**：头在 `…/cann/arm64-linux/tikcpp/tikcfw/kernel_operator.h`、
  `…/cann/arm64-linux/ascendc/include/basic_api/kernel_operator.h`、`…/cann/asc/include/kernel_operator.h`。
  注意软链下面是 **`arm64-linux`**（不是 `aarch64-linux`）。镜像自带的 JIT 路径
  （`custom_transformer_impl/dynamic/causal_conv1d_v310.py:194-203`）用
  `tikcpp = realpath(bisheng_path/../../tikcpp)`、`-I tikcpp/../../include` —— 照抄前先确认这两个式子在 9.2.1 上真的落到上面这些目录。
- **arch 选 arch22 不选 arch20**：310P OPP 包里只有 `…/ascendc/<op>/arch22/`，
  `arch20/compat_310p.h` 被 `__CCE_AICORE__ == 200` 挡住（`chunk_fwd_o_vllm.cpp:19-23`）⇒ 别 include 它。
- 官方编译行（镜像自带 gen 脚本里记录的）：
  `opc --main_func=<fn> --input_param=<json> --soc_version=Ascend310P3 --impl_mode=high_performance,optional --simplified_key_mode=0 --op_mode=dynamic`
  —— `opc` 才有 `--soc_version=`，bisheng 没有。先试 `opc`，bisheng 只当它内部的编译器。
- **自定义算子怎么被加载**：`bootstrap_custom_op_env()`（`vllm_ascend/utils.py:452-461`，被
  `platform.py:141,370`、`utils.py:565` 调用）把 `…/vllm_ascend/_cann_ops_custom/vendors/custom_transformer`
  前置进 `ASCEND_CUSTOM_OPP_PATH`；`torch.ops._C_ascend` 则是预编译 `vllm_ascend_C…so`，**两条独立的路**。
  ⇒ 新核要自己带 `TORCH_LIBRARY_FRAGMENT` 的 `.so` 并 `torch.ops.load_library`，蹭不到现成命名空间。

## 常见坑（操作层）

- 通过 ssh 一行命令里出现字面量 `pkill xxx`/`pgrep xxx` 会**把自己杀掉**（第三次才学会）：
  用 `[x]xx` 括号写法或数字 pid。
- `$(python3 -c 'import vllm')` 这种取值会被 vllm 的 INFO 日志污染 ⇒ 硬编码路径或
  `VLLM_LOGGING_LEVEL=ERROR`。
- systemd 的 `EnvironmentFile` **不会**传进容器（docker 只转发 `-e`）；开关要写进
  unit 里的 `-e` 或者 serve 脚本 source 的文件。
- 用 `echo $PASS | sudo -S tee FILE` 会把**密码本身写进文件**（我们发生过两次，直接毁掉
  一轮 A/B）。写文件走用户可写路径，别把 sudo 和 tee 串在一起。
- 挂载表这类"每行一个变量"的生成器最容易犯的是列序错：本项目的表是
  `<容器路径>TAB<宿主路径>`，改宿主侧只能动第二列；写一条
  `assert host.startswith(("/home/user/", "/data/"))` 就能挡住（我们连错两轮，症状是
  **挂载被静默丢弃**而不是报错）。
- 改完生成器**必须把新文件推到机器上并核对 md5**：只改本地副本不会改变机器行为
  （有一整轮 HC A/B 因此作废）。
