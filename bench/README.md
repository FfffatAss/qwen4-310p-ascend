# bench/ — 验收电池怎么用

这些脚本假定一个 OpenAI 兼容端点（vLLM 的 `/v1`），可以直接打任何机器；用来测 310P
也可以用来测别的后端。

```bash
# 0) 单流/并发速度：短提示 + 长提示两档
python3 bench/bench_q4.py 8019 --n 1,2,4 --maxtok 96 --longtok 512

# 1) prefill 吞吐扫描
python3 bench/prefill_sweep.py 8019 --lens 4096,8192,16384

# 2) 质量判分（16 道小题，含 fib 截断这类会在 max_tokens 小时抖动的题）
python3 bench/score_q4c.py http://127.0.0.1:8019/v1 --skip-needle --max-tokens 224

# 3) 上下文阶梯：埋码取回，逐字符判命中；每级之后检查 /health 判断引擎是否还活着
python3 bench/score_q4c.py http://127.0.0.1:8019/v1 --needle-tokens 120000 --skip-cases --max-tokens 224
bash    bench/context_ladder.sh http://127.0.0.1:8019/v1 --go   # 自动阶梯 + DEAD 边界二分

# 4) 多模态：现场生成纯色 PNG（纯 stdlib），要求模型**说出颜色**，
#    并带一个"无图对照"（防止答案是先验猜出来的）与 prompt_tokens 差值（证明图进了模型）
python3 -I bench/mm_probe.py http://127.0.0.1:8019/v1 --reps 1

# 5) 全套定版认证（一次加载测完四件事；上限版把 needle 拉到 200K，并断言 300K 被 400 拒绝）
bash bench/certify_wide_context.sh 8019      # -> $P/verify5_8019.txt
bash bench/certify_context_capped.sh 8019    # 上下文有已知上限时用的版本

# 6) 设备侧显存采样（判断"长上下文故障"是不是耗尽/泄漏）
bash bench/hbm_sampler.sh
```

## 判定纪律（为什么这些脚本长这样）

- **"提到过"不算通过**：needle 必须逐字符命中埋进去的码，否则长上下文里的语义模糊会被
  误判成正确。
- **每一级之后都查 `/health`**：把"输出错误"与"引擎死了"分开。我们吃过亏——
  一个请求把引擎打死，下一个请求才是可见症状，时间线会被误读。
- **多模态必须带无图对照 + token 差值**：否则"看图说话"可能只是语言先验。
- **max_tokens 要给够**：模型在给出颜色词之前会先写一段思考；早先用 24 tokens 时把一次
  真的能看的视觉路径误判成 2/4 FAIL。
- **速度必须在"干净启动 + 预热"之后测**：加载期 8–10 分钟内测出来的数字与稳态差 3 倍，
  而且健康看门狗会在加载窗口里连环自杀（`service/healthdog.sh` 里有 container-age 守卫）。
