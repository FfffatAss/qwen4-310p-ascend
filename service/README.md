# service/ — 把一次窗口变成常驻服务

三个脚本，加一个"窗口启动器"用于实验轮。

```bash
export SUDO_PW=...          # 这些脚本用 `printf '%s\n' "$SUDO_PW" | sudo -S`；
                            # 如果你的账号是免密 sudo，直接改成 sudo 即可。

# 1) 生成 systemd 单元（挂载表 + 启动参数 + 健康前置）
python3 -I service/mk_unit.py <mounts_table.txt>
sudo systemctl daemon-reload && sudo systemctl start qwen4-310p

# 2) 看门狗：canary 失败就重启，但**加载窗口内一律跳过**
bash service/healthdog.sh

# 3) 任何"停一个 serve、起下一个"之间必须等驱动放下 HBM/event id
bash service/waitidle.sh 600

# 4) 实验窗口：一次停机窗口里排队跑多个变体（模型/挂载表/参数都由环境变量给）
MODEL=... MOUNTS_FILE=... MAXLEN=... BLOCKS=... CAPS="[1,2,8]" \
  bash service/window_launcher.sh
```

## 为什么有 `waitidle.sh`

`docker stop` 之后驱动会**继续占住 HBM 与 hardware event id 好几分钟**。不等它放下就起下一个
容器，症状是"新容器起不来"或者"图捕获失败"，很容易被误读成配置问题。

## 为什么看门狗要有 container-age 守卫

模型加载要 8–10 分钟，这期间 canary 必然失败。没有守卫时，看门狗在 15 分钟内重启了 3 次，
每次都从头加载，永远起不来。守卫的形式是：`docker inspect` 拿 `StartedAt`，
年龄 < `LOADING`（默认 1500 s）时直接 `SKIP`。

## 为什么是"挂载覆盖"而不是改镜像

机器上跑的是别人的镜像，改镜像意味着每次重 build；挂载副本可以：

- 一个变量一个窗口地 A/B（挂载表一行一个文件）；
- 保留回滚（换回原表就行）；
- 让差分测试直接跑在"镜像内的同一份解释器 + torch"上。

代价是挂载表本身成了关键状态：**它的列序是 `<容器路径>TAB<宿主路径>`**，
改宿主侧只能动第二列（`service/window_launcher.sh` 里读它的那段是权威实现）。
