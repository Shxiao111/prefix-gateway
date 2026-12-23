# G1：真实 harness 会不会改写前缀

日期：2026-12-23，在 Windows 上测试。

| 对象 | 版本 | 说明 |
|---|---|---|
| mini-swe-agent | 3.1.0 | 当前最新版 |
| OpenCode 2 | 2.6.7 | 当前主线，npm 包 `@opencode/cli` |
| OpenCode 1 | 1.19.6 | 旧线最后一版，npm 包 `opencode-ai` |
| Codex CLI | 0.180.0 | 当前最新版，使用 Responses 接口，其余三个用 Chat Completions |

真实 harness 经网关发请求，模型回复由脚本给出，所以请求是真实的，不产生费用。工具输出长度取自 40 条真实 SWE-bench 轨迹的十分位数。harness 在隔离的主目录里运行，不读取本机的个人配置。Codex 在 Windows 上仍会找到真实主目录里的技能，所以关闭了技能说明。

## 结果

可避免 miss 占全部输入 token 的比例，括号内是占输入费用的比例：

| 场景 | mini-swe-agent | Codex CLI | OpenCode 2 | OpenCode 1 |
|---|---|---|---|---|
| 常规长会话（40 次工具调用） | 0.0% | 0.0% | 0.0% | 0.0% |
| 恢复会话（4 次提问，每次新进程） | 不适用 | 0.0% | 0.0% | 0.0% |
| 先 plan 后 build（各 2 次提问） | 不适用 | 不适用 | 0.0% | **5.2%（34%）** |
| 中途接入 MCP 工具 | 不适用 | 0.0% | 0.0% | 3.7%（27%） |
| 历史压缩（有意的改写） | 0.0% | 0.0% | 0.1%（1%） | 0.7%（8%） |

token 数是估算值。费用按 `deepseek-v4-pro` 非高峰价计算（Codex 按 `gpt-6.1-terra`），并假设任何前缀改动都会 miss，不是真实账单。

## 发现

1. **OpenCode 1 的模式提醒会移动。** plan 模式的提醒，以及从 plan 切到 build 的提醒，只加在最新一条用户消息上，且不保存。用户再次提问时，上一条消息里的提醒消失，它之后的内容全部要重发。
2. **OpenCode 1 切换模式会改变工具定义。** `task` 工具的描述会列出可用的子 agent，两种模式的列表不同，因此几乎整个前缀失效一次。接入 MCP 工具也会这样，因为工具按名称排序，新工具插在中间。
3. **OpenCode 2 和 Codex 只追加，不改旧内容。** 工具定义在所有场景中保持不变。新增 MCP 工具时，OpenCode 2 追加一条 `<system-update>` 消息，Codex 追加一条 `<tools>` 消息。OpenCode 2 切换模式也用同样的办法。
4. **压缩方式不同。** mini-swe-agent、OpenCode 2 和 Codex 把“请总结”接在原历史后面，摘要请求能命中缓存。OpenCode 1 把历史重写成一条新消息，摘要请求约 6,600 token 全部未命中。这部分没有计入上表。
5. **Codex 压缩后会重新生成条目的 `id`。** 开头的工具定义和说明内容不变，只有 `id` 不同。`id` 是否影响缓存，OpenAI 没有说明。

第 1、2 条是上游已知的问题（anomalyco/opencode #37489、#43722、#58485），不是新发现。三条都已关闭，但没有标为已修复。

两个版本的 OpenCode 系统提示都含当天日期。跨过午夜的会话是否会失效，没有测试。

## 测试中发现并修复的检查器误报

OpenCode 2 会在后台提前生成摘要，主会话随后接着原来的前缀继续。检查器原先只和上一条请求比较，会把这种情况报成改写。现在改为和同一会话中前缀最接近的请求比较。

## 局限

- 场景和回复由我们编写，会话较短，百分比不代表真实流量的平均值。
- 压缩场景用了很小的上下文窗口（16,000–28,000 token）来触发压缩。
- 改动是否真的造成 miss，要等有真实 API 后才能确认。

## 复现

```sh
uv venv .g1/mini && uv pip install --python .g1/mini/Scripts/python.exe mini-swe-agent==3.1.0
mkdir -p .g1/opencode1 .g1/opencode2 .g1/codex
(cd .g1/opencode1 && npm pack opencode-windows-x64@1.19.6 && tar xzf *.tgz)
(cd .g1/opencode2 && npm pack @opencode/cli-windows-x64@2.6.7 && tar xzf *.tgz)
(cd .g1/codex && npm pack @openai/codex@0.180.0-win32-x64 && tar xzf *.tgz)
uv run python experiments/g1/run.py      # 全部场景约 2–3 分钟，也可以只写场景名
uv run python experiments/g1/report.py
```

脚本只在 Windows 上跑过，其他系统要改 `run.py` 里的程序路径。
