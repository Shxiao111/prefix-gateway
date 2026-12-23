# prefix-gateway

检查 LLM agent 有没有改写已经发送过的提示前缀。前缀一变，供应商的前缀缓存就会失效，后面的内容要按未命中价重新计费。

它分两步工作：`serve` 是本地代理，原样转发请求并录制；`check` 逐条比较录制的请求，指出第一处改动的位置和估算损失。支持 OpenAI 兼容的 Chat Completions 和 Responses 接口。

已有的实测：

- [mini-swe-agent、OpenCode 和 Codex CLI 会不会改写前缀](experiments/g1/README.md)
- [LiteLLM 和 Bifrost 会不会改动前缀](experiments/gateways/README.md)

哪些改动真的会让供应商的缓存失效，还没有测过，见下面的“探测真实供应商”。

## 在 GitHub Actions 中使用

把 agent 的 base URL 指向代理，跑一遍已有的测试，再检查录制文件。上游可以是测试用的 mock 服务，不需要真实模型。

```yaml
- uses: astral-sh/setup-uv@v10.4.2
- name: Record
  shell: bash
  run: |
    uvx --from git+https://github.com/Shxiao111/prefix-gateway@v1 prefix-gateway serve \
      --upstream http://127.0.0.1:9000 --record run.jsonl &
    curl -s -o /dev/null --retry 30 --retry-delay 1 --retry-connrefused http://127.0.0.1:8787/
    OPENAI_BASE_URL=http://127.0.0.1:8787/v1 ./run-agent-tests.sh
- uses: Shxiao111/prefix-gateway@v1
  with:
    files: run.jsonl
```

`files` 可以写多个路径，用空格分隔，支持通配符。路径本身不能含空格。

| 情况 | 步骤结果 |
|---|---|
| 所有前缀都没变 | 通过 |
| 有前缀被改写 | 失败（退出码 1） |
| 文件不存在、无法读取，或没有成功的请求 | 失败（退出码 2） |

检查结论有两种：

- `MEANING_CHANGED`：内容变了，从这里往后的缓存用不上。计入可避免 miss 率。
- `SAME_MEANING`：内容相同，只是键序、转义或 Responses 条目的 `id` 变了。供应商没有说明这是否影响缓存，所以单独列出上限，但同样算失败。

## 在本地使用

```sh
uv run prefix-gateway serve --upstream https://api.deepseek.com
uv run prefix-gateway check recordings/*.jsonl
```

## 探测真实供应商

`experiments/r1/probe.py` 逐项测试键序、Unicode 转义、条目 `id`、请求设置等改动会不会造成 miss。**它目前只用本地 mock 验证过，还没有对真实供应商跑过，所以没有结论可以引用。**

```sh
uv run python experiments/r1/probe.py deepseek          # 只打印计划和预计费用，不发请求
uv run python experiments/r1/probe.py deepseek --run    # 真正发送，会产生费用
```

供应商可选 `openai-responses`、`openai-chat` 和 `deepseek`。API key 只从环境变量 `OPENAI_API_KEY` 或 `DEEPSEEK_API_KEY` 读取。总用量达到 `--token-limit`（默认 50 万）就停止。结果写到 `recordings/r1/`，JSON 和 Markdown 各一份。其他参数见 `--help`。

## 使用前须知

- **录制文件含完整的提示和代码**，不要提交或公开上传。请求头不会录制，所以不含 API key。
- **检查失败时，日志会显示改动处约 80 个字符的原文。** 公开仓库的日志所有人可见。
- 多个会话同时录制时，给每个会话设置不同的 `x-gateway-session` 请求头。没有它时，一次改写一半以上的消息会被当成新会话而漏报。该请求头不会转发给上游。
- 有意的历史压缩也会改写前缀，同样会报告。
- 只支持 HTTP。通过 WebSocket 发送的请求不会被录制。
- 用 `previous_response_id` 或 `conversation` 把历史存在服务端的请求无法比较，检查会以退出码 2 失败。
- token 数按 4 字节折合 1 个估算。金额只支持少数模型，其余显示 `price unknown`。
