# prefix-gateway

检查 LLM agent 有没有改写已经发送过的提示前缀。前缀一变，供应商的前缀缓存就会失效，后面的内容要按未命中价重新计费。

它分两步工作：`serve` 是本地代理，原样转发请求并录制；`check` 逐条比较录制的请求，指出第一处改动的位置和估算损失。目前支持 OpenAI 兼容的 Chat Completions 接口。

我们用它测了 mini-swe-agent 和两个版本的 OpenCode，结果见 [实验记录](experiments/g1/README.md)。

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

## 在本地使用

```sh
uv run prefix-gateway serve --upstream https://api.deepseek.com
uv run prefix-gateway check recordings/*.jsonl
```

## 使用前须知

- **录制文件含完整的提示和代码**，不要提交或公开上传。请求头不会录制，所以不含 API key。
- **检查失败时，日志会显示改动处约 80 个字符的原文。** 公开仓库的日志所有人可见。
- 多个会话同时录制时，给每个会话设置不同的 `x-gateway-session` 请求头。没有它时，一次改写一半以上的消息会被当成新会话而漏报。该请求头不会转发给上游。
- 有意的历史压缩也会改写前缀，同样会报告。
- token 数按 4 字节折合 1 个估算。金额只支持少数模型，其余显示 `price unknown`。
