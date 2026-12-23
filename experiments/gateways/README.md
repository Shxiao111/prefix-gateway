# LLM 网关会不会改动前缀

日期：2026-12-23，在 Windows 上测试。被测版本：LiteLLM 1.114.2（代理模式）、Bifrost transport v2.9.2。

会话 → 网关 → 录制代理 → 按脚本回复的模型。会话只追加、从不改写，所以检查器报告的任何改动都来自网关。每个用例 4 个会话、每个 5 轮，每轮重复发送 3 次，用来发现不确定的序列化顺序。请求里有 16 个工具、非 ASCII 参数，以及会话中途插入的 system 消息。

## 结果

| 客户端接口 → 上游 | LiteLLM | Bifrost |
|---|---|---|
| Chat → OpenAI | 0 处 | **44 处，不确定是否影响缓存** |
| Chat → DeepSeek | 0 处 | 0 处 |
| Responses → OpenAI | 0 处 | 0 处 |
| Responses → DeepSeek（转换为 Chat） | 0 处 | 0 处 |

每个用例 60 个请求。

## Bifrost 的 44 处改动

Bifrost 把发往 OpenAI 的 Chat 请求转成 Responses。历史里的每个工具调用都会得到一个新的 `id`，而且每次请求都重新随机生成，完全相同的两个请求也不一样。其余内容不变。

`id` 是否参与 OpenAI 的缓存匹配，官方文档没有说明，要有真实 API 才能确认。所以检查器把它归为 `SAME_MEANING`，不计入可避免 miss 率。没有向上游报告，因为还不能证明它有害。

## 局限

- 只测了非流式请求和默认配置，每个网关一个版本。
- 只覆盖 OpenAI 和 DeepSeek，没有测 Anthropic、Bedrock 等需要改写消息结构的上游。

## 复现

```sh
uv venv .g1/litellm && uv pip install --python .g1/litellm/Scripts/python.exe "litellm[proxy]==1.114.2"
mkdir -p .g1/bifrost
curl -fLo .g1/bifrost/bifrost-http.exe https://downloads.getmaxim.ai/bifrost/v2.9.2/windows/amd64/bifrost-http.exe
uv run python experiments/gateways/compare.py      # 约 30 秒
```
