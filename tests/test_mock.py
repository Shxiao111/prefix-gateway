"""M1: the simulated cache must bill exactly what a hand calculation gives."""

import json
from decimal import Decimal

import pytest
from mock_provider import MockProvider
from prefix_gateway.cost import MODELS, read_usage, usage_usd


def message(role: str, tokens: int) -> str:
    """Original text of a message that is exactly `tokens` long at 4 bytes per token."""
    empty = json.dumps({"role": role, "content": ""})
    return json.dumps({"role": role, "content": "x" * (tokens * 4 - len(empty))})


def body(model: str, *messages: str) -> str:
    return f'{{"model": "{model}", "messages": [{", ".join(messages)}]}}'


SYSTEM, USER = message("system", 1000), message("user", 500)
ASSISTANT, RESULT = message("assistant", 100), message("user", 400)

# (seconds since start, messages, (cached, written, uncached), dollars with 50 output tokens)
OPENAI = [
    (0, [SYSTEM], (0, 0, 1000), "0.0025"),  # 1000 < 1024: not cached. 1000*2 + 50*10
    (1, [SYSTEM, USER], (0, 1500, 0), "0.00425"),  # 1500*2.5 + 500
    (2, [SYSTEM, USER, ASSISTANT, RESULT], (1500, 500, 0), "0.0019"),  # 1500*0.1 + 500*2.5 + 500
    (1801, [SYSTEM, USER, ASSISTANT, RESULT], (2000, 0, 0), "0.0007"),  # inside 30 minutes, refreshes
    (3602, [SYSTEM, USER, ASSISTANT, RESULT], (0, 2000, 0), "0.0055"),  # one second too late
]
DEEPSEEK = [
    (0, [SYSTEM], (0, 0, 1000), "0.000759"),  # 1000*0.66 + 50*1.98
    (1, [SYSTEM, USER], (1000, 0, 500), "0.000451"),  # 1000*0.022 + 500*0.66 + 99
    (2, [USER, SYSTEM], (0, 0, 1500), "0.001089"),  # reordered
]


@pytest.mark.parametrize(("model", "steps"), [("gpt-6.2-sol", OPENAI), ("deepseek-v4-pro", DEEPSEEK)])
def test_billing_matches_hand_calculation(model, steps):
    now = 0
    provider = MockProvider([], clock=lambda: now)
    for now, messages, expected, dollars in steps:
        usage = read_usage(provider.usage(body(model, *messages), output=50))
        assert usage == (*expected, 50)
        assert usage_usd(MODELS[model], usage) == Decimal(dollars)


def test_models_do_not_share_a_cache():
    provider = MockProvider([])
    provider.usage(body("deepseek-v4-pro", SYSTEM), 1)
    assert read_usage(provider.usage(body("deepseek-flash", SYSTEM), 1)).cached == 0
