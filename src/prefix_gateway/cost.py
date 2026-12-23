"""Dated provider rules and prices, and the money arithmetic built on them."""

from decimal import Decimal
from typing import NamedTuple


class Model(NamedTuple):
    """Prices are USD per million tokens."""

    hit: Decimal
    miss: Decimal
    write: Decimal
    output: Decimal
    min_tokens: int  # shortest prefix the provider caches
    ttl_s: int


def _model(hit: str, miss: str, write: str, output: str, min_tokens: int, ttl_s: int) -> Model:
    return Model(Decimal(hit), Decimal(miss), Decimal(write), Decimal(output), min_tokens, ttl_s)


# Read from the official pricing and caching pages on 2026-12-23.
# DeepSeek: off-peak prices (peak is double). It publishes no minimum prefix and only "a few hours
# to a few days" of lifetime, so 1 token and 3 hours are assumptions.
# shortcut: OpenAI short-context prices only, add the long-context tier when sessions reach it
MODELS = {
    "deepseek-flash": _model("0.003", "0.15", "0.15", "0.60", 1, 3 * 3600),
    "deepseek-v4-pro": _model("0.022", "0.66", "0.66", "1.98", 1, 3 * 3600),
    "gpt-6.2-sol": _model("0.10", "2.00", "2.50", "10.00", 1024, 1800),
    "gpt-6.1-terra": _model("0.05", "1.00", "1.25", "5.00", 1024, 1800),
    "gpt-6-luna": _model("0.01", "0.10", "0.125", "0.50", 1024, 1800),
}


class Usage(NamedTuple):
    cached: int
    written: int
    uncached: int
    output: int


def read_usage(usage: dict) -> Usage:
    """Normalize the `usage` object of an OpenAI or DeepSeek response, from either API."""
    details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
    cached = usage.get("prompt_cache_hit_tokens", details.get("cached_tokens")) or 0
    written = details.get("cache_write_tokens") or 0
    prompt = usage.get("prompt_tokens") or usage.get("input_tokens") or 0
    output = usage.get("completion_tokens") or usage.get("output_tokens") or 0
    return Usage(cached, written, prompt - cached - written, output)


def usage_usd(model: Model, usage: Usage) -> Decimal:
    return (
        usage.cached * model.hit
        + usage.written * model.write
        + usage.uncached * model.miss
        + usage.output * model.output
    ) / 1_000_000


def lost_usd(model: Model, tokens: int) -> Decimal:
    """Extra cost of re-sending `tokens` cold when they could have been cache hits."""
    return tokens * (model.write - model.hit) / 1_000_000
