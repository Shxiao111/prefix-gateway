"""M3: seeded defects are located at the exact path, and clean sessions raise no alarm."""

import json

import pytest
from hypothesis import given
from hypothesis import strategies as st
from prefix_gateway.ledger import BYTES_ONLY, MEANING_CHANGED, Request, compare, divergence, group
from prefix_gateway.spans import children, split
from sessions import clean_session, dump


def shuffled(value: dict) -> dict:
    return dict(reversed(value.items()))


def edit(change):
    """A defect that edits the parsed request."""

    def apply(body: dict) -> str:
        change(body)
        return dump(body)

    return apply


def set_in(*path_and_value):
    *path, last, value = path_and_value

    def change(body):
        for key in path:
            body = body[key]
        body[last] = value(body[last]) if callable(value) else value

    return edit(change)


def swap(items, i, j):
    items[i], items[j] = items[j], items[i]


def escape_unicode(body: dict) -> str:
    user = body["messages"][1]
    return dump(body).replace(dump(user), json.dumps(user))


NEW_TOOL = {"type": "function", "function": {"name": "plugin", "parameters": {}}}
HOISTED = {"role": "system", "content": "Be brief."}

# name: (defect applied to one request, expected verdict, expected path)
DEFECTS = {
    "timestamp in system prompt": (
        set_in("messages", 0, "content", lambda c: c + "Time: 10:01"), MEANING_CHANGED, "messages[0].content"),
    "request id in first user message": (
        set_in("messages", 1, "content", lambda c: c + " [req 7f3a]"), MEANING_CHANGED, "messages[1].content"),
    "tools reordered": (
        edit(lambda b: swap(b["tools"], 1, 2)), MEANING_CHANGED, "tools[1].function.name"),
    "tool added": (
        edit(lambda b: b["tools"].append(NEW_TOOL)), MEANING_CHANGED, "tools[4]"),
    "last tool removed": (
        edit(lambda b: b["tools"].pop()), MEANING_CHANGED, "tools[3]"),
    "all tools dropped": (
        edit(lambda b: b.pop("tools")), MEANING_CHANGED, "tools[0]"),
    "tool description changed": (
        set_in("tools", 2, "function", "description", "Replace a file (v2)."),
        MEANING_CHANGED, "tools[2].function.description"),
    "tool enum changed": (
        set_in("tools", 3, "function", "parameters", "properties", "mode", "enum", 1, "glob"),
        MEANING_CHANGED, "tools[3].function.parameters.properties.mode.enum[1]"),
    "required list reordered": (
        set_in("tools", 0, "function", "parameters", "required", lambda r: r[::-1]),
        MEANING_CHANGED, "tools[0].function.parameters.required[0]"),
    "schema keys serialized in another order": (
        set_in("tools", 2, "function", "parameters", "properties", shuffled),
        BYTES_ONLY, "tools[2].function.parameters.properties"),
    "unicode escaped differently": (escape_unicode, BYTES_ONLY, "messages[1].content"),
    "old tool result trimmed": (
        set_in("messages", 3, "content", lambda c: c[:40] + "..."), MEANING_CHANGED, "messages[3].content"),
    "old tool result deleted": (
        edit(lambda b: b["messages"].pop(3)), MEANING_CHANGED, "messages[3].role"),
    "sliding window": (
        edit(lambda b: b["messages"].__delitem__(slice(1, 3))), MEANING_CHANGED, "messages[1].role"),
    "system message hoisted": (
        edit(lambda b: b["messages"].insert(1, HOISTED)), MEANING_CHANGED, "messages[1].role"),
    "messages reordered": (
        edit(lambda b: swap(b["messages"], 3, 5)), MEANING_CHANGED, "messages[3].tool_call_id"),
    "tool arguments re-serialized": (
        set_in("messages", 2, "tool_calls", 0, "function", "arguments", lambda a: json.dumps(json.loads(a))),
        MEANING_CHANGED, "messages[2].tool_calls[0].function.arguments"),
    "tool call id regenerated": (
        set_in("messages", 2, "tool_calls", 0, "id", "call_new"), MEANING_CHANGED, "messages[2].tool_calls[0].id"),
    "null content became empty string": (
        set_in("messages", 2, "content", ""), MEANING_CHANGED, "messages[2].content"),
    "field dropped from old message": (
        edit(lambda b: b["messages"][2].pop("content")), MEANING_CHANGED, "messages[2].content"),
    "integer became boolean": (
        set_in("tools", 0, "function", "strict", True), MEANING_CHANGED, "tools[0].function.strict"),
    "reasoning effort changed": (
        edit(lambda b: b.update(reasoning_effort="low")), MEANING_CHANGED, "reasoning_effort"),
    "model switched": (
        edit(lambda b: b.update(model="deepseek-flash")), MEANING_CHANGED, "model"),
}  # fmt: skip


def test_there_are_at_least_twenty_defects():
    assert len(DEFECTS) >= 20


@pytest.mark.parametrize("session_header", ["", "s1"])
@pytest.mark.parametrize("name", DEFECTS)
def test_seeded_defect_is_located(name, session_header):
    defect, verdict, path = DEFECTS[name]
    bodies = clean_session()[:4]
    for body in bodies:
        body["tools"][0]["function"]["strict"] = 1
    texts = [dump(b) for b in bodies[:3]] + [defect(bodies[3])]
    threads = group([Request(t, session_header) for t in texts])
    assert [len(t) for t in threads] == [4], "the defect must not pass as a new conversation"

    *_, before, after = threads[0]
    findings = compare(before.blocks, after.blocks)
    assert [(f.verdict, f.path) for f in findings] == [(verdict, path)]
    assert findings[0].lost_tokens > 0


def test_lost_tokens_are_counted_from_the_divergence():
    previous, current = clean_session()[2:4]
    current["messages"][3]["content"] = "[cleared]"
    old, new = split(dump(previous)), split(dump(current))
    after = {f"messages[{i}]" for i in range(3, 10)}
    expected = min(sum(b.tokens for b in blocks if b.path in after) for blocks in (old, new))
    assert compare(old, new)[0].lost_tokens == expected


def test_bytes_only_change_does_not_hide_a_later_real_one():
    previous, current = clean_session()[2:4]
    current["tools"][0] = shuffled(current["tools"][0])
    current["messages"][3]["content"] = "[cleared]"
    found = compare(split(dump(previous)), split(dump(current)))
    assert [(f.verdict, f.path) for f in found] == [
        (BYTES_ONLY, "tools[0]"),
        (MEANING_CHANGED, "messages[3].content"),
    ]


def test_retry_and_rewind_cost_nothing():
    first, second = (split(dump(b)) for b in clean_session()[1:3])
    assert compare(second, second) == []
    assert compare(second, first) == []


def test_side_request_does_not_hide_or_fake_a_rewrite():
    *history, last = clean_session()
    summary = history[-1] | {"messages": [*history[-1]["messages"][:-1], {"role": "user", "content": "Summarize."}]}
    earlier = [Request(dump(b)) for b in [*history, summary]]
    assert compare(earlier[-1].blocks, split(dump(last)))
    assert divergence(earlier, Request(dump(last))) == []

    # The rewritten request still extends the first ones, which end before the change.
    rewritten = json.loads(dump(last))
    rewritten["messages"][-3]["content"] = "rewritten"
    [finding] = divergence(earlier, Request(dump(rewritten)))
    assert finding.path.startswith(f"messages[{len(last['messages']) - 3}]")


def test_interleaved_conversations_raise_no_alarm():
    main = clean_session()
    twin = clean_session()  # same opening prompt, different tool output
    for body in twin:
        for message in body["messages"]:
            if message["role"] == "tool":
                message["content"] = "other: " + message["content"]
    title = {"model": "deepseek-flash", "messages": [HOISTED, main[0]["messages"][1]]}
    order = [main[0], title, twin[0], main[1], twin[1], main[2], twin[2], twin[3], main[3]]
    threads = group([Request(dump(b)) for b in order])
    assert len(threads) == 3
    for thread in threads:
        for before, after in zip(thread, thread[1:]):
            assert compare(before.blocks, after.blocks) == []


values = st.recursive(
    st.none() | st.booleans() | st.integers() | st.floats(allow_nan=False, allow_infinity=False) | st.text(),
    lambda inner: st.lists(inner, max_size=4) | st.dictionaries(st.text(), inner, max_size=4),
    max_leaves=12,
)
messages = st.lists(st.dictionaries(st.text(), values, max_size=4), max_size=6)


@given(st.dictionaries(st.text(), values) | st.lists(values), st.sampled_from([None, 0, 2]), st.booleans())
def test_children_return_the_original_text(value, indent, ascii_only):
    raw = json.dumps(value, indent=indent, ensure_ascii=ascii_only)
    parts = list(children(raw))
    expected = list(value.items()) if isinstance(value, dict) else list(enumerate(value))
    assert [(key, json.loads(text)) for key, text in parts] == expected
    assert all(text in raw for _, text in parts)


@given(messages, messages, messages)
def test_append_only_never_alarms(tools, history, extra):
    before = split(json.dumps({"tools": tools, "messages": history}))
    after = split(json.dumps({"messages": history + extra, "tools": tools, "temperature": 1}))
    assert compare(before, after) == []


def reorder(value, rng):
    if isinstance(value, dict):
        items = [(k, reorder(v, rng)) for k, v in value.items()]
        rng.shuffle(items)
        return dict(items)
    return [reorder(v, rng) for v in value] if isinstance(value, list) else value


@given(messages, st.randoms(use_true_random=False), st.booleans())
def test_key_order_and_escaping_are_not_a_change_of_meaning(history, rng, ascii_only):
    before = json.dumps({"messages": history})
    after = json.dumps({"messages": reorder(history, rng)}, ensure_ascii=ascii_only)
    verdicts = [f.verdict for f in compare(split(before), split(after))]
    assert verdicts == ([] if split(before) == split(after) else [BYTES_ONLY])


@given(messages.filter(bool), st.data())
def test_an_edited_message_is_always_found(history, data):
    index = data.draw(st.integers(0, len(history) - 1))
    edited = [*history]
    edited[index] = {**history[index], "edited": object.__name__}
    found = compare(split(json.dumps({"messages": history})), split(json.dumps({"messages": edited})))
    if history[index].get("edited") != "object":
        assert [(f.verdict, f.path) for f in found] == [(MEANING_CHANGED, f"messages[{index}].edited")]
