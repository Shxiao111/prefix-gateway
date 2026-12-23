"""R1 probe, against local servers only: verdicts, reports, and the guards that keep it from spending."""

import json
import socket

import probe
import pytest
from mock_provider import MockProvider
from prefix_gateway.cost import Usage
from prefix_gateway.ledger import MEANING_CHANGED, SAME_MEANING, compare
from prefix_gateway.spans import split
from starlette.responses import JSONResponse

KEY = "sk-secret-value"
SAME_JSON = {"tool_key_order", "message_key_order", "unicode_escape", "whitespace", "item_id"}
PROVIDERS = list(probe.PROVIDERS)


class MeaningCache(MockProvider):
    """Hits whenever the JSON is equal, whatever its spelling and item ids."""

    def usage(self, body: str, output: int) -> dict:
        value = json.loads(body)
        for item in value.get("input", []):
            item.pop("id", None)
        return super().usage(json.dumps(value, sort_keys=True), output)


class Scripted(MockProvider):
    """`answer(n)` replaces the nth reply, from 1, with an error or another usage; None keeps it."""

    def __init__(self, answer) -> None:
        super().__init__([])
        self.answer = answer

    async def complete(self, request):
        reply = await super().complete(request)
        return self.answer(len(self.received)) or reply


@pytest.fixture(autouse=True)
def local_only(monkeypatch):
    """No real key can be used, and any connection that leaves this machine fails the test."""
    for provider in probe.PROVIDERS.values():
        monkeypatch.setenv(provider.key_name, KEY)
    connect, outside = socket.socket.connect, []

    def guarded(self, address):
        if address[0] not in ("127.0.0.1", "::1"):
            outside.append(address)
            raise OSError(f"blocked {address}")
        return connect(self, address)

    monkeypatch.setattr(socket.socket, "connect", guarded)
    yield
    assert not outside


@pytest.fixture
def start(running, tmp_path):
    """Run the probe against a mock: `start(mock, *flags)` -> (exit code, JSON report, Markdown report)."""

    def go(mock, *flags, provider="deepseek", send=True):
        out = tmp_path / "out"
        with running(mock.app) as url:
            flags = [*flags, *(["--run"] if send else [])]
            code = probe.main([provider, "--base-url", f"{url}/v1", "--wait", "0", "--out", str(out), *flags])
        return code, *read(out)

    return go


def read(out):
    if not out.exists():
        return None, None
    (report,), (table,) = out.glob("*.json"), out.glob("*.md")
    return json.loads(report.read_text(encoding="utf-8")), table.read_text(encoding="utf-8")


def verdicts(report):
    return {name: change["verdict"] for name, change in report["changes"].items()}


@pytest.mark.parametrize("name", PROVIDERS)
def test_each_change_alters_only_what_it_claims_and_early(name):
    provider = probe.PROVIDERS[name]
    for change_name, change in probe.changes(provider, 9).items():
        body = probe.original(provider, provider.model) | change.before
        blocks = split(probe.dump(body))
        findings = compare(blocks, split(change.apply(json.loads(json.dumps(body)))))
        expected = [] if change_name == "expiry" else [SAME_MEANING if change_name in SAME_JSON else MEANING_CHANGED]
        assert [f.verdict for f in findings] == expected, change_name
        total = sum(b.tokens for b in blocks)
        assert 3000 < total < 5000
        assert all(f.lost_tokens > 0.9 * total for f in findings), change_name


@pytest.mark.parametrize("name", PROVIDERS)
@pytest.mark.parametrize("cache", [MockProvider, MeaningCache])
def test_finds_the_rules_of_the_cache(start, name, cache):
    mock = cache([])
    code, report, table = start(mock, "--groups", "2", provider=name)
    found = verdicts(report)
    harmless = SAME_JSON & found.keys() if cache is MeaningCache else set()
    assert found == {change: "HIT" if change in harmless else "MISS" for change in probe.changes(probe.PROVIDERS[name], None)}
    assert code == 0 and report["stopped"] is None
    assert len(mock.received) == len(found) * 2 * 3
    assert mock.headers[0]["authorization"] == f"Bearer {KEY}"
    assert ("item_id" in found) == (name == "openai-responses")

    reported = [u for c in report["changes"].values() for g in c["groups"] for u in g["usage"]]
    assert report["tokens"] == sum(u["total_tokens"] for u in reported)
    assert report["usd"] > 0
    row = next(line for line in table.splitlines() if line.startswith("| `tool_key_order`"))
    assert ("| HIT |" if harmless else "| MISS |") in row and "| 2/2 |" in row
    assert "不可信" not in table and "没有跑完" not in table


@pytest.mark.parametrize("wait, verdict", [(1800, "HIT"), (3 * 3600 + 1, "MISS")])
def test_expiry_waits_before_the_third_request_only(start, monkeypatch, wait, verdict):
    now, pauses = [0.0], []

    def sleep(seconds):
        pauses.append(seconds)
        now[0] += seconds

    monkeypatch.setattr(probe, "sleep", sleep)
    mock = MockProvider([], clock=lambda: now[0])
    _, report, _ = start(mock, "--only", "expiry", "--expiry-wait", str(wait), "--groups", "1")
    assert pauses == [0, 0, wait]
    assert mock.received[0] == mock.received[1] == mock.received[2]
    assert verdicts(report) == {"expiry": verdict}


@pytest.mark.parametrize(
    "cached, verdict",
    [((0, 3968, 3968), "HIT"), ((0, 3968, 3584), "HIT"), ((0, 3968, 2048), "PARTIAL"), ((0, 3968, 128), "MISS"),
     ((0, 0, 0), "VOID"), ((0, 1024, 0), "VOID"), ((3968, 3968, 3968), "VOID"), ((128, 3968, 0), "MISS")],
)  # fmt: skip
def test_judge(cached, verdict):
    assert probe.judge(*(Usage(c, 0, 4000 - c, 1) for c in cached))[0] == verdict


def test_groups_that_disagree_are_mixed():
    assert probe.overall([{"verdict": v} for v in ("HIT", "VOID", "HIT")]) == "HIT"
    assert probe.overall([{"verdict": v} for v in ("HIT", "MISS")]) == "MIXED"
    assert probe.overall([{"verdict": "VOID"}]) == "NO_DATA"


def test_a_provider_that_never_hits_gives_no_verdict(start):
    usage = {"prompt_tokens": 4000, "completion_tokens": 1}  # no cache fields at all
    mock = Scripted(lambda n: JSONResponse({"usage": usage}))
    code, report, table = start(mock, "--only", "text", "whitespace", "--groups", "1")
    assert code == 1
    assert set(verdicts(report).values()) == {"NO_DATA"}
    assert "the identical request did not hit" in table and "不可信" in table


def test_dry_run_is_the_default_and_needs_no_key(start, monkeypatch, capsys):
    monkeypatch.delenv("DEEPSEEK_API_KEY")
    mock = MockProvider([])
    code, report, _ = start(mock, send=False)
    out = capsys.readouterr().out
    assert code == 0 and report is None and mock.received == []
    assert "= 81 requests" in out and "input and at most 1296 output tokens" in out
    assert "about $0.0" in out and "nothing was sent" in out


def test_missing_key_is_an_error(start, monkeypatch, capsys):
    monkeypatch.delenv("DEEPSEEK_API_KEY")
    mock = MockProvider([])
    code, report, _ = start(mock)
    assert code == 2 and report is None and mock.received == []
    assert "DEEPSEEK_API_KEY is not set" in capsys.readouterr().err


def test_a_plan_over_the_limit_is_refused(start, capsys):
    mock = MockProvider([])
    code, report, _ = start(mock, "--token-limit", "300000")
    assert code == 2 and report is None and mock.received == []
    assert "over --token-limit" in capsys.readouterr().err


def test_stops_when_real_usage_reaches_the_limit(start):
    usage = {"prompt_tokens": 20_000, "completion_tokens": 0}  # five times the estimate
    mock = Scripted(lambda n: JSONResponse({"usage": usage}))
    code, report, table = start(mock, "--only", "text", "--token-limit", "50000")
    assert code == 1
    assert len(mock.received) == 3 and report["tokens"] == 60_000  # 40,000 + an estimate of 4,000 still fitted
    assert "--token-limit 50000 reached" in report["stopped"] and "没有跑完" in table


@pytest.mark.parametrize("flags", [["--groups", "0"], ["--wait", "-1"], ["--only", "item_id"], ["--base-url", "x"]])
def test_bad_arguments_are_refused(flags):
    with pytest.raises(SystemExit) as stop:
        probe.main(["deepseek", "--run", *flags])
    assert stop.value.code == 2


def test_one_rejected_change_does_not_end_the_run(start):
    mock = Scripted(lambda n: JSONResponse({"error": {"message": "Unknown parameter"}}, 400) if n <= 2 else None)
    code, report, table = start(mock, "--only", "text", "whitespace", "--groups", "2")
    assert code == 1  # `text` lost both groups at their first request
    assert verdicts(report) == {"text": "NO_DATA", "whitespace": "MISS"}
    assert "- `text`：HTTP 400" in table and "Unknown parameter" in table
    assert len(mock.received) == 2 + 2 * 3


def test_a_wrong_key_stops_at_once_and_is_not_written_down(start, tmp_path, capsys):
    mock = Scripted(lambda n: JSONResponse({"error": {"message": f"Incorrect API key: {KEY}"}}, 401))
    code, report, table = start(mock)
    assert code == 1 and len(mock.received) == 1
    assert "HTTP 401" in report["stopped"] and "Incorrect API key: ***" in table
    assert report["tokens"] == 0
    written = "".join(path.read_text(encoding="utf-8") for path in (tmp_path / "out").iterdir())
    assert KEY not in written + capsys.readouterr().out


def test_no_reply_voids_the_group_and_counts_as_spent(tmp_path):
    flags = ["--base-url", "http://127.0.0.1:1", "--only", "text", "--groups", "1", "--out", str(tmp_path)]
    assert probe.main(["deepseek", "--run", *flags]) == 1
    report, _ = read(tmp_path)
    assert "no reply: ConnectError" in report["changes"]["text"]["groups"][0]["reason"]
    assert report["tokens"] > 3000


def test_an_interrupted_run_keeps_finished_groups(start, monkeypatch, tmp_path):
    pauses = []

    def sleep(seconds):
        pauses.append(seconds)
        if len(pauses) == 5:  # inside the second group
            raise KeyboardInterrupt

    monkeypatch.setattr(probe, "sleep", sleep)
    with pytest.raises(KeyboardInterrupt):
        start(MockProvider([]), "--only", "text")
    report, table = read(tmp_path / "out")
    assert report["stopped"] == "interrupted" and "没有跑完" in table
    assert [g["verdict"] for g in report["changes"]["text"]["groups"]] == ["MISS"]
