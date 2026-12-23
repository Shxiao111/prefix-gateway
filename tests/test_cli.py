"""M3: `check` works as a CI gate, on fixtures and on what the gateway really recorded."""

from pathlib import Path

import httpx
import pytest
from mock_provider import MockProvider
from prefix_gateway.cli import main
from prefix_gateway.proxy import create_app
from sessions import SCRIPT, clean_session, dump, record

FIXTURES = Path(__file__).parent.parent / "fixtures" / "sessions"


def test_clean_fixture_passes(capsys):
    assert main(["check", str(FIXTURES / "clean.jsonl")]) == 0
    assert "avoidable miss rate: 0.0%" in capsys.readouterr().out


def test_defective_fixture_fails_and_names_the_path(capsys):
    assert main(["check", str(FIXTURES / "clean.jsonl"), str(FIXTURES / "timestamp_in_system.jsonl")]) == 1
    out = capsys.readouterr().out
    assert out.count("MEANING_CHANGED at messages[0].content") == 4
    assert "10:01" in out


def test_same_meaning_change_fails_but_is_reported_as_uncertain(tmp_path, capsys):
    bodies = clean_session()[:2]
    bodies[1]["tools"][0] = dict(reversed(bodies[1]["tools"][0].items()))
    path = tmp_path / "s.jsonl"
    path.write_text(record([dump(b) for b in bodies]), encoding="utf-8")
    assert main(["check", str(path)]) == 1
    out = capsys.readouterr().out
    assert "SAME_MEANING at tools[0]" in out
    assert "avoidable miss rate: 0.0%" in out and "if changes that keep the meaning also miss" in out


@pytest.mark.parametrize("content", ["", "not json\n", '{"ts": 1}\n'])
def test_unusable_recording_is_an_error_not_a_pass(tmp_path, content):
    path = tmp_path / "bad.jsonl"
    path.write_text(content, encoding="utf-8")
    assert main(["check", str(path)]) == 2
    assert main(["check", str(tmp_path / "missing.jsonl")]) == 2


@pytest.mark.parametrize(("defective", "code"), [(False, 0), (True, 1)])
def test_record_then_check(running, tmp_path, capsys, defective, code):
    recording = tmp_path / "run.jsonl"
    with (
        running(MockProvider(SCRIPT).app) as upstream,
        running(create_app(upstream, recording)) as gateway,
        httpx.Client(trust_env=False) as client,
    ):
        for minute, body in enumerate(clean_session()):
            if defective:
                body["messages"][0]["content"] += f"Time: 10:0{minute}"
            client.post(f"{gateway}/v1/chat/completions", content=dump(body)).raise_for_status()
    assert main(["check", str(recording)]) == code
    assert "provider reported" in capsys.readouterr().out
