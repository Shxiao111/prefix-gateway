"""G1: do real coding harnesses rewrite the prefix they already sent?

Real harness -> real gateway -> scripted model. The harness requests are genuine; only the model's
replies are written here, so nothing is billed. Needs mini-swe-agent in .g1/mini and the OpenCode
binaries in .g1/opencode1 and .g1/opencode2 (see README.md). Usage: uv run python experiments/g1/run.py [scenario ...]
"""

import json
import os
import shutil
import stat
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import uvicorn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))

from mock_provider import MockProvider  # noqa: E402
from prefix_gateway.proxy import create_app  # noqa: E402

WORK = ROOT / ".g1" / "work"
MINI = ROOT / ".g1" / "mini" / "Scripts" / "python.exe"
SUMMARY = "Summary: read the helper, found %y, replaced it with %Y, tests pass. Next: check callers. " * 6

# Tool output sizes in characters, spread over the deciles of 40 real SWE-bench trajectories.
SIZES = [881, 53, 2779, 443, 1790, 175, 4745, 675, 1220]

EMIT = """import sys
n, size = int(sys.argv[1]), int(sys.argv[2])
text = "".join(f"src/module_{n}.py:{i}: value_{i} = compute({n}, {i})  # line {i}\\n" for i in range(size // 40 + 1))
print(text[:size])
"""


class ScriptedModel(MockProvider):
    """Calls the shell until `calls_left` runs out, then ends the turn."""

    def __init__(self, finish: str | dict) -> None:
        super().__init__([])
        self.finish = finish
        self.calls_left = 0
        self.step = 0
        self.lock = threading.Lock()

    def choose(self, body: dict) -> str | dict:
        # Titles have no tools. Compaction requests may keep them, to stay on the cached prefix.
        last = str(body["messages"][-1]["content"])
        if "You MUST summarize the conversation" in last:
            return "\n\n".join(f"{line}\n{SUMMARY}" for line in last.splitlines() if line.startswith("## "))
        if not body.get("tools") or body.get("tool_choice") == "none":
            return SUMMARY
        with self.lock:
            if not self.calls_left:
                return self.finish
            self.calls_left -= 1
            self.step += 1
            step = self.step
        tools = {t["function"]["name"]: t["function"]["parameters"]["properties"] for t in body["tools"]}
        if "read" in tools and step % 5 == 0:
            key = "filePath" if "filePath" in tools["read"] else "path"
            return {"tool": "read", "args": {key: str(self.workspace / "helper.py")}}
        if "todowrite" in tools and step % 7 == 0:
            todo = {"content": f"Check module {step}", "status": "in_progress", "priority": "high"}
            return {"tool": "todowrite", "args": {"todos": [todo]}}
        shell = "shell" if "shell" in tools else "bash"
        args = {"command": f"python emit.py {step} {SIZES[step % len(SIZES)]}"}
        if "description" in tools[shell]:
            args["description"] = f"Inspect module {step}"
        return {"tool": shell, "args": args}


@contextmanager
def running(app):
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
    thread = threading.Thread(target=server.run)
    thread.start()
    while not server.started:
        time.sleep(0.01)
    try:
        yield f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"
    finally:
        server.should_exit = True
        thread.join()


def isolated_env(folder: Path) -> dict[str, str]:
    """No user config, credentials, plugins or personal instructions can enter the recording."""
    keep = ("PATH", "PATHEXT", "SYSTEMROOT", "SYSTEMDRIVE", "COMSPEC", "WINDIR", "NUMBER_OF_PROCESSORS")
    env = {k: v for k, v in os.environ.items() if k.upper() in keep}
    for name in ("USERPROFILE", "HOME", "APPDATA", "LOCALAPPDATA", "TEMP", "TMP", "MSWEA_GLOBAL_CONFIG_DIR",
                 "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME", "XDG_CACHE_HOME"):  # fmt: skip
        path = folder / "home" / name.lower()
        path.mkdir(parents=True)
        env[name] = str(path)
    return env | {
        "NO_PROXY": "127.0.0.1,localhost",
        "PYTHONUTF8": "1",
        "MSWEA_SILENT_STARTUP": "1",
        "LITELLM_LOCAL_MODEL_COST_MAP": "True",
        "OPENCODE_DISABLE_AUTOUPDATE": "true",
        "OPENCODE_DISABLE_MODELS_FETCH": "true",
        "OPENCODE_DISABLE_CLAUDE_CODE": "true",
        "OPENCODE_DISABLE_LSP_DOWNLOAD": "true",
    }


class Harness:
    def __init__(self, name: str, url: str, model: ScriptedModel, folder: Path) -> None:
        self.name, self.url, self.model = name, url, model
        self.env = isolated_env(folder)
        self.workspace = model.workspace = folder / "workspace"
        self.workspace.mkdir()
        (self.workspace / "emit.py").write_text(EMIT)
        (self.workspace / "helper.py").write_text("def fmt(d):\n    return d.strftime('%y-%m-%d')\n")
        subprocess.run(["git", "init", "-q", str(self.workspace)], check=True, env=self.env)

    def run(self, command: list, calls: int) -> str:
        self.model.calls_left = calls
        done = subprocess.run(
            [str(c) for c in command], cwd=self.workspace, env=self.env, stdin=subprocess.DEVNULL,
            capture_output=True, encoding="utf-8", errors="replace", timeout=240,
        )  # fmt: skip
        if done.returncode or self.model.calls_left:
            raise RuntimeError(f"{self.name}: exit {done.returncode}\n{done.stdout[-1500:]}\n{done.stderr[-2500:]}")
        return done.stdout

    def mini(self, calls: int, context: int = 128_000) -> None:
        driver = Path(__file__).with_name("mini_driver.py")
        print(self.name, self.run([MINI, driver, f"{self.url}/v1", self.name, context, self.workspace], calls).splitlines()[-1])

    def opencode(self, calls: int, *, agent: str = "build", context: int = 128_000, **extra) -> None:
        """One user prompt. After the first, prompts continue the same session in a new process."""
        config = {
            "model": "gateway/deepseek-v4-pro",
            "small_model": "gateway/deepseek-v4-pro",
            "enabled_providers": ["gateway"],
            "share": "disabled",
            "provider": {"gateway": {
                "npm": "@ai-sdk/openai-compatible",
                "options": {"baseURL": f"{self.url}/v1", "apiKey": "unused",
                            "headers": {"x-gateway-session": self.name}},
                "models": {"deepseek-v4-pro": {"tool_call": True, "limit": {"context": context, "output": 8192}}},
            }},
        } | extra  # fmt: skip
        self.env["OPENCODE_CONFIG_CONTENT"] = json.dumps(config)
        version = self.name.split("_")[0]
        binary = ROOT / ".g1" / version / "package" / "bin" / "opencode.exe"
        first = not self.model.received
        flags = ["--auto", "--agent", agent, *([] if first else ["--continue"])]
        if version == "opencode2":
            flags.append("--standalone")  # otherwise it leaves a background service running
        prompt = "The date helper prints two-digit years. Fix it." if first else "Now check the other callers too."
        self.run([binary, "run", *flags, prompt], calls)


def mini_long(h: Harness) -> None:
    h.mini(calls=40)


def mini_compaction(h: Harness) -> None:
    h.mini(calls=40, context=16_000)


def long(h: Harness) -> None:
    h.opencode(calls=40)


def compaction(h: Harness) -> None:
    # Small windows, so that 40 calls are enough. The two versions reserve different amounts.
    h.opencode(calls=40, context=28_000 if h.name.startswith("opencode1") else 20_000)


def resume(h: Harness) -> None:
    for _ in range(4):
        h.opencode(calls=6)


def plan_then_build(h: Harness) -> None:
    h.opencode(calls=4, agent="plan")
    h.opencode(calls=4, agent="plan")
    h.opencode(calls=4)
    h.opencode(calls=4)


def tool_added(h: Harness) -> None:
    server = {"type": "local", "command": [sys.executable, str(Path(__file__).with_name("mcp_server.py"))]}
    h.opencode(calls=6)
    h.opencode(calls=6, mcp={"extra": server})
    h.opencode(calls=6, mcp={"extra": server})


SCENARIOS = {f.__name__: f for f in (mini_long, mini_compaction)} | {
    f"{version}_{f.__name__}": f
    for version in ("opencode1", "opencode2")
    for f in (long, compaction, resume, plan_then_build, tool_added)
}


def _delete_read_only(function, path, _) -> None:
    os.chmod(path, stat.S_IWRITE)  # Git marks its object files read-only
    function(path)


def run(name: str) -> None:
    folder = WORK / name
    if folder.exists():
        shutil.rmtree(folder, onexc=_delete_read_only)
    folder.mkdir(parents=True)
    submit = {"tool": "bash", "args": {"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"}}
    model = ScriptedModel(submit if name.startswith("mini") else "The helper now prints four-digit years.")
    with running(model.app) as upstream, running(create_app(upstream, folder / "recording.jsonl")) as url:
        SCENARIOS[name](Harness(name, url, model, folder))
    print(f"{name}: {len(model.received)} requests")


if __name__ == "__main__":
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(run, sys.argv[1:] or SCENARIOS))
