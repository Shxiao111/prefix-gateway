"""Run mini-swe-agent's own agent, model and local environment on one scripted task.

The interactive `mini` command needs a console, so this uses the same classes without its prompts.
"""

import json
import sys
from pathlib import Path

import minisweagent
import yaml
from minisweagent.agents.default import DefaultAgent
from minisweagent.environments.local import LocalEnvironment
from minisweagent.models.litellm_model import LitellmModel

base_url, session, context_window, workspace = sys.argv[1:]
config = yaml.safe_load((Path(minisweagent.__file__).parent / "config" / "mini.yaml").read_text(encoding="utf-8"))
config["agent"].pop("mode")
config["model"]["model_kwargs"] |= {
    "api_base": base_url,
    "api_key": "unused",
    "extra_headers": {"x-gateway-session": session},
}
model = LitellmModel(
    model_name="openai/deepseek-v4-pro",
    context_window=int(context_window),
    cost_tracking="ignore_errors",
    **config["model"],
)
agent = DefaultAgent(model, LocalEnvironment(cwd=workspace, **config["environment"]), **config["agent"])
result = agent.run("The date helper prints two-digit years. Fix it.")
print(json.dumps({"exit": result["exit_status"], "calls": agent.n_calls} | agent.context.serialize()["info"]))
