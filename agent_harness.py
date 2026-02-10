from __future__ import annotations

import os
import subprocess
import tempfile
from dataclasses import dataclass
from typing import Sequence

from llm_layer import LLMMessage, LLMProvider, OpenAIProvider

@dataclass
class RunResult:
    stdout: str
    stderr: str
    returncode: int


SYSTEM_PROMPT = (
    "You are an agent that writes Python scripts to solve the user request. "
    "You must return ONLY a Python script, no explanations, no Markdown. "
    "The script should print its final output to stdout. "
    "Keep scripts short and safe."
)


def run_python_script(script_text: str, workdir: str) -> RunResult:
    script_path = os.path.join(workdir, "agent_script.py")
    with open(script_path, "w", encoding="utf-8") as f:
        f.write(script_text)

    repo_root = os.path.abspath(os.path.dirname(__file__))
    cmd = [
        "docker",
        "run",
        "--rm",
        "--network=none",
        "--cpus=1",
        "--memory=512m",
        "--pids-limit=256",
        "--read-only",
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,size=64m",
        "-v",
        f"{workdir}:/work:rw",
        "-v",
        f"{repo_root}:/repo:ro",
        "-w",
        "/work",
        "--user",
        "1000:1000",
        "-e",
        "PYTHONPATH=/repo",
        "agent-sandbox:latest",
        "python3",
        "/work/agent_script.py",
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=30,
    )
    return RunResult(proc.stdout, proc.stderr, proc.returncode)


class Agent:
    def __init__(
        self,
        *,
        provider: LLMProvider,
        model: str,
        temperature: float = 0.2,
        max_output_tokens: int = 1024,
        max_iters: int = 5,
        system_prompt: str = SYSTEM_PROMPT,
    ) -> None:
        self.provider = provider
        self.model = model
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.max_iters = max_iters
        self.system_prompt = system_prompt

    def run(self, user_request: str) -> str:
        messages: Sequence[LLMMessage] = [
            LLMMessage(role="system", content=self.system_prompt),
            LLMMessage(role="user", content=user_request),
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            for _ in range(self.max_iters):
                resp = self.provider.complete(
                    messages,
                    model=self.model,
                    temperature=self.temperature,
                    max_output_tokens=self.max_output_tokens,
                )
                script = resp.text

                result = run_python_script(script, tmpdir)
                if result.returncode == 0:
                    return result.stdout

                # Feed back the failed script and stderr for a retry.
                messages = [
                    *messages,
                    LLMMessage(role="assistant", content=script),
                    LLMMessage(
                        role="user",
                        content=(
                            "Your script failed.\n"
                            f"STDERR:\n{result.stderr}\n"
                            "Fix and retry. Return only a Python script."
                        ),
                    ),
                ]

        raise RuntimeError("Agent failed to produce a working script.")


if __name__ == "__main__":
    provider = OpenAIProvider()
    agent = Agent(provider=provider, model="gpt-5")
    output = agent.run("Read a CSV file called data.csv and print the mean of column x.")
    print(output)
