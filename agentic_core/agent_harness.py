from __future__ import annotations

import os
import subprocess
import tempfile
from dataclasses import dataclass

from llm_layer import LLMMessage, LLMProvider, OpenAIProvider, LLMResponse


@dataclass
class RunResult:
    stdout: str
    stderr: str
    returncode: int


SYSTEM_PROMPT: str = (
    "You are an agent that writes Python scripts to solve the user request. "
    "You must return ONLY a Python script, no explanations, no Markdown. "
    "The script should print its final output to stdout. "
    "Keep scripts short and safe."
)


def run_python_script(script_text: str, workdir: str) -> RunResult:
    script_path: str = os.path.join(workdir, "agent_script.py")
    with open(script_path, "w", encoding="utf-8") as f:
        f.write(script_text)

    repo_root: str = os.path.abspath(os.path.dirname(__file__))
    cmd: list[str] = [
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
    proc: subprocess.CompletedProcess[str] = subprocess.run(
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
        max_iters: int = 5,
        system_prompt: str = SYSTEM_PROMPT,
    ) -> None:
        self.provider: LLMProvider = provider
        self.model: str = model
        self.max_iters: int = max_iters
        self.system_prompt: str = system_prompt
        self.messages: list[LLMMessage] = []
        self.total_input_tokens: int = 0
        self.total_output_tokens: int = 0
        self.total_tokens: int = 0

        self.messages.append(
                LLMMessage(role="system", content=self.system_prompt)
            )
        self.responses: list[LLMResponse] = []

    def run(self, user_request: str, verbose: bool = False) -> str:
        self.messages.append(LLMMessage(role="user", content=user_request))

        with tempfile.TemporaryDirectory() as tmpdir:
            for _ in range(self.max_iters):
                resp: LLMResponse = self.provider.complete(
                    self.messages,
                    model=self.model,
                )
                self.messages.append(resp.message)
                self.total_input_tokens += resp.input_tokens
                self.total_output_tokens += resp.output_tokens
                self.total_tokens += resp.total_tokens
                script: str = resp.text

                result: RunResult = run_python_script(script, tmpdir)
                if result.returncode == 0:
                    if verbose:
                        print(f"Message History:\n {self.messages}")
                    self.responses.append(resp)
                    return result.stdout

                # Feed back the failed script and stderr for a retry.
                self.messages.append(
                    LLMMessage(
                        role="user",
                        content=(
                            "Your script failed.\n"
                            f"STDERR:\n{result.stderr}\n"
                            "Fix and retry. Return only a Python script."
                        ),
                    )
                )
        if verbose:
            print(f"Agent failed to produce a working script. Message History:\n {self.messages}")
        raise RuntimeError("Agent failed to produce a working script.")
    
    def clear(self) -> None:
        self.messages: list[LLMMessage] = []
        self.total_input_tokens: int = 0
        self.total_output_tokens: int = 0
        self.total_tokens: int = 0



if __name__ == "__main__":
    provider: OpenAIProvider = OpenAIProvider()
    agent: Agent = Agent(provider=provider, model="gpt-5")
    output: str = agent.run("Write hello world", verbose=True)
    print(output)
