from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from llm_layer import LLMMessage, LLMProvider, OpenAIProvider, LLMResponse


@dataclass
class RunResult:
    stdout: str
    stderr: str
    returncode: int


ToolFunction = Callable[..., Any]


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    function: ToolFunction
    example: str


SYSTEM_PROMPT: str = (
    "You are an agent that writes Python scripts to solve the user request. "
    "You run inside /work, which is persistent across requests. "
    "Reuse and edit existing files when prompted. "
    "You must return ONLY a Python script, no explanations, no Markdown. "
    "The script should print its final output to stdout. "
    "Keep scripts short and safe."
)


TEXT_FILE_SUFFIXES: frozenset[str] = frozenset(
    {".py", ".txt", ".md", ".json", ".toml", ".yaml", ".yml", ".ini", ".csv"}
)


def format_tools_message(tools: Sequence[Tool]) -> str:
    if not tools:
        return "No tools are available."
    rendered_tools: list[str] = [
        (
            f"Tool: {tool.name}\n"
            f"Description: {tool.description}\n"
            f"Function: {tool.function.__name__}\n"
            f"Example: {tool.example}"
        )
        for tool in tools
    ]
    rendered_tools_text: str = "\n\n".join(rendered_tools)
    return f"Available tools:\n\n{rendered_tools_text}"


def _truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    kept: int = max(max_chars - 15, 0)
    return f"{text[:kept]}\n...[truncated]"


def _read_text_preview(path: Path, max_chars: int) -> str:
    if path.suffix.lower() not in TEXT_FILE_SUFFIXES:
        return "<skipped: non-text file>"
    try:
        text: str = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return "<skipped: binary content>"
    except OSError as err:
        return f"<skipped: read error: {err}>"
    return _truncate(text, max_chars)


def render_workspace_context(
    workspace_dir: str,
    *,
    max_files: int = 40,
    max_preview_files: int = 6,
    max_preview_chars: int = 1400,
) -> str:
    workspace_path: Path = Path(workspace_dir)
    if not workspace_path.exists():
        return "Workspace does not exist yet."

    file_paths: list[Path] = sorted(path for path in workspace_path.rglob("*") if path.is_file())
    visible_files: list[Path] = file_paths[:max_files]
    omitted_count: int = max(len(file_paths) - len(visible_files), 0)
    header_lines: list[str] = (
        ["Workspace is empty."]
        if not visible_files
        else [
            f"- {path.relative_to(workspace_path).as_posix()} ({path.stat().st_size} bytes)"
            for path in visible_files
        ]
    )
    file_list: str = "\n".join(header_lines)
    omitted_line: str = (
        ""
        if omitted_count == 0
        else f"\n...and {omitted_count} more files not shown."
    )
    preview_targets: list[Path] = [
        path for path in visible_files if path.suffix.lower() in TEXT_FILE_SUFFIXES
    ][:max_preview_files]
    previews: str = "\n\n".join(
        [
            (
                f"# {path.relative_to(workspace_path).as_posix()}\n"
                f"{_read_text_preview(path, max_preview_chars)}"
            )
            for path in preview_targets
        ]
    )
    previews_section: str = (
        ""
        if not previews
        else f"\n\nText file previews:\n{previews}"
    )
    return (
        f"Workspace directory: {workspace_path}\n"
        f"Files:\n{file_list}{omitted_line}{previews_section}"
    )


def run_python_script(
    script_text: str,
    workdir: str,
    *,
    script_filename: str = "agent_script.py",
    timeout_seconds: int = 30,
) -> RunResult:
    workspace_path: Path = Path(workdir)
    workspace_path.mkdir(parents=True, exist_ok=True)
    script_path: Path = workspace_path / script_filename
    script_path.write_text(script_text, encoding="utf-8")
    script_container_path: str = f"/work/{script_filename}"

    repo_root: str = str(Path(__file__).resolve().parent.parent)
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
        f"{workspace_path}:/work:rw",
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
        script_container_path,
    ]
    proc: subprocess.CompletedProcess[str] = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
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
        workspace_dir: str | None = None,
        script_filename: str = "agent_script.py",
        tools: Sequence[Tool] | None = None,
    ) -> None:
        self.provider: LLMProvider = provider
        self.model: str = model
        self.max_iters: int = max_iters
        self.system_prompt: str = system_prompt
        self.tools: list[Tool] = list(tools) if tools is not None else []
        default_workspace: Path = Path(__file__).resolve().parent.parent / "agent_workspace"
        selected_workspace: Path = (
            Path(workspace_dir).expanduser().resolve()
            if workspace_dir is not None
            else default_workspace.resolve()
        )
        selected_workspace.mkdir(parents=True, exist_ok=True)
        self.workspace_dir: str = str(selected_workspace)
        self.script_filename: str = script_filename
        self.messages: list[LLMMessage] = [
            LLMMessage(role="system", content=self.system_prompt)
        ]
        self.total_input_tokens: int = 0
        self.total_output_tokens: int = 0
        self.total_tokens: int = 0
        self.responses: list[LLMResponse] = []

    def _build_user_message(self, user_request: str) -> LLMMessage:
        tools_context: str = self.get_tools_message()
        workspace_context: str = render_workspace_context(self.workspace_dir)
        content: str = (
            f"{user_request}\n\n"
            "Tooling:\n"
            f"{tools_context}\n\n"
            "Current persistent workspace state:\n"
            f"{workspace_context}"
        )
        return LLMMessage(role="user", content=content)

    def _build_retry_message(self, result: RunResult) -> LLMMessage:
        tools_context: str = self.get_tools_message()
        workspace_context: str = render_workspace_context(self.workspace_dir)
        stderr_text: str = _truncate(result.stderr or "(empty)", 5000)
        stdout_text: str = _truncate(result.stdout or "(empty)", 5000)
        content: str = (
            "Your script failed.\n"
            f"Return code: {result.returncode}\n"
            f"STDOUT:\n{stdout_text}\n"
            f"STDERR:\n{stderr_text}\n\n"
            "Tooling:\n"
            f"{tools_context}\n\n"
            "Current persistent workspace state:\n"
            f"{workspace_context}\n\n"
            "Fix and retry. Keep and edit existing files when needed. "
            "Return only a Python script."
        )
        return LLMMessage(role="user", content=content)

    def run(self, user_request: str, verbose: bool = False) -> str:
        self.messages = [*self.messages, self._build_user_message(user_request)]
        for _ in range(self.max_iters):
            resp: LLMResponse = self.provider.complete(
                self.messages,
                model=self.model,
            )
            self.messages = [*self.messages, resp.message]
            self.total_input_tokens += resp.input_tokens
            self.total_output_tokens += resp.output_tokens
            self.total_tokens += resp.total_tokens
            script: str = resp.text

            result: RunResult = run_python_script(
                script,
                self.workspace_dir,
                script_filename=self.script_filename,
            )
            if result.returncode == 0:
                if verbose:
                    print(f"Message History:\n {self.messages}")
                self.responses = [*self.responses, resp]
                return result.stdout
            self.messages = [*self.messages, self._build_retry_message(result)]
        if verbose:
            print(f"Agent failed to produce a working script. Message History:\n {self.messages}")
        raise RuntimeError("Agent failed to produce a working script.")
    
    def clear(self, *, clear_workspace: bool = False) -> None:
        if clear_workspace:
            shutil.rmtree(self.workspace_dir, ignore_errors=True)
            Path(self.workspace_dir).mkdir(parents=True, exist_ok=True)
        self.messages = [LLMMessage(role="system", content=self.system_prompt)]
        self.total_input_tokens: int = 0
        self.total_output_tokens: int = 0
        self.total_tokens: int = 0
        self.responses = []

    def get_tools_message(self) -> str:
        return format_tools_message(self.tools)



if __name__ == "__main__":
    provider: OpenAIProvider = OpenAIProvider()
    agent: Agent = Agent(provider=provider, model="gpt-5")
    output: str = agent.run("Edit the file agent_script.py to ADD I love you to the print statement", verbose=True)
    print(output)
