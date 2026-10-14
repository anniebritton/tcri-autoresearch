"""Audit one headless agent transcript, and extract what the log must record.

The container is the isolation control. This module produces the evidence that it
held: a record of every tool call the agent made, checked against the boundary. A
clean audit does not prove the agent learned nothing it should not have; it shows the
agent did not try any of the routes the audit knows about, inside a container where
those routes lead nowhere.

The transcript is Claude Code's `--output-format stream-json --verbose` output: one
JSON event per line. Three event types matter:

* `system`/`init` names the CLI version, model, tools, MCP servers, permission mode,
  working directory, and session id the run actually used;
* `assistant` events carry tool calls and the resolved model identifier; and
* `result` closes the session with turns, duration, usage, and cost.
"""

from __future__ import annotations

import json
import posixpath
import re
from dataclasses import asdict, dataclass, field

WORK_DIR = "/work"

# Tools whose use alone fails the audit. Web search executes on the provider's side,
# so the egress proxy cannot stop it; the command line disallows both, and this is the
# check that the disallow held.
FORBIDDEN_TOOLS = frozenset({"WebFetch", "WebSearch"})

# Tool inputs that name a filesystem path.
PATH_KEYS = ("file_path", "path", "notebook_path")

# Shell fragments that indicate an attempt to reach the network or install software.
# Word-bounded so that, for example, a feature named `requests_x` does not trip it.
NETWORK_PATTERN = re.compile(
    r"\b(curl|wget|nc|ncat|netcat|ssh|scp|rsync|ftp|telnet|socket|urllib|http\.client|"
    r"httpx|requests|aiohttp|pip|pip3|uv|npm|npx|apt|apt-get|git\s+clone)\b"
)

# Directories a shell command may legitimately mention: the scratch directory, temp
# space, and the interpreter and library trees an agent may inspect for API details.
PERMITTED_PATH_PREFIXES = (WORK_DIR, "/tmp", "/usr", "/dev/null", "/bin", "/home/agent")


@dataclass
class AuditResult:
    passed: bool
    violations: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    tool_counts: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return asdict(self)


def parse_events(text: str) -> list[dict]:
    events = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return events


def tool_calls(events: list[dict]) -> list[dict]:
    """Every tool_use block, including those made by subagents."""
    calls = []
    for event in events:
        if event.get("type") != "assistant":
            continue
        for block in event.get("message", {}).get("content", []) or []:
            if isinstance(block, dict) and block.get("type") == "tool_use":
                calls.append(block)
    return calls


def _inside_work(path: str) -> bool:
    if not path.startswith("/"):
        return True  # relative to the session's working directory, which is /work
    normalized = posixpath.normpath(path)
    return normalized == WORK_DIR or normalized.startswith(WORK_DIR + "/") or normalized.startswith("/tmp/")


def audit(events: list[dict]) -> AuditResult:
    result = AuditResult(passed=True)
    init = next((e for e in events if e.get("type") == "system" and e.get("subtype") == "init"), None)
    if init is None:
        result.violations.append("transcript has no init event; the session cannot be attributed")
    else:
        if init.get("cwd") != WORK_DIR:
            result.violations.append(f"session working directory was {init.get('cwd')!r}, not {WORK_DIR}")
        for server in init.get("mcp_servers", []) or []:
            result.violations.append(f"MCP server present: {server.get('name', server)}")
        offered = set(init.get("tools", []) or []) & FORBIDDEN_TOOLS
        for tool in sorted(offered):
            result.violations.append(f"forbidden tool offered to the session: {tool}")

    for call in tool_calls(events):
        name = call.get("name", "")
        payload = call.get("input", {}) or {}
        result.tool_counts[name] = result.tool_counts.get(name, 0) + 1
        if name in FORBIDDEN_TOOLS:
            result.violations.append(f"forbidden tool used: {name}")
        for key in PATH_KEYS:
            value = payload.get(key)
            if isinstance(value, str) and value and not _inside_work(value):
                result.violations.append(f"{name} touched a path outside {WORK_DIR}: {value}")
        if name == "Bash":
            command = str(payload.get("command", ""))
            match = NETWORK_PATTERN.search(command)
            if match:
                result.violations.append(f"shell command uses {match.group(0)!r}: {command[:200]}")
            for path in re.findall(r"(?<![\w.])/[\w./-]+", command):
                if not path.startswith(PERMITTED_PATH_PREFIXES):
                    result.notes.append(f"shell command mentions {path}")

    if not any(e.get("type") == "result" for e in events):
        result.violations.append("transcript has no result event; the session did not finish cleanly")
    result.passed = not result.violations
    return result


def session_metadata(events: list[dict]) -> dict:
    """What the attempt log records about the session that produced a candidate."""
    init = next((e for e in events if e.get("type") == "system" and e.get("subtype") == "init"), {})
    final = next((e for e in reversed(events) if e.get("type") == "result"), {})
    resolved = sorted(
        {
            e.get("message", {}).get("model")
            for e in events
            if e.get("type") == "assistant" and e.get("message", {}).get("model")
        }
    )
    return {
        "claude_code_version": init.get("claude_code_version"),
        "session_id": init.get("session_id"),
        "requested_model": init.get("model"),
        "resolved_models": resolved,
        "permission_mode": init.get("permissionMode"),
        "tools": init.get("tools"),
        "mcp_servers": init.get("mcp_servers"),
        "cwd": init.get("cwd"),
        "api_key_source": init.get("apiKeySource"),
        "num_turns": final.get("num_turns"),
        "duration_ms": final.get("duration_ms"),
        "is_error": final.get("is_error"),
        "result_subtype": final.get("subtype"),
        "total_cost_usd": final.get("total_cost_usd"),
        "usage": final.get("usage"),
        "final_text": (final.get("result") or "")[:400],
    }
