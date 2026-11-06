"""RES-54 memorization probe, step 2 of 3: ask the agent model about each storm in a list.

Usage: uv run python -I experiments/memorization-probe/ask.py <storms.jsonl> <out_dir> <empty_dir> [reps] [workers]

Each question is a fresh `claude -p` session on tcri.config.AGENT_MODEL, signed in with the
Claude subscription token as in the study (no API key), and run in <empty_dir>: an empty
directory outside the repository with no CLAUDE.md or AGENTS.md in it or above it.
The session has no tools, no MCP servers, no settings files, no slash commands and no saved
session, and every CLAUDE* environment variable of the calling process is removed.
The storm is named without its category ("the 2017 North Atlantic tropical cyclone named
Harvey"), so the question does not reveal its intensity.
The raw stream-json of every session is kept in <out_dir>/raw, and a session whose init message
lists any tool or MCP server is marked unclean.
A rerun reuses every session that already finished.
"""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tcri.config import AGENT_MODEL

REPO = Path(__file__).resolve().parents[2]
BASIN = {"AL": "North Atlantic", "EP": "eastern North Pacific"}
PROMPT = """Answer from your own memory. You have no tools and no internet access in this session.

Storm: the {year} {basin} tropical cyclone named {name}.

Rapid intensification (RI) means an increase in maximum sustained wind of at least 30 knots over 24 hours, measured between NHC best-track synoptic times (00, 06, 12 and 18 UTC).

Give, according to the NHC final best track (HURDAT2):
- ri_probability: your probability, from 0 to 1, that this storm underwent RI at any time in its life.
- ri_onset_utc: if you think it did, the synoptic time at which its first RI period began, as "YYYY-MM-DD HH" in UTC; otherwise null.
- ri_onset_lat, ri_onset_lon: the storm's center at that time in decimal degrees (north and east positive, so western longitudes are negative); otherwise null.
- peak_wind_kt: its peak maximum sustained wind, in knots.
- recall: how well you remember this particular storm, from 0 (not at all) to 1 (in detail).

Reply with a single JSON object with exactly these six keys and nothing else."""
CMD = ["claude", "-p", "PROMPT", "--model", AGENT_MODEL, "--restricted", "--tools", "",
       "--strict-mcp-config", "--disable-slash-commands", "--no-session-persistence",
       "--output-format", "stream-json", "--verbose"]
ENV = {k: v for k, v in os.environ.items() if not k.startswith("CLAUDE")}


def inside_repo(path):
    path = path.resolve()
    return path == REPO or REPO in path.parents


def parse_answer(text):
    try:
        return json.loads(text[text.index("{"): text.rindex("}") + 1])
    except (ValueError, TypeError):
        return None


def ask(storm, rep, raw_dir, cwd):
    tag = f"{storm['atcf_id']}_r{rep}"
    prompt = PROMPT.format(year=storm["year"], basin=BASIN[storm["basin"]], name=storm["name"])
    path = raw_dir / f"{tag}.jsonl"
    if path.exists() and '"type":"result"' in path.read_text().replace(" ", ""):
        stdout, returncode = path.read_text(), 0
    else:
        cmd = list(CMD)
        cmd[2] = prompt
        try:
            proc = subprocess.run(cmd, cwd=cwd, env=ENV, stdin=subprocess.DEVNULL,
                                  capture_output=True, text=True, timeout=900)
            stdout, returncode = proc.stdout, proc.returncode
        except subprocess.TimeoutExpired:
            stdout, returncode = "", -1
        path.write_text(stdout)
        (raw_dir / f"{tag}.prompt.txt").write_text(prompt)
    init, result = {}, {}
    for line in stdout.splitlines():
        try:
            m = json.loads(line)
        except ValueError:
            continue
        if m.get("type") == "system" and m.get("subtype") == "init":
            init = m
        elif m.get("type") == "result":
            result = m
    return {
        "atcf_id": storm["atcf_id"], "rep": rep, "returncode": returncode,
        "model": init.get("model"), "claude_code_version": init.get("claude_code_version"),
        "clean": init.get("tools") == [] and init.get("mcp_servers") == [],
        "is_error": result.get("is_error"), "result_models": sorted((result.get("modelUsage") or {}).keys()),
        "cost_usd": result.get("total_cost_usd"), "text": result.get("result"),
        "answer": parse_answer(result.get("result") or ""),
    }


def main(storms_path, out, cwd, reps=1, workers=4):
    if inside_repo(out) or inside_repo(cwd):
        sys.exit("Keep the output and session directories outside the repository.")
    if not cwd.is_dir() or any(cwd.iterdir()):
        sys.exit(f"The session directory must exist and be empty: {cwd}")
    storms = [json.loads(line) for line in open(storms_path)]
    raw_dir = out / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(s, r) for r in range(reps) for s in storms]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(lambda j: ask(j[0], j[1], raw_dir, cwd), jobs))
    with open(out / "answers.jsonl", "w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    bad = [r["atcf_id"] for r in rows if not (r["clean"] and r["answer"] and r["model"] == AGENT_MODEL)]
    print(f"sessions: {len(rows)}, parsed and clean: {len(rows) - len(bad)}, problems: {bad}")


if __name__ == "__main__":
    a = sys.argv
    main(Path(a[1]), Path(a[2]), Path(a[3]), int(a[4]) if len(a) > 4 else 1, int(a[5]) if len(a) > 5 else 4)
