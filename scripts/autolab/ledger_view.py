#!/usr/bin/env python3
"""One line per interesting ledger record (stdin JSONL -> stdout); used by `run_lab.sh autonomous`."""
import json
import sys

SHOW = {"session_start", "session_resume", "stage_start", "stage_end", "paused_safety", "safety_cleared",
        "safety_locked", "step_repeat", "decision", "plan", "tool_end", "odom_reset", "resume_refused",
        "session_end", "preflight_check", "bringup_health", "viewpoint_unreachable", "stage_error", "segment"}


def line(e: dict) -> str | None:
    k = e.get("kind")
    if k not in SHOW:
        return None
    t = e.get("t", "")[11:19]
    st = f"s{e['stage']} " if "stage" in e else ""
    if k == "stage_end":
        return f"{t} {st}{e['name']}: {e['status'].upper()}  {e.get('reason') or ''}"
    if k == "preflight_check":
        return f"{t} preflight {e['result']:<7} {e['check']}: {e['detail']}"
    if k == "segment":
        return None if e.get("ok") else f"{t} {st}segment {e.get('segment')} invalid: {'; '.join(e.get('reasons', []))}"
    if k == "plan":
        vs = e.get("viewpoints", [])
        return f"{t} {st}planned {len(vs)} viewpoints round {e.get('round')} weak_axes={e.get('weak_axes')}: " + \
            " ".join(f"{v['id']}:{v['split']}" for v in vs)
    if k == "session_end":
        return f"{t} SESSION END: " + ", ".join(f"{n}:{v['status']}" for n, v in e.get("stages", {}).items())
    if k == "stage_error":
        return f"{t} {st}ERROR {e.get('traceback', '').strip().splitlines()[-1:]}"
    rest = {x: y for x, y in e.items() if x not in ("seq", "t", "kind", "stage", "config")}
    return f"{t} {st}{k} {json.dumps(rest)[:200]}"


for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    try:
        out = line(json.loads(raw))
    except (ValueError, KeyError):
        out = raw[:200]
    if out:
        print(out, flush=True)
