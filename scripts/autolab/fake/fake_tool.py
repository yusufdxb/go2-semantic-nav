#!/usr/bin/env python3
"""Fake calibrate.py / latency_split.py with scripted exit codes (FAKE_TOOL_SCRIPT JSON).

  fake_tool.py calibrate --session DIR --intrinsics Y    pops script["calibrate"] -> exit code
  fake_tool.py latency --session DIR                     pops script["latency"]   -> exit code

Like the real tools it reads split.json itself. The calibrate fake records exactly which segments it
fitted on (fit viewpoints' static + all moving segments) and which it scored (heldout static), and
exits 99 if a heldout viewpoint would enter the fit, so a runner bug cannot hide.
"""
import argparse
import json
import os
import sys


def pop(script_path, key, default):
    with open(script_path) as f:
        s = json.load(f)
    seq = s.get(key, [])
    v = seq.pop(0) if seq else default
    s[key] = seq
    with open(script_path, "w") as f:
        json.dump(s, f)
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tool", choices=["calibrate", "latency"])
    ap.add_argument("--session", required=True)
    ap.add_argument("--intrinsics", default="")
    ap.add_argument("--segments", nargs="+", default=None)
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args()
    sp = json.load(open(os.path.join(a.session, "split.json")))
    script = os.environ["FAKE_TOOL_SCRIPT"]
    out = os.path.join(a.session, "results", a.tool)
    os.makedirs(out, exist_ok=True)
    if a.tool == "calibrate":
        rc = pop(script, "calibrate", 0)
        weak = pop(script, "weak_axes", ["z", "pitch"])
        vps = [v for v in sp["viewpoints"] if v.get("valid")]
        fit = [v["static_segment"] for v in vps if v["split"] == "fit"] + \
              [v["moving_segment"] for v in sp["viewpoints"] if os.path.isdir(os.path.join(a.session, "capture", v["moving_segment"]))]
        held = [v["static_segment"] for v in vps if v["split"] == "heldout"]
        if set(fit) & set(held):
            return 99
        rep = {"verdict": {0: "PASS", 2: "FAIL", 4: "INSUFFICIENT"}[rc], "weak_axes": weak if rc == 4 else [],
               "fit_segments": fit, "heldout_segments": held, "H1": {"pass": rc == 0}, "H2": {"pass": rc == 0},
               "H3": {"pass": rc == 0}}
        with open(os.path.join(out, "report.json"), "w") as f:
            json.dump(rep, f)
        with open(os.path.join(out, "invocations.jsonl"), "a") as f:
            f.write(json.dumps({"fit": fit, "heldout": held}) + "\n")
        return rc
    rc = pop(script, "latency", 0)
    gates = pop(script, "latency_gates", {"L1": {"pass": rc == 0}, "L2": {"pass": rc == 0}})
    lat = sp["latency"]
    seq = [s for s in lat["sequences"] if s["seq"] == lat["active_sequence"]][0]
    rep = {"verdict": "PASS" if rc == 0 else "FAIL", "gates": gates,
           "fit_turns": [t["segment"] for t in seq["turns"] if t["split"] == "fit"],
           "heldout_turns": [t["segment"] for t in seq["turns"] if t["split"] == "heldout"],
           "fit_lag_ms": 41.0, "heldout_lag_ms": 44.0}
    segs = a.segments or [t["segment"] for t in seq["turns"]]
    if a.segments and sorted(a.segments) != sorted(t["segment"] for t in seq["turns"]):
        return 97          # the runner must pass exactly the active sequence's turns
    for sg in segs:
        if not os.path.isdir(os.path.join(a.session, "capture", sg)):
            return 98
    with open(os.path.join(out, "report.json"), "w") as f:
        json.dump(rep, f)
    return rc


if __name__ == "__main__":
    sys.exit(main())
