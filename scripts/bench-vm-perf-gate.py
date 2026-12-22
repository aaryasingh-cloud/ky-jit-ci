#!/usr/bin/env python3
"""Paired strict JX-VM performance and correctness gate (Linux).

Run identical source, CPU affinity, tier, and counters on a frozen baseline,
a candidate release binary, and optionally Node. Never promote measurements
from a different executable, script, mode, or checksum. Outputs JSON.
For Test262 conformance use the separately frozen completion-witness assessor.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time

EVENTS = ("instructions", "cycles", "cache-misses", "branch-misses")
CHECKSUM = re.compile(r"\bBENCH\s+\S+\s+checksum=([^\r\n]+)")
GUEST_MS = re.compile(r"\bBENCH\s+\S+\s+time_ms=([^\r\n]+)")


def digest(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_counters(text: str) -> dict[str, int | None]:
    """Parse perf -x, output; unsupported counters remain explicitly null."""
    result: dict[str, int | None] = dict.fromkeys(EVENTS)
    for line in text.splitlines():
        fields = line.split(",")
        if len(fields) < 3:
            continue
        raw, event = fields[0].strip(), fields[2].strip().split(":")[0]
        if event in result:
            raw = raw.replace(" ", "")
            if raw.isdigit():
                result[event] = int(raw)
    return result


def median(rows: list[dict], key: str) -> float | None:
    nums = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
    return statistics.median(nums) if nums else None


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidate", type=pathlib.Path, required=True)
    p.add_argument("--baseline", type=pathlib.Path)
    p.add_argument("--script", type=pathlib.Path, required=True)
    p.add_argument("--node", action="store_true", help="also measure default Node and V8 JITless")
    p.add_argument("--tier", choices=["vm-only", "hybrid", "metal-only"], default="vm-only")
    p.add_argument("--cpu", type=int, default=10)
    p.add_argument("--repeat", type=int, default=5)
    p.add_argument("--timeout", type=float, default=120)
    p.add_argument("--expected-checksum", help="independently established expected result")
    p.add_argument("--max-regression-pct", type=float, help="gate candidate vs baseline by time/instructions/cache misses")
    p.add_argument("--output", type=pathlib.Path, help="write JSON evidence; use /mnt/kyvelix-builds for large campaigns")
    p.add_argument("--allow-unavailable-counters", action="store_true", help="report missing counters but do not fail")
    args = p.parse_args()

    if args.repeat < 1 or args.timeout <= 0 or args.cpu < 0:
        p.error("repeat, timeout and CPU must be positive")
    if args.expected_checksum is None and not args.node:
        p.error("supply --expected-checksum or --node for independent correctness checking")
    if args.max_regression_pct is not None and (args.baseline is None or args.max_regression_pct < 0):
        p.error("max-regression-pct requires baseline and a nonnegative percentage")
    if not args.script.is_file():
        p.error("script not found")
    if not shutil.which("perf") or not shutil.which("taskset") or not pathlib.Path("/usr/bin/time").exists():
        p.error("Linux perf, taskset and /usr/bin/time are required")

    bins: dict[str, tuple[pathlib.Path, list[str]]] = {
        "candidate": (args.candidate.resolve(), [f"--tier={args.tier}"])
    }
    if args.baseline is not None:
        bins = {"baseline": (args.baseline.resolve(), [f"--tier={args.tier}"]), **bins}
    if args.node:
        node = shutil.which("node")
        if not node:
            p.error("node is not installed")
        bins["node"] = (pathlib.Path(node).resolve(), [])
        bins["node-jitless"] = (pathlib.Path(node).resolve(), ["--jitless"])
    for name, (binary, _) in bins.items():
        if not binary.is_file() or not binary.stat().st_mode & 0o111:
            p.error(f"{name} is not an executable file: {binary}")

    result: dict = {
        "schema_version": 1,
        "script": str(args.script.resolve()),
        "script_sha256": digest(args.script),
        "tier": args.tier,
        "cpu": args.cpu,
        "repeat": args.repeat,
        "event_set": EVENTS,
        "expected_checksum": args.expected_checksum,
        "binaries": {name: {"path": str(binary), "sha256": digest(binary)}
                     for name, (binary, _) in bins.items()},
        "runs": [],
        "summaries": {},
        "errors": [],
    }
    reference_checksum = args.expected_checksum
    # Interleave identical workloads to reduce drift from changing CPU load.
    for trial in range(args.repeat):
        for name, (binary, flags) in bins.items():
            cmd = [str(binary), *flags, str(args.script.resolve())]
            with tempfile.TemporaryDirectory(prefix="jx-perf-") as folder:
                perf_file = pathlib.Path(folder) / "perf.csv"
                time_file = pathlib.Path(folder) / "resource.csv"
                wrapped = [
                    "/usr/bin/time", "-o", str(time_file), "-f", "%M,%U,%S",
                    "taskset", "-c", str(args.cpu),
                    "perf", "stat", "-x,", "-e", ",".join(EVENTS),
                    "-o", str(perf_file), "--", *cmd,
                ]
                start = time.perf_counter()
                proc = subprocess.Popen(wrapped, stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE, text=True,
                                        start_new_session=True)
                try:
                    stdout, stderr = proc.communicate(timeout=args.timeout)
                    timed_out = False
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    stdout, stderr = proc.communicate()
                    timed_out = True
                output = stdout + "\n" + stderr
                elapsed = round((time.perf_counter() - start) * 1000, 3)
                perf_text = perf_file.read_text() if perf_file.exists() else ""
                usage = time_file.read_text().strip() if time_file.exists() else ""
                fields = usage.splitlines()[-1].split(",") if usage else []
                rss_kib = int(fields[0]) if fields and fields[0].isdigit() else None
            match = CHECKSUM.search(output)
            checksum = match.group(1).strip() if match else None
            # A few existing canonical native fixtures print only a numeric result.
            # Admit that format only with an explicit independently known checksum.
            if checksum is None and args.expected_checksum is not None:
                lines = [line.strip() for line in output.splitlines()]
                if args.expected_checksum in lines:
                    checksum = args.expected_checksum
            match = GUEST_MS.search(output)
            try:
                guest_ms = float(match.group(1).strip()) if match else None
            except ValueError:
                guest_ms = None
            counters = parse_counters(perf_text)
            is_jx = name in ("baseline", "candidate")
            tier_ok = (not is_jx or (args.tier == "vm-only" and
                                     "JX-TIER-ENTER: vm" in output and
                                     "JX-TIER: vm" in output) or
                       (args.tier == "metal-only" and
                        "JX-TIER-ENTER: compiled" in output and
                        "JX-TIER: compiled" in output) or
                       (args.tier == "hybrid" and
                        "JX-TIER:" in output and "JX-TIER-ENTER:" in output))
            if reference_checksum is None and checksum is not None:
                reference_checksum = checksum
            matched = checksum is not None and checksum == reference_checksum
            row = {
                "engine": name, "trial": trial, "exit_code": proc.returncode,
                "timed_out": timed_out, "checksum": checksum, "checksum_ok": matched,
                "tier_witness_ok": tier_ok, "guest_ms": guest_ms,
                "wall_ms": elapsed, "peak_rss_kib": rss_kib, **counters,
            }
            result["runs"].append(row)
            if timed_out or proc.returncode != 0 or not matched or not tier_ok:
                result["errors"].append(f"run {trial} {name}: execution/checksum/tier failure")
            if not args.allow_unavailable_counters and any(counters[k] is None for k in EVENTS):
                result["errors"].append(f"run {trial} {name}: perf counter unavailable")
            print(json.dumps(row), flush=True)

    result["resolved_checksum"] = reference_checksum
    keys = ("guest_ms", "wall_ms", "peak_rss_kib", *EVENTS)
    for name in bins:
        rows = [r for r in result["runs"] if r["engine"] == name]
        result["summaries"][name] = {key: median(rows, key) for key in keys}
    if args.max_regression_pct is not None:
        control = result["summaries"]["baseline"]
        candidate = result["summaries"]["candidate"]
        for metric in ("wall_ms", "instructions", "cache-misses"):
            old, new = control[metric], candidate[metric]
            if old is None or new is None or old == 0:
                result["errors"].append(f"cannot gate {metric}: missing baseline/candidate")
            elif new > old * (1.0 + args.max_regression_pct / 100):
                result["errors"].append(f"{metric} regressed {100 * (new / old - 1):.2f}%")
    result["ok"] = not result["errors"]
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    print("JX_PERF_GATE " + json.dumps({"ok": result["ok"],
                                     "summaries": result["summaries"],
                                     "errors": result["errors"]}), flush=True)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
