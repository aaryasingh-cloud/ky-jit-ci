#!/usr/bin/env python3
"""Frozen-binary, tier-separated end-to-end library benchmark (Linux)."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import statistics
import subprocess
import tempfile
import time

TIERS = ("metal-only", "legacy-native-only", "vm-only", "hybrid")
ALL_TIERS = (*TIERS, "reference-only")
BACKENDS = {"metal-only": "llvm21-metal", "legacy-native-only": "legacy-x86_64"}

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def run(command, env, timeout, scratch):
    metrics = scratch / "time.txt"
    metrics.unlink(missing_ok=True)
    start = time.monotonic()
    p = subprocess.Popen(["/usr/bin/time", "-f", "%M", "-o", str(metrics), *command],
                         env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         start_new_session=True)
    try:
        out, err = p.communicate(timeout=timeout)
        rc = p.returncode
    except subprocess.TimeoutExpired:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        out, err = p.communicate()
        rc = 124
    elapsed = (time.monotonic() - start) * 1000
    rss = metrics.read_text().strip().splitlines()[-1] if metrics.exists() and metrics.stat().st_size else ""
    stderr = err.decode(errors="replace")
    tags = re.findall(r"^JX-TIER: (\S+)\s*$", stderr, re.M)
    enters = re.findall(r"^JX-TIER-ENTER: (\S+)\s*$", stderr, re.M)
    backends = re.findall(r"^JX-BACKEND: (\S+)\s*$", stderr, re.M)
    return dict(rc=rc, stdout=out, stderr=stderr[-1200:], elapsed_ms=elapsed,
                rss_kib=int(rss) if rss.isdecimal() else None,
                tags=tags, enters=enters, backends=backends)

def classify(tier, r, oracle):
    if r["rc"] == 124:
        return "timeout"
    if r["rc"] != 0:
        return "execution_error" if r["enters"] else "declined_or_compile_error"
    if not oracle["stdout"].strip() or oracle["rc"] != 0:
        return "invalid_oracle"
    if r["stdout"] != oracle["stdout"]:
        return "output_mismatch"
    if tier in BACKENDS:
        valid = (r["tags"] == ["compiled"] and r["enters"] == ["compiled"]
                 and r["backends"] == [BACKENDS[tier]])
    elif tier == "reference-only":
        valid = r["tags"] == ["interpreter"] and r["enters"] == ["interpreter"] and not r["backends"]
    elif tier == "vm-only":
        valid = r["tags"] == ["vm"] and r["enters"] == ["vm"] and not r["backends"]
    else:
        valid = ((r["tags"] == ["vm"] and r["enters"] == ["vm"] and not r["backends"])
                 or (r["tags"] == ["compiled"] and r["enters"] == ["compiled"]
                     and r["backends"] in ([BACKENDS["metal-only"]], [BACKENDS["legacy-native-only"]])))
    return "pass" if valid else "tier_unverified"

def assertions_ok(out):
    if re.search(rb"^LIBRESULT:.*:(FAIL|THROW):", out, re.M):
        return False
    for line in out.splitlines():
        if line.startswith(b"LIBSUMMARY:"):
            m = re.fullmatch(rb"LIBSUMMARY:[^:]+:(\d+):(\d+):\[\]", line)
            if not m or int(m[1]) != int(m[2]) or int(m[2]) == 0:
                return False
    return True

def summary(samples):
    return dict(median_ms=round(statistics.median(s["elapsed_ms"] for s in samples), 3),
                peak_rss_kib=max((s["rss_kib"] or 0 for s in samples), default=0) or None)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("jx", type=Path)
    p.add_argument("sources", type=Path, nargs="+")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--runs", type=int, default=7)
    p.add_argument("--timeout", type=float, default=5)
    p.add_argument("--tiers", nargs="+", choices=ALL_TIERS, default=list(TIERS))
    a = p.parse_args()
    if a.runs < 1 or a.timeout <= 0:
        p.error("positive runs and timeout required")
    env = {k:v for k,v in os.environ.items() if not k.startswith("JX_")}
    report = {"runs": a.runs, "timeout_s": a.timeout, "node_version": subprocess.check_output(
        ["node", "--version"], text=True).strip(), "cases": []}
    with tempfile.TemporaryDirectory(prefix="jx-prod-matrix-") as td:
        scratch = Path(td)
        frozen = scratch / "jx"
        shutil.copy2(a.jx.resolve(strict=True), frozen)
        report["binary_sha256"] = sha(frozen)
        shim = scratch / "print.cjs"
        shim.write_text("globalThis.print = console.log;\n")
        for path in a.sources:
            src = path.resolve(strict=True)
            row = {"source": str(src), "sha256": sha(src), "tiers": {}}
            ref_cmd = ["node", "--require", str(shim), str(src)]
            ref = run(ref_cmd, env, a.timeout, scratch)
            row["node"] = dict(rc=ref["rc"], output_sha256=hashlib.sha256(ref["stdout"]).hexdigest(),
                               **summary([ref]))
            for tier in a.tiers:
                samples = []
                refs = []
                cmd = [str(frozen), "--tier="+tier, str(src)]
                for i in range(a.runs):
                    # Alternate execution order to reduce load-drift bias.
                    if i % 2:
                        r = run(cmd, env, a.timeout, scratch)
                        oracle = run(ref_cmd, env, a.timeout, scratch)
                    else:
                        oracle = ref if i == 0 else run(ref_cmd, env, a.timeout, scratch)
                        r = run(cmd, env, a.timeout, scratch)
                    status = classify(tier, r, oracle)
                    if oracle["rc"] != 0 or oracle["stdout"] != ref["stdout"]:
                        status = "invalid_oracle"
                    # Matching FAIL/THROW library assertions is not a pass.
                    if not assertions_ok(oracle["stdout"]):
                        status = "invalid_oracle"
                    samples.append(r)
                    refs.append(oracle)
                    if status != "pass":
                        break
                entry = dict(status=status, rc=r["rc"], backend=r["backends"],
                             entered=r["enters"], completed=r["tags"], diagnostic=r["stderr"],
                             samples=len(samples), **summary(samples))
                if status == "pass":
                    entry["node_median_ms"] = summary(refs)["median_ms"]
                    entry["jx_over_node"] = round(entry["median_ms"]/entry["node_median_ms"], 3)
                row["tiers"][tier] = entry
            report["cases"].append(row)
            a.output.write_text(json.dumps(report, indent=2)+"\n")
            print(src.name, {k:(v["status"], v.get("jx_over_node")) for k,v in row["tiers"].items()}, flush=True)
    return int(any(v["status"]!="pass" for row in report["cases"] for v in row["tiers"].values()))

if __name__ == "__main__":
    raise SystemExit(main())
