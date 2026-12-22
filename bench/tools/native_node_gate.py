#!/usr/bin/env python3
"""Compare identical deterministic JS workloads, requiring genuine native entry."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import tempfile
import time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("jx", type=Path)
    p.add_argument("sources", type=Path, nargs="+")
    p.add_argument("--tier", choices=("metal-only", "legacy-native-only"), default="metal-only")
    p.add_argument("--serial", action="store_true", help="Diagnostic: disable SPP for JX only")
    p.add_argument("--runs", type=int, default=7)
    p.add_argument("--timeout", type=float, default=15)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.runs < 1 or a.timeout <= 0:
        p.error("runs and timeout must be positive")
    jx = a.jx.resolve(strict=True)
    env = os.environ.copy()
    for key in ("JX_FORCE_VM", "JX_TRACE_TIER", "JX_SPP_OFF"):
        env.pop(key, None)
    native_env = dict(env)
    if a.serial:
        native_env["JX_SPP_OFF"] = "1"
    backend = "llvm21-metal" if a.tier == "metal-only" else "legacy-x86_64"
    result = {"binary_sha256": hashlib.sha256(jx.read_bytes()).hexdigest(),
              "node_version": subprocess.check_output(["node", "--version"], text=True).strip(),
              "tier": a.tier, "spp_off": a.serial, "runs": a.runs, "cases": []}
    def run(cmd, e):
        start = time.perf_counter()
        try:
            r = subprocess.run(cmd, env=e, capture_output=True, timeout=a.timeout)
            return {"rc": r.returncode, "out": r.stdout, "err": r.stderr,
                    "ms": (time.perf_counter() - start) * 1000}
        except subprocess.TimeoutExpired:
            return {"rc": 124, "out": b"", "err": b"timeout",
                    "ms": (time.perf_counter() - start) * 1000}
    with tempfile.TemporaryDirectory(prefix="jx-native-node-gate-") as tmp:
        shim = Path(tmp) / "print.cjs"
        shim.write_text("globalThis.print = console.log;\n")
        for source in a.sources:
            src = source.resolve(strict=True)
            cmds = {"node": (["node", "--require", str(shim), str(src)], env),
                    "jx": ([str(jx), "--tier=" + a.tier, str(src)], native_env)}
            row = {"source": str(src), "source_sha256": hashlib.sha256(src.read_bytes()).hexdigest()}
            ref = run(*cmds["node"])
            warm = run(*cmds["jx"])
            def good(engine, r):
                return r["rc"] == 0 and r["out"] == ref["out"] and bool(ref["out"].strip()) and (engine == "node" or
                    (b"JX-TIER: compiled" in r["err"] and ("JX-BACKEND: " + backend).encode() in r["err"]))
            valid = good("node", ref) and good("jx", warm)
            times = {"node": [], "jx": []}
            if valid:
                for i in range(a.runs):
                    for engine in (("node", "jx") if i % 2 == 0 else ("jx", "node")):
                        r = run(*cmds[engine]); valid &= good(engine, r)
                        times[engine].append(r["ms"])
                    if not valid:
                        break
            row.update({"match": bool(valid), "node_exit": ref["rc"], "jx_exit": warm["rc"],
                        "jx_diagnostic": warm["err"].decode(errors="replace")[-400:]})
            if valid:
                row.update({k + "_median_ms": round(statistics.median(v), 3) for k, v in times.items()})
                row["jx_over_node"] = round(row["jx_median_ms"] / row["node_median_ms"], 4)
            result["cases"].append(row)
            a.output.write_text(json.dumps(result, indent=2) + "\n")
            print(json.dumps(row), flush=True)
    return 0 if all(r["match"] for r in result["cases"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
