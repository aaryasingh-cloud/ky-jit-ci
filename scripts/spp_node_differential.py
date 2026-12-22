#!/usr/bin/env python3
"""Real-source JX SPP/UDDP safety gate against Node.js.

Run using the *same* JX binary twice: once with native opt-in disabled,
once with the independently checked native candidate. Independently
compare both executions to Node, and require proof-gated native entry
only for explicitly supported positive examples.
"""
import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
import tempfile
import time

CHECK = "var h=0;for(var i=0;i<a.length;i++){h=(h*31+a[i])|0;}print(h);"
# expected is the native entry contract: Scalar, Avx2, or None (VM fallback).
CASES = [
    ("stride3", "function f(a,n){for(let k=0;k<n;k++){a[3*k+1]=17;a[3*k+2]=23;}}"
     "var a=new Int32Array(90);f(a,30);", "Scalar"),
    ("halo_read", "function f(a,n){for(let k=0;k<n;k++){a[2*k+1]=a[2*k];}}"
     "var a=new Int32Array(64);a[0]=3;a[2]=8;a[62]=21;f(a,32);", "Scalar"),
    ("matrix_rowmajor", "function f(a,rows,cols){for(let y=0;y<rows;y++){"
     "for(let x=0;x<cols;x++){a[2*(y*cols+x)]=12;a[2*(y*cols+x)+1]=13;}}}"
     "var a=new Int32Array(64);f(a,4,8);", "Scalar"),
    ("avx2_pairs", "function f(a,n){for(let i=0;i<n;i++){a[2*i]=17;a[2*i+1]=23;}}"
     "var a=new Int32Array(4096);f(a,2048);", "Avx2"),
    ("negative_stride", "function f(a,n){for(let k=0;k<n;k++){a[49-3*k]=7;a[48-3*k]=8;}}"
     "var a=new Int32Array(64);f(a,16);", "Scalar"),
    ("dynamic_stride", "function f(a,n,s,o){for(let k=0;k<n;k++){a[s*k+o]=7;a[s*k+o+1]=9;}}"
     "var a=new Int32Array(128);f(a,10,3,1);", "Scalar"),
    ("overlap_raw_war", "function f(a,n){for(let k=0;k<n;k++){a[k]=a[k+1];a[k+1]=0;}}"
     "var a=new Int32Array(20);for(var j=0;j<20;j++)a[j]=j+1;f(a,16);", None),
    ("bounds_fail_closed", "function f(a,n){for(let k=0;k<n;k++){a[3*k+1]=17;a[3*k+2]=23;}}"
     "var a=new Int32Array(40);f(a,30);", None),
    ("zero_trip", "function f(a,n){for(let k=0;k<n;k++){a[3*k+1]=17;a[3*k+2]=23;}}"
     "var a=new Int32Array(90);f(a,0);", None),
    ("observable_effect", "var effects=0;function f(a,n){for(let k=0;k<n;k++){"
     "a[2*k]=11;effects++;a[2*k+1]=13;}}var a=new Int32Array(40);f(a,20);"
     "if(effects!==20)throw Error('effects');", None),
    ("exception_order", "var a=new Int32Array(40);"
     "function f(a,n){for(let k=0;k<n;k++){a[2*k]=11;"
     "if(k===5)throw Error('boom');a[2*k+1]=13;}}"
     "var caught=0;try{f(a,20);}catch(e){caught++;}"
     "if(caught!==1)throw Error('lost exception');", None),
    ("ordinary_array", "function f(a,n){for(let k=0;k<n;k++){a[2*k]=11;a[2*k+1]=13;}}"
     "var a=new Array(40).fill(0);f(a,20);", None),
    ("ambiguous_function_id", "function f(a,n){for(let k=0;k<n;k++){a[2*k]=11;a[2*k+1]=13;}}"
     "function g(a,n){for(let k=0;k<n;k++){a[2*k]=11;a[2*k+1]=13;}}"
     "var a=new Int32Array(40);f(a,20);", None),
]

def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def run(argv, env, timeout):
    begun = time.monotonic()
    result = subprocess.run(argv, env=env, capture_output=True, text=True, timeout=timeout)
    return {"returncode": result.returncode,
            "stdout": result.stdout.strip(), "stderr": result.stderr.strip(),
            "seconds": round(time.monotonic() - begun, 6)}

def native_markers(stderr):
    return [line for line in stderr.splitlines()
            if line.startswith("JX-SPP-P11 strategy=")]

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jx", required=True)
    p.add_argument("--checker", required=True)
    p.add_argument("--node", default="node")
    p.add_argument("--scratch", help="scratch SSD for frozen executable snapshots")
    p.add_argument("--report")
    p.add_argument("--timeout", type=float, default=90.0)
    args = p.parse_args()
    jx, checker = Path(args.jx).resolve(), Path(args.checker).resolve()
    if not jx.is_file() or not checker.is_file():
        p.error("JX and independent M0 checker binaries must both exist")
    ident = {"jx": str(jx), "jx_sha256": sha256_file(jx),
             "checker": str(checker),
             "checker_sha256": sha256_file(checker)}
    clean = os.environ.copy()
    for key in ("JX_SPP_NATIVE_AFFINE", "JX_SPP_NATIVE_FILL_PAIRS",
                "JX_M0_CHECKER_BIN", "JX_SPP_STRATEGY_TRACE"):
        clean.pop(key, None)
    records, failures = [], []
    with tempfile.TemporaryDirectory(prefix="jx-spp-node-", dir=args.scratch) as scratch:
        # Other agents may rebuild the shared JX path while tests are running.
        # Freeze BOTH executables so every verdict refers to one exact build.
        frozen_jx, frozen_checker = Path(scratch) / "jx", Path(scratch) / "m0-check"
        shutil.copy2(jx, frozen_jx)
        shutil.copy2(checker, frozen_checker)
        frozen_jx.chmod(0o700)
        frozen_checker.chmod(0o700)
        if (sha256_file(jx) != ident["jx_sha256"]
                or sha256_file(frozen_jx) != ident["jx_sha256"]
                or sha256_file(checker) != ident["checker_sha256"]
                or sha256_file(frozen_checker) != ident["checker_sha256"]):
            raise RuntimeError("executable changed during immutable snapshot acquisition")
        ident["frozen_executable_snapshot"] = True
        for name, code, expected in CASES:
            source = code + CHECK
            file = Path(scratch) / (name + ".js")
            file.write_text(source, encoding="utf-8")
            node = run([args.node, "-e", "globalThis.print=console.log;\n" + source],
                       clean, args.timeout)
            vm = run([str(frozen_jx), "--tier=vm-only", str(file)], clean, args.timeout)
            native_env = clean.copy()
            native_env.update(JX_SPP_NATIVE_AFFINE="1", JX_M0_CHECKER_BIN=str(frozen_checker),
                              JX_SPP_STRATEGY_TRACE="1")
            native = run([str(frozen_jx), str(file)], native_env, args.timeout)
            markers = native_markers(native["stderr"])
            expect_markers = [] if expected is None else [expected]
            actual = [s.split("strategy=", 1)[1].split()[0] for s in markers]
            ok = (node["returncode"] == vm["returncode"] == native["returncode"] == 0
                  and node["stdout"] == vm["stdout"] == native["stdout"]
                  and not native_markers(vm["stderr"])
                  and actual == expect_markers)
            records.append({"case": name, "expected_strategy": expected,
                            "actual_strategies": actual,
                            "node_output": node["stdout"],
                            "jx_vm_output": vm["stdout"],
                            "jx_native_output": native["stdout"],
                            "node_seconds": node["seconds"],
                            "vm_seconds": vm["seconds"],
                            "native_seconds": native["seconds"],
                            "pass": ok,
                            **({"stderr": native["stderr"][-500:]} if not ok else {})})
            print(("PASS" if ok else "FAIL") + " " + name +
                  " node=" + node["stdout"] + " native=" + str(actual), flush=True)
            if not ok:
                failures.append(name)
        # Invalid checker: the exact eligible source must execute in the VM
        # without any native marker, and still have Node-equivalent results.
        source = CASES[0][1] + CHECK
        path = Path(scratch) / "invalid_checker.js"
        path.write_text(source, encoding="utf-8")
        env = clean.copy()
        env.update(JX_SPP_NATIVE_AFFINE="1",
                   JX_M0_CHECKER_BIN=str(Path(scratch) / "does-not-exist"),
                   JX_SPP_STRATEGY_TRACE="1")
        denied = run([str(frozen_jx), str(path)], env, args.timeout)
        base = next(x for x in records if x["case"] == "stride3")
        ok = (denied["returncode"] == 0 and
              denied["stdout"] == base["node_output"] and
              not native_markers(denied["stderr"]))
        records.append({"case": "missing_checker", "pass": ok,
                        "actual_strategies": native_markers(denied["stderr"]),
                        "jx_vm_output": denied["stdout"]})
        print(("PASS" if ok else "FAIL") + " missing_checker", flush=True)
        if not ok:
            failures.append("missing_checker")
        if (sha256_file(frozen_jx) != ident["jx_sha256"]
                or sha256_file(frozen_checker) != ident["checker_sha256"]):
            raise RuntimeError("frozen executable changed during test execution")
    result = {"binary_identities": ident,
              "cases": len(records), "passed": len(records)-len(failures),
              "failures": failures, "results": records}
    if args.report:
        report = Path(args.report)
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("TOTAL %d/%d" % (result["passed"], result["cases"]), flush=True)
    return 1 if failures else 0

if __name__ == "__main__":
    sys.exit(main())
