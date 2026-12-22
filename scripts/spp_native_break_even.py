#!/usr/bin/env python3
"""Compare whole-process proof-gated JX native entry with the same binary's VM.

This is an end-to-end *candidate* measurement, NOT a release performance
certificate: first-call external checker and process startup are included,
and no assertion is made about isolated LLVM compilation time.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import tempfile
import time

SOURCE = (
    "function stripe(a,n){for(let k=0;k<n;k++){a[2*k]=17;a[2*k+1]=23;}}"
    "var a=new Int32Array(N*2);for(var j=0;j<R;j++)stripe(a,N);"
    "var h=0;for(var i=0;i<a.length;i++)h=(h*31+a[i])|0;print(h);"
)

def sha256_file(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1048576),b""):
            digest.update(block)
    return digest.hexdigest()

def run(argv, env, seconds):
    t=time.monotonic()
    output=subprocess.run(argv,env=env,capture_output=True,text=True,timeout=seconds)
    return {"seconds":round(time.monotonic()-t,6),
            "exit":output.returncode,
            "stdout":output.stdout.strip(),
            "native_entries":sum(s.startswith("JX-SPP-P11 strategy=")
                                 for s in output.stderr.splitlines()),
            "stderr_tail":output.stderr[-400:]}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--jx",required=True)
    p.add_argument("--checker",required=True)
    p.add_argument("--node",default="node")
    p.add_argument("--sizes",default="64,4096,32768")
    p.add_argument("--repeats",default="1,8")
    p.add_argument("--samples",type=int,default=2)
    p.add_argument("--timeout",type=float,default=120)
    p.add_argument("--scratch",default=None)
    p.add_argument("--report",required=True)
    args=p.parse_args()
    sizes=[int(n) for n in args.sizes.split(",")]
    repeats=[int(n) for n in args.repeats.split(",")]
    assert args.samples>0 and all(0<n<=1_000_000 for n in sizes)
    assert all(0<n<=100 for n in repeats)
    original_jx=Path(args.jx).resolve()
    original_checker=Path(args.checker).resolve()
    original_hashes=[sha256_file(original_jx),sha256_file(original_checker)]
    environment=os.environ.copy()
    for key in ("JX_SPP_NATIVE_AFFINE","JX_SPP_NATIVE_FILL_PAIRS",
                "JX_M0_CHECKER_BIN","JX_SPP_STRATEGY_TRACE"):
        environment.pop(key,None)
    records=[]
    with tempfile.TemporaryDirectory(prefix="jx-spp-bench-",dir=args.scratch) as temp:
        directory=Path(temp)
        jx=directory/"jx"
        checker=directory/"m0-check"
        shutil.copy2(original_jx,jx)
        shutil.copy2(original_checker,checker)
        jx.chmod(0o700)
        checker.chmod(0o700)
        assert [sha256_file(jx),sha256_file(checker)]==original_hashes, "snapshot drift"
        for n in sizes:
            for r in repeats:
                code=SOURCE.replace("N",str(n)).replace("R",str(r))
                path=directory/f"{n}_{r}.js"
                path.write_text(code)
                node=run([args.node,"-e","globalThis.print=console.log;\n"+code],
                         environment,args.timeout)
                measurements={"baseline":[],"native":[]}
                for sample in range(args.samples):
                    for mode in ("baseline","native"):
                        env=environment.copy()
                        if mode=="native":
                            env.update(JX_SPP_NATIVE_AFFINE="1",
                                       JX_M0_CHECKER_BIN=str(checker),
                                       JX_SPP_STRATEGY_TRACE="1")
                        result=run([str(jx),str(path)],env,args.timeout)
                        if (result["exit"]!=0 or node["exit"]!=0 or
                            result["stdout"]!=node["stdout"] or
                            result["native_entries"]!=(r if mode=="native" else 0)):
                            raise RuntimeError(f"parity/native-entry failure n={n} r={r} "
                                               f"sample={sample} mode={mode}: {result}")
                        measurements[mode].append(result["seconds"])
                baseline=statistics.median(measurements["baseline"])
                native=statistics.median(measurements["native"])
                row={"n":n,"repeats":r,"node_stdout":node["stdout"],
                     "baseline_seconds":measurements["baseline"],
                     "native_seconds":measurements["native"],
                     "baseline_median_s":round(baseline,6),
                     "native_median_s":round(native,6),
                     "native_over_baseline":round(native/baseline,4)}
                records.append(row)
                print(f"n={n:>7} calls={r:>3} vm={baseline:.3f}s native={native:.3f}s "
                      f"ratio={native/baseline:.3f}x",flush=True)
        assert [sha256_file(jx),sha256_file(checker)]==original_hashes, "snapshot mutated"
    # Inference from whole-process times alone cannot isolate compilation cost
    # or justify production tiering. State this explicitly for the audit.
    payload={"caveat":"Debug/unspecified build; whole-process elapsed under concurrent workload. "
            "Includes JX startup, proof/checker, JS setup and checksum. "
            "Does not independently measure LLVM compile cost or break-even.",
             "jx_sha256":original_hashes[0],"checker_sha256":original_hashes[1],
             "samples_per_mode":args.samples,"results":records}
    report=Path(args.report)
    report.parent.mkdir(parents=True,exist_ok=True)
    report.write_text(json.dumps(payload,indent=2)+"\n")
    print("Measured cells:",len(records),flush=True)

if __name__=="__main__":
    main()
