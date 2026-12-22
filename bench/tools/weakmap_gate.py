#!/usr/bin/env python3
"""Compare identical retained-key WeakMap workloads; no timing-only passes."""
import argparse, json, pathlib, re, statistics, subprocess, time
p=argparse.ArgumentParser()
p.add_argument("jx")
p.add_argument("--node",default="node")
p.add_argument("--runs",type=int,default=11)
p.add_argument("--target-ms",type=float,default=7.0)
args=p.parse_args()
if args.runs<3: p.error("use at least three measured runs")
script=pathlib.Path(__file__).resolve().parents[1]/"jx"/"weakmap_retained.js"
samples={"jx":[],"node":[]}
wall={"jx":[],"node":[]}
bins={"jx":str(pathlib.Path(args.jx).resolve()),"node":args.node}
def run(label):
    t=time.perf_counter_ns()
    r=subprocess.run([bins[label],str(script)],capture_output=True,text=True,timeout=30,check=True)
    elapsed=(time.perf_counter_ns()-t)/1e6
    m=re.fullmatch(r"WEAKMAP_COMPLETE checks=2000 ms=(\d+)\s*",r.stdout)
    if not m: raise RuntimeError(f"{label}: missing verified completion: {r.stdout!r} {r.stderr!r}")
    return int(m[1]),elapsed
for label in bins: run(label)
for i in range(args.runs):
    for label in (("jx","node") if i%2==0 else ("node","jx")):
        a,b=run(label);samples[label].append(a);wall[label].append(b)
med={k:statistics.median(v) for k,v in samples.items()}
result={"assertions_per_run":2000,"runs":args.runs,"target_ms":args.target_ms,
        "workload_ms":samples,"median_ms":med,
        "wall_median_ms":{k:round(statistics.median(v),3) for k,v in wall.items()},
        "pass":med["jx"]<args.target_ms and med["jx"]<med["node"]}
print(json.dumps(result,indent=2))
raise SystemExit(0 if result["pass"] else 1)
