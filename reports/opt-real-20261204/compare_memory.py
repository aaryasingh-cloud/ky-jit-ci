#!/usr/bin/env python3
"""Fresh-process memory A/B: sample kernel smaps_rollup PSS, no engine edits."""
from pathlib import Path
import argparse, subprocess, statistics, json, time, os
repo=Path(__file__).resolve().parents[2]
out=Path("/mnt/sharedata/worktrack/jx-real-source-optimizations-20261204/logs")
out.mkdir(exist_ok=True,parents=True)
p=argparse.ArgumentParser()
p.add_argument("baseline")
p.add_argument("candidate")
p.add_argument("--name",default="real-memory")
p.add_argument("--repetitions",type=int,default=5)
args=p.parse_args()
bins={"baseline":Path(args.baseline),"candidate":Path(args.candidate)}
inputs=["perf_env_nested_hot","perf_prop_miss_hot","perf_register_own_get","perf_jetstream_richards"]
def sample(pid):
    counters={}
    try:
        for line in Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines():
            if ":" not in line:continue
            label,body=line.split(":",1)
            if label in ("Rss","Pss","Pss_Anon","Pss_File","Anonymous"):
                counters[label]=int(body.strip().split()[0])
        text=Path(f"/proc/{pid}/status").read_text()
        for ln in text.splitlines():
            if ln.startswith("VmHWM:"):
                counters["VmHWM"]=int(ln.split()[1]);break
    except (OSError,FileNotFoundError,ProcessLookupError,ValueError):pass
    return counters
def run(path,which):
    p=subprocess.Popen([str(bins[which]),"--tier=vm-only",str(path)],
        stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    peak={};start=time.perf_counter()
    while p.poll() is None:
        sample_values=sample(p.pid)
        for key,value in sample_values.items():
            peak[key]=max(peak.get(key,0),value)
        time.sleep(0.02)
    stdout,stderr=p.communicate(timeout=10)
    return dict(ms=round((time.perf_counter()-start)*1000,3),
                code=p.returncode,output=stdout.strip(),
                peak_kib=peak,stderr_tail=stderr.strip()[-150:])
data={}
for inp in inputs:
    path=repo/"bench/jx"/(inp+".js");rows={k:[] for k in bins}
    expected=None
    for i in range(args.repetitions):
        for which in (("baseline","candidate") if i%2==0 else ("candidate","baseline")):
            result=run(path,which)
            signature=(result["code"],result["output"])
            if expected is None:expected=signature
            if signature!=expected:
                raise RuntimeError(f"Output mismatch: {inp}, {which}: {signature} != {expected}")
            rows[which].append(result)
    median={}
    for which in bins:
        median[which]={key:statistics.median(r["peak_kib"].get(key,0) for r in rows[which])
                       for key in ("Rss","Pss_Anon","Pss_File","VmHWM")}
        median[which]["wall_ms"]=round(statistics.median(r["ms"] for r in rows[which]),3)
    data[inp]=dict(expected_output=expected[1],median=median,raw=rows)
    print("MEMORY",inp,median,flush=True)
dest=out/(args.name+".json")
dest.write_text(json.dumps(data,indent=2))
print("SAVED",dest,flush=True)
