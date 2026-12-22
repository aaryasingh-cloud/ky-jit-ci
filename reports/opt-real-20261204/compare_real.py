#!/usr/bin/env python3
"""In-tree, strict VM-only JX Release A/B. No fallback and no source mutation."""
from pathlib import Path
import argparse, json, subprocess, statistics, re, time, os
r=Path(__file__).resolve().parents[2]
output=Path("/mnt/sharedata/worktrack/jx-real-source-optimizations-20261204/logs")
output.mkdir(parents=True,exist_ok=True)
p=argparse.ArgumentParser()
p.add_argument("baseline")
p.add_argument("candidate")
p.add_argument("--name",default="real-compare")
p.add_argument("--repetitions",type=int,default=5)
args=p.parse_args()
binaries={"baseline":Path(args.baseline),"candidate":Path(args.candidate)}
for label,bin in binaries.items():
    if not bin.exists():
        raise SystemExit(f"missing {label}: {bin}")
workloads=[
 "perf_env_captured_hot",
 "perf_env_nested_hot",
 "perf_env_dynamic_with",
 "perf_env_head_hot",
 "perf_env_closure_hot",
 "perf_prop_miss_hot",
 "perf_prop_miss_long",
 "perf_prop_inherited_hot",
 "perf_proto_builtin_contract",
 "perf_register_own_get",
 "perf_register_string_get",
 "perf_register_get_contract",
 "perf_jetstream_richards",
 "perf_register_own_set",
 "perf_register_descriptor_set",
 "perf_set_exotic_contract",
 "perf_set_strict_contract",
]
stats={}
for workload in workloads:
    source=r/"bench/jx"/(workload+".js")
    expected=None
    records={"baseline":[],"candidate":[]}
    for i in range(args.repetitions):
        order=("baseline","candidate") if i%2==0 else ("candidate","baseline")
        for label in order:
            command=["perf","stat","-x,","-e","instructions,cycles","--",
                     "taskset","-c","10",str(binaries[label]),"--tier=vm-only",str(source)]
            start=time.perf_counter()
            p=subprocess.run(command,capture_output=True,text=True,timeout=90)
            result=(p.returncode,p.stdout.strip())
            if expected is None:expected=result
            if result!=expected:
                raise RuntimeError(f"JS OUTPUT MISMATCH {workload} {label}: {result} != {expected}")
            counters={}
            for metric in ("instructions","cycles"):
                x=re.search(r"(?m)^(\d+),,"+metric+r",",p.stderr)
                if not x:raise RuntimeError("no perf counter "+metric+" "+p.stderr[-700:])
                counters[metric]=int(x.group(1))
            records[label].append(dict(iteration=i,
                wall_ms=round((time.perf_counter()-start)*1000,3),**counters))
    medians={label:{metric:round(statistics.median(x[metric] for x in rec),3)
                    for metric in ("wall_ms","instructions","cycles")}
             for label,rec in records.items()}
    reduction={metric:round(100*(1-medians["candidate"][metric]/medians["baseline"][metric]),3)
               for metric in ("wall_ms","instructions","cycles")}
    stats[workload]={"output":expected[1],"medians":medians,
                     "candidate_reduction_pct":reduction,"raw":records}
    print("BENCH",workload,"outputs_equal",expected[1],
          "median",medians,"candidate_reduction_pct",reduction,flush=True)
path=output/(args.name+".json")
path.write_text(json.dumps({"binaries":{k:str(v) for k,v in binaries.items()},
    "source_directory":str(r),"results":stats},indent=2))
print("SAVED",path,flush=True)
