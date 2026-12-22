#!/usr/bin/env python3
"""Conservative negative-case Test262 before-after verifier. Exact source and scenario IDs."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import importlib.util,collections,hashlib,json,os,time
D=Path("/mnt/sharedata/worktrack/jx-real-source-optimizations-20261204")
ROOT=Path("/root/extraction/dataset/test262")
LEDGER=Path("/mnt/sharedata/worktrack/vm-merged-release-20261201/official-full-8workers/results.jsonl")
VERIFY=Path("/root/extraction/dataset/data/ky-jit/ir/reports/t262_verify/trusted_verify.py")
spec=importlib.util.spec_from_file_location("trusted_verify",VERIFY)
v=importlib.util.module_from_spec(spec);spec.loader.exec_module(v)
targets={
 "class":("/language/expressions/class/",145),
 "assignment":("/language/expressions/assignment/",110),
 "const":("/language/statements/const/",50),
 "try":("/language/statements/try/",45),
 "with":("/language/statements/with/",17),
 "remaining":("/language/",120),
}
candidates={k:[] for k in targets}
misc=[]
for line in LEDGER.open():
 r=json.loads(line)
 neg=r.get("negative") or {}
 if not neg:continue
 if "async" in r.get("flags",[]) or "raw" in r.get("flags",[]):continue
 h=hashlib.sha256((r["file"]+"\0"+r["scenario"]).encode()).digest()
 matched=False
 for k,(part,quota) in targets.items():
  if k!="remaining" and part in r["file"]:
   candidates[k].append((h,r));matched=True;break
 if not matched and "/language/" in r["file"]:candidates["remaining"].append((h,r))
 else:
  if not matched:misc.append((h,r))
tasks=[]
for k,(_,limit) in targets.items():
 for h,r in sorted(candidates[k],key=lambda q:q[0])[:limit]:
  tasks.append(dict(group=k,file=r["file"],scenario=r["scenario"],source_sha256=r["source_sha256"],negative=r["negative"]))
# Include every runtime negative from the old ledger, even those previously unverified.
selected={(r["file"],r["scenario"]) for r in tasks}
for h,r in sorted(misc,key=lambda q:q[0]):
 if r["negative"].get("phase") in ("runtime","resolution") and (r["file"],r["scenario"]) not in selected:
  tasks.append(dict(group="other_runtime",file=r["file"],scenario=r["scenario"],source_sha256=r["source_sha256"],negative=r["negative"]))
print("NEGATIVE_SELECTED",len(tasks),dict(collections.Counter(r["group"] for r in tasks)),flush=True)
control=D/"jx-real-dedup-release-vm"
candidate=D/"jx-real-fifth-release-vm"
work=D/"logs/fifth_negative_t262_work";work.mkdir(parents=True,exist_ok=True)
def check(item):
 rel=item["file"];source=(ROOT/rel).read_bytes()
 if hashlib.sha256(source).hexdigest()!=item["source_sha256"]:
  return {**item,"control":"unverified","candidate":"unverified","reason":"source_sha_mismatch"}
 a=v.assess((rel,item["scenario"]),ROOT,control,3.0,work)
 b=v.assess((rel,item["scenario"]),ROOT,candidate,3.0,work)
 return {**item,"control":a["status"],"candidate":b["status"],"control_reason":a["reason"],"candidate_reason":b["reason"]}
out=[]
t=time.monotonic()
with ThreadPoolExecutor(max_workers=2) as pool:
 future=[pool.submit(check,item) for item in tasks]
 for i,f in enumerate(as_completed(future),1):
  out.append(f.result())
  if i%60==0:print("NEGATIVE_PROGRESS",i,len(tasks),round(time.monotonic()-t,1),flush=True)
out.sort(key=lambda r:(r["file"],r["scenario"]))
with (D/"logs/fifth_negative_t262_results.jsonl").open("w") as f:
 for r in out:f.write(json.dumps(r,sort_keys=True)+"\n")
lost=[r for r in out if r["control"]=="pass" and r["candidate"]!="pass"]
delta=[r for r in out if r["control"]!=r["candidate"]]
summary=dict(selected=len(tasks),checked=len(out),
 control_status=dict(collections.Counter(r["control"] for r in out)),
 candidate_status=dict(collections.Counter(r["candidate"] for r in out)),
 lost_passes=len(lost),changed_status=len(delta),different=delta[:30],elapsed_seconds=round(time.monotonic()-t,1))
(D/"logs/fifth_negative_t262_summary.json").write_text(json.dumps(summary,indent=2))
print("NEGATIVE_SUMMARY",json.dumps({k:v for k,v in summary.items() if k!="different"},indent=2),flush=True)
if delta:print("CHANGED",[(r["file"],r["scenario"],r["control"],r["candidate"]) for r in delta[:20]],flush=True)
