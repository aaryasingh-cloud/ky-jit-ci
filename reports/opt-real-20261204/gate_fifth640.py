#!/usr/bin/env python3
"""Exact ID/source paired Test262 regression sampler. No production files touched."""
import pathlib,hashlib,importlib.util,json,collections,os,time,sys
from concurrent.futures import ThreadPoolExecutor,as_completed
D=pathlib.Path('/mnt/sharedata/worktrack/jx-real-source-optimizations-20261204')
root=pathlib.Path("/root/extraction/dataset/test262")
ledger=pathlib.Path("/mnt/sharedata/worktrack/vm-merged-release-20261201/official-full-8workers/results.jsonl")
tv=pathlib.Path("/root/extraction/dataset/data/ky-jit/ir/reports/t262_verify/trusted_verify.py")
spec=importlib.util.spec_from_file_location("trusted_verify",tv)
v=importlib.util.module_from_spec(spec);spec.loader.exec_module(v)
categories={
 "property":("/language/expressions/property-accessors/",50),
 "assignment":("/language/expressions/assignment/",70),
 "object":("/built-ins/Object/",70),
 "proxy":("/built-ins/Proxy/",70),
 "reflect":("/built-ins/Reflect/",50),
 "typed_array":("/built-ins/TypedArray/",50),
 "function":("/built-ins/Function/",50),
 "class":("/language/statements/class/",50),
 "with":("/language/statements/with/",50),
 "let":("/language/statements/let/",50),
 "const":("/language/statements/const/",50),
 "regexp":("/built-ins/RegExp/",40),
}
b=D/"jx-real-dedup-release-vm";n=D/"jx-real-fifth-release-vm"
samples={name:[] for name in categories}
for line in ledger.open():
    r=json.loads(line);rel=r.get("file","")
    if r.get("negative") or any(f in r.get("flags",[]) for f in ("module","async","raw")):continue
    for group,(sub,lim) in categories.items():
        if sub in rel:
            key=hashlib.sha256((rel+"\0"+r.get("scenario","")).encode()).digest()
            samples[group].append((key,r))
tasks=[]
for group,(_,lim) in categories.items():
    for _,r in sorted(samples[group],key=lambda p:p[0])[:lim]:
        tasks.append(dict(group=group,file=r["file"],scenario=r["scenario"],source_sha256=r.get("source_sha256")))
print("TEST262_SELECT",len(tasks),dict(collections.Counter(r["group"] for r in tasks)),flush=True)
work=D/"logs/gate_fifth640_test262_work";work.mkdir(parents=True,exist_ok=True)
def run(item):
    rel=item["file"];original=(root/rel).read_bytes()
    if hashlib.sha256(original).hexdigest()!=item["source_sha256"]:
        return {**item,"base":"unverified","candidate":"unverified","reason":"source_hash_mismatch"}
    a=v.assess((rel,item["scenario"]),root,b,3.0,work)
    c=v.assess((rel,item["scenario"]),root,n,3.0,work)
    return {**item,
        "base":a["status"],"candidate":c["status"],
        "base_reason":a["reason"],"candidate_reason":c["reason"]}
# Optional two-stage mode minimizes wall time by verifying the baseline
# while the candidate release compiler is still running.
stage = sys.argv[1] if len(sys.argv) > 1 else "pair"
if stage in ("baseline", "candidate", "candidate2", "candidate3"):
    binary = {"baseline": b, "candidate": n,
              "candidate2": D/"bin/jx-candidate2-vm",
              "candidate3": D/"bin/jx-candidate3-vm"}[stage]
    if not binary.exists():
        raise RuntimeError(str(binary)+" binary missing")
    def one(item):
        rel = item["file"]
        original=(root/rel).read_bytes()
        if hashlib.sha256(original).hexdigest()!=item["source_sha256"]:
            return {**item,"status":"unverified","reason":"source_hash_mismatch"}
        assessment=v.assess((rel,item["scenario"]),root,binary,3.0,work)
        return {**item,"status":assessment["status"],"reason":assessment["reason"]}
    tstart=time.monotonic()
    outcomes=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(one,r) for r in tasks]
        for idx,future in enumerate(as_completed(futures),1):
            outcomes.append(future.result())
            if idx%50==0:
                print("STAGE_PROGRESS",stage,idx,len(tasks),round(time.monotonic()-tstart,1),flush=True)
    outcomes.sort(key=lambda x:(x["file"],x["scenario"]))
    with (D/("logs/gate_fifth640_test262_"+stage+".jsonl")).open("w") as fp:
        for row in outcomes: fp.write(json.dumps(row,sort_keys=True)+"\n")
    counts=dict(collections.Counter(row["status"] for row in outcomes))
    print("STAGE_FINAL",stage,counts,"seconds",round(time.monotonic()-tstart,1),flush=True)
    sys.exit(0)
if stage in ("compare", "compare2", "compare3"):
    def read(name):
        with (D/("logs/gate_fifth640_test262_"+name+".jsonl")).open() as fp:
            return {(r["file"],r["scenario"]):r for r in map(json.loads,fp)}
    before=read("baseline"); after=read("candidate3" if stage=="compare3" else "candidate2" if stage=="compare2" else "candidate")
    assert before.keys()==after.keys(),"scenario identity mismatch"
    lost=[(k,before[k],after[k]) for k in before if before[k]["status"]=="pass" and after[k]["status"]!="pass"]
    gained=[(k,before[k],after[k]) for k in before if before[k]["status"]!="pass" and after[k]["status"]=="pass"]
    summary=dict(tested=len(before),baseline_pass=sum(x["status"]=="pass" for x in before.values()),
                 candidate_pass=sum(x["status"]=="pass" for x in after.values()),
                 lost=len(lost),gained=len(gained),
                 lost_cases=[dict(file=k[0],scenario=k[1],before=a["reason"],after=c["reason"]) for k,a,c in lost[:40]],
                 gained_cases=[dict(file=k[0],scenario=k[1],before=a["reason"],after=c["reason"]) for k,a,c in gained[:40]])
    (D/("logs/gate_fifth640_test262_comparison3.json" if stage=="compare3" else "logs/gate_fifth640_test262_comparison2.json" if stage=="compare2" else "logs/gate_fifth640_test262_comparison.json")).write_text(json.dumps(summary,indent=2))
    print("TEST262_COMPARISON",json.dumps(summary,indent=2),flush=True)
    sys.exit(0)
if stage != "pair":
    raise SystemExit("usage: test262_pair.py [baseline|candidate|candidate2|compare|compare2|pair]")

t0=time.monotonic();results=[];errors=[]
with ThreadPoolExecutor(max_workers=2) as pool:
    futures=[pool.submit(run,r) for r in tasks]
    for i,f in enumerate(as_completed(futures),1):
        try:results.append(f.result())
        except Exception as e:errors.append(str(e))
        if i%50==0: print("TEST262_PROGRESS",i,len(tasks),"seconds",round(time.monotonic()-t0,1),flush=True)
results.sort(key=lambda x:(x["file"],x["scenario"]))
with (D/"logs/gate_fifth640_test262_pair.jsonl").open("w") as f:
    for r in results:f.write(json.dumps(r,sort_keys=True)+"\n")
lost=[r for r in results if r["base"]=="pass" and r["candidate"]!="pass"]
gained=[r for r in results if r["base"]!="pass" and r["candidate"]=="pass"]
changed=[r for r in results if r["base"]!=r["candidate"]]
summary={"selected":len(tasks),"completed":len(results),
    "baseline_pass":sum(r["base"]=="pass" for r in results),
    "candidate_pass":sum(r["candidate"]=="pass" for r in results),
    "lost":len(lost),"gained":len(gained),"changed":len(changed),
    "errors":errors[:20],"lost_cases":lost[:30],"gained_cases":gained[:30],
    "elapsed_sec":round(time.monotonic()-t0,1)}
(D/"logs/gate_fifth640_test262_summary.json").write_text(json.dumps(summary,indent=2))
print("TEST262_SUMMARY",json.dumps({k:v for k,v in summary.items() if k not in ("lost_cases","gained_cases")},indent=2),flush=True)
if lost: print("TEST262_PASS_LOSSES",[(r["file"],r["scenario"]) for r in lost[:15]],flush=True)
