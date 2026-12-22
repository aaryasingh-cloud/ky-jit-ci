#!/usr/bin/env python3
"""Pinned, strict-VM-only Test262 replay for the dynamic-import attributes family."""
import collections, concurrent.futures, hashlib, importlib.util, json, pathlib, sys
P=pathlib.Path
repo=P(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("strict",repo/"reports/tier_audit/strict_vm_test262_replay.py")
strict=importlib.util.module_from_spec(spec);spec.loader.exec_module(strict)
strict.controls()
trusted=strict.trusted;trusted.run=strict.vm_run
root=P("/root/extraction/dataset/test262")
binary=P(sys.argv[1]).resolve()
out=P(sys.argv[2])
out.mkdir(parents=True,exist_ok=False)
work=out/"work";work.mkdir()
def digest(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
folder=root/"test/language/expressions/dynamic-import/assignment-expression"
files=sorted(p for p in folder.glob("*.js") if "_FIXTURE" not in p.name)
tasks=[]
for p in files:
    flags=set((trusted.metadata(p.read_bytes()) or {}).get("flags",[]))
    relative=str(p.relative_to(root))
    if "onlyStrict" not in flags:tasks.append((relative,"default"))
    if not flags.intersection({"noStrict","raw"}):tasks.append((relative,"strict mode"))
assert len(tasks)==len(set(tasks))
inputs={f:digest(root/f) for f,_ in tasks}
harness=trusted.manifest(root/"harness")
bh=digest(binary)
manifest={"binary_sha256":bh,"binary":str(binary),"sources_sha256":inputs,
          "harness_sha256":harness,"runner_sha256":digest(P(__file__)),
          "strict_runner_sha256":digest(P(strict.__file__)),"scenarios":tasks,
          "workers":2,"timeout_seconds":3}
(out/"manifest.json").write_text(json.dumps(manifest,indent=2))
def run(task):
    row=trusted.assess(task,root,binary,3,work)
    row["trusted_status"]=row["status"];row["trusted_reason"]=row["reason"]
    row["status"],row["reason"]=strict.certify(row)
    return row
counts=collections.Counter()
with (out/"rows.jsonl").open("x",buffering=1) as f,concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    for row in pool.map(run,tasks):
        f.write(json.dumps(row)+"\n");counts[row["status"]]+=1
assert digest(binary)==bh
assert trusted.manifest(root/"harness")==harness
assert all(digest(root/f)==h for f,h in inputs.items())
summary={"complete":True,"binary_sha256":bh,"scenarios":len(tasks),"statuses":dict(counts)}
(out/"summary.json").write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2),flush=True)
