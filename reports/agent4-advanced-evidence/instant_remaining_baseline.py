#!/usr/bin/env python3
"""Complete Temporal.Instant VM-only baseline; no compatibility credit for parse negatives."""
import collections, concurrent.futures, hashlib, importlib.util, json, pathlib, sys
P=pathlib.Path
base=P(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("strict",base/"tier_audit/strict_vm_test262_replay.py")
strict=importlib.util.module_from_spec(spec);spec.loader.exec_module(strict)
strict.controls()
t=strict.trusted;t.run=strict.vm_run
root=P(sys.argv[1]).resolve(); binary=P(sys.argv[2]).resolve(); out=P(sys.argv[3]).resolve()
out.mkdir(exist_ok=False,parents=True);work=out/"work";work.mkdir()
families={"Temporal/Instant":"test/built-ins/Temporal/Instant"}
tasks=[]
for name,path in families.items():
    files=[root/r for r in ['test/built-ins/Temporal/Instant/get-prototype-from-constructor-throws.js', 'test/built-ins/Temporal/Instant/prototype/add/order-of-operations.js', 'test/built-ins/Temporal/Instant/prototype/add/subclassing-ignored.js', 'test/built-ins/Temporal/Instant/prototype/builtin.js', 'test/built-ins/Temporal/Instant/prototype/constructor.js', 'test/built-ins/Temporal/Instant/prototype/prop-desc.js', 'test/built-ins/Temporal/Instant/prototype/round/options-read-before-algorithmic-validation.js', 'test/built-ins/Temporal/Instant/prototype/round/subclassing-ignored.js', 'test/built-ins/Temporal/Instant/prototype/since/options-read-before-algorithmic-validation.js', 'test/built-ins/Temporal/Instant/prototype/since/order-of-operations.js', 'test/built-ins/Temporal/Instant/prototype/subtract/order-of-operations.js', 'test/built-ins/Temporal/Instant/prototype/subtract/subclassing-ignored.js', 'test/built-ins/Temporal/Instant/prototype/toLocaleString/return-string.js', 'test/built-ins/Temporal/Instant/prototype/toString/options-read-before-algorithmic-validation.js', 'test/built-ins/Temporal/Instant/prototype/toString/order-of-operations.js', 'test/built-ins/Temporal/Instant/prototype/toStringTag/prop-desc.js', 'test/built-ins/Temporal/Instant/prototype/until/options-read-before-algorithmic-validation.js', 'test/built-ins/Temporal/Instant/prototype/until/order-of-operations.js', 'test/built-ins/Temporal/Instant/prototype/valueOf/basic.js', 'test/built-ins/Temporal/Instant/subclass.js']]
    # stable spread across the whole family, rather than first lexicographic method
    for p in files:
        m=t.metadata(p.read_bytes()) or {};flags=set(m.get("flags",[]))
        if "onlyStrict" not in flags: tasks.append((name,str(p.relative_to(root)),"default"))
        if not flags.intersection({"noStrict","raw"}): tasks.append((name,str(p.relative_to(root)),"strict mode"))
assert len({(r,s) for _,r,s in tasks})==len(tasks)
inputs={r:t.digest(root/r) for _,r,_ in tasks}
harness=t.manifest(root/"harness");bh=t.digest(binary)
(out/"manifest.json").write_text(json.dumps(dict(binary=str(binary),binary_sha256=bh,source_sha256=inputs,harness_sha256=harness,runner_sha256=t.digest(P(__file__)),strict_runner_sha256=t.digest(P(strict.__file__)),trusted_runner_sha256=t.digest(P(t.__file__)),scenarios=tasks,workers=2,timeout=2),indent=2))
def run(task):
    family,rel,mode=task
    row=t.assess((rel,mode),root,binary,2,work); row["family"]=family
    row["trusted_status"]=row["status"];row["trusted_reason"]=row["reason"]
    row["status"],row["reason"]=strict.certify(row)
    return row
counts=collections.defaultdict(collections.Counter)
with (out/"results.jsonl").open("x",buffering=1) as f,concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    for row in pool.map(run,tasks):
        f.write(json.dumps(row)+"\n")
        counts[row["family"]][row["reason"] if row["status"]=="pass" else row["status"]]+=1
assert t.digest(binary)==bh and t.manifest(root/"harness")==harness and all(t.digest(root/r)==h for r,h in inputs.items())
summary={"complete":True,"binary_sha256":bh,"total":len(tasks),"families":{k:dict(v) for k,v in counts.items()},"totals":dict(sum(counts.values(),collections.Counter()))}
(out/"summary.json").write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
