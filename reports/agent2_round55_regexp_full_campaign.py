#!/usr/bin/env python3
"""Round55 full RegExp getter campaign using actual JX $262.createRealm.
No mock RegExp prototype, no JS/AST fallback.
All original Test262 source files/harness remain intact and hashed."""
import collections
import concurrent.futures
import hashlib
import importlib.util
import json
import pathlib
import sys

P = pathlib.Path
HERE = P(__file__).resolve().parent
SP = HERE / "tier_audit/strict_vm_test262_replay.py"
spec = importlib.util.spec_from_file_location("strict_vm_test262_replay", SP)
strict = importlib.util.module_from_spec(spec)
spec.loader.exec_module(strict)
strict.controls()
t = strict.trusted
t.run = strict.vm_run
HOST_REALM=b'''var __jx_real_host262 = $262;
var $262 = {
 global: globalThis,
 destroy: function(){ return __jx_real_host262.destroy(); },
 evalScript: function(s){ return __jx_real_host262.evalScript(s); },
 createRealm: function(){ return __jx_real_host262.createRealm(); },
 detachArrayBuffer: function(){print("JX_AUDIT_HOST_UNSUPPORTED:detachArrayBuffer");throw new Error("host unavailable");}
};
'''
t.HOST=HOST_REALM

if len(sys.argv) != 4:
    raise SystemExit("usage: campaign.py TEST262_ROOT JX_BINARY FRESH_OUTPUT_DIRECTORY")
root, binary, output = map(lambda x:P(x).resolve(),sys.argv[1:])
output.mkdir(parents=True, exist_ok=False)
work = output / "work"
work.mkdir()
directory = root / "test/built-ins/RegExp/prototype"
tasks = []
for method in ("toString","source","flags","dotAll","global","hasIndices",
               "ignoreCase","multiline","sticky","unicode","unicodeSets"):
    for f in sorted((directory / method).rglob("*.js")):
        if "_FIXTURE" in str(f):
            continue
        rel = str(f.relative_to(root))
        meta = t.metadata(f.read_bytes()) or {}
        flags = set(meta.get("flags", []))
        if "onlyStrict" not in flags:
            tasks.append((rel, "default"))
        if not flags.intersection({"noStrict", "raw"}):
            tasks.append((rel, "strict mode"))
assert len(tasks) == len(set(tasks))
files = {name:t.digest(root/name) for name,_ in tasks}
harness = t.manifest(root / "harness")
binary_sha = t.digest(binary)
manifest = {
    "binary_sha256":binary_sha,
    "source_sha256":files,
    "harness_sha256":harness,
    "runner_sha256":t.digest(P(__file__)),
    "trusted_runner_sha256":t.digest(P(t.__file__)),
    "strict_runner_sha256":t.digest(SP),
    "scenario_ids":tasks,
    "worker_count":2,
    "timeout_seconds":2,
    "engine_host_realm_bridge_sha256":hashlib.sha256(HOST_REALM).hexdigest(),
    "native_realm_bridge":True
}
(output/"manifest.json").write_text(json.dumps(manifest,indent=2))
def evaluate(task):
    row=t.assess(task,root,binary,2,work)
    row["trusted_status"], row["trusted_reason"]=row["status"],row["reason"]
    row["status"],row["reason"]=strict.certify(row)
    return row
count=collections.Counter()
with (output/"results.jsonl").open("x",buffering=1) as writer:
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for row in pool.map(evaluate,tasks):
            writer.write(json.dumps(row)+"\n")
            count[row["status"]]+=1
assert t.digest(binary)==binary_sha
assert t.manifest(root/"harness")==harness
assert all(t.digest(root/k)==v for k,v in files.items())
summary={
    "complete":True,
    "scenarios":len(tasks),
    "counts":dict(count),
    "binary_sha256":binary_sha,
}
(output/"summary.json").write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
