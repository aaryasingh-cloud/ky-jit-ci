#!/usr/bin/env python3
"""Strict original Test262 RegExp cross-realm campaign with a genuine JX
realm host bridge. The trusted verifier's default unsupported-host HOST and
its accepted baselines remain untouched. All audits still require strict VM.
"""
import collections,concurrent.futures,hashlib,importlib.util,json,pathlib,sys
P=pathlib.Path
HERE=P(__file__).resolve().parent
SP=HERE/"tier_audit/strict_vm_test262_replay.py"
spec=importlib.util.spec_from_file_location("strict_vm_test262_replay",SP)
strict=importlib.util.module_from_spec(spec);spec.loader.exec_module(strict)
strict.controls()
t=strict.trusted
# A real engine-owned host createRealm exists. Capture the actual VM host
# value before replacing $262 with the Test262 API object, not a JS mock.
# Unsupported host APIs still report explicit audit marker.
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
t.run=strict.vm_run
if len(sys.argv)!=4:
 raise SystemExit("usage: script.py TEST262_ROOT FROZEN_JX_BINARY NEW_OUTPUT_DIRECTORY")
root,binary,out=[P(s).resolve() for s in sys.argv[1:]]
out.mkdir(parents=True,exist_ok=False)
work=out/"work";work.mkdir()
files=sorted((root/"test/built-ins/RegExp/prototype").glob("*/cross-realm.js"))
assert len(files)==9,files
tasks=[]
for file in files:
 rel=str(file.relative_to(root));meta=t.metadata(file.read_bytes()) or {}
 flags=set(meta.get("flags",[]))
 if "onlyStrict" not in flags:tasks.append((rel,"default"))
 if not flags.intersection({"raw","noStrict"}):tasks.append((rel,"strict mode"))
assert len(tasks)==18
manifest={
 'scenario_ids':tasks,
 'original_source_sha256':{str(p.relative_to(root)):t.digest(p) for p in files},
 'harness_sha256':t.manifest(root/'harness'),
 'realm_host_sha256':hashlib.sha256(HOST_REALM).hexdigest(),
 'binary_sha256':t.digest(binary),
 'strict_verifier_sha256':t.digest(SP),
 'trusted_verifier_sha256':t.digest(P(t.__file__)),
 'worker_count':2,'timeout_seconds':2,
 'realm_host_evidence':'JX-native host value $262.createRealm, no fabricated prototype or JS interpreter',
 }
(out/'manifest.json').write_text(json.dumps(manifest,indent=2))
def check(task):
 row=t.assess(task,root,binary,2,work)
 row["trusted_status"],row["trusted_reason"]=row["status"],row["reason"]
 row["status"],row["reason"]=strict.certify(row)
 return row
count=collections.Counter()
with (out/'results.jsonl').open('x',buffering=1) as f:
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
  for row in pool.map(check,tasks):
   f.write(json.dumps(row)+'\n')
   count[row['status']]+=1
assert manifest['binary_sha256']==t.digest(binary)
assert manifest['harness_sha256']==t.manifest(root/'harness')
assert all(t.digest(root/name)==sha for name,sha in manifest['original_source_sha256'].items())
summary={'complete':True,'scenarios':len(tasks),'counts':dict(count),'binary_sha256':manifest['binary_sha256']}
(out/'summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
