
#!/usr/bin/env python3
"""Strict VM replay of pinned Test262 scenarios with real native $262 host capabilities."""
import pathlib,sys,importlib.util,json,hashlib,collections,tempfile,concurrent.futures,argparse,time
P=pathlib.Path
ap=argparse.ArgumentParser()
ap.add_argument("--binary",type=P,required=True)
ap.add_argument("--cases",type=P,required=True)
ap.add_argument("--out",type=P,required=True)
ap.add_argument("--workers",type=int,default=2)
ap.add_argument("--timeout",type=float,default=6.0)
args=ap.parse_args()
root=P("/root/extraction/dataset/test262")
src=P("/root/extraction/dataset/data/ky-jit/ir/reports/tier_audit/strict_vm_test262_replay.py")
sp=importlib.util.spec_from_file_location("strict_vm",src)
s=importlib.util.module_from_spec(sp)
sys.modules[sp.name]=s
sp.loader.exec_module(s)
s.trusted.run=s.vm_run
h=s.trusted.HOST
old=b' createRealm: function () { print("JX_AUDIT_HOST_UNSUPPORTED:createRealm"); throw new Error("JX host createRealm unsupported"); },'
new=b' createRealm: typeof $262.createRealm === "function" ? $262.createRealm : function () { print("JX_AUDIT_HOST_UNSUPPORTED:createRealm"); throw new Error("JX host createRealm unsupported"); },'
assert h.count(old)==1
assert h.count(b' global: globalThis, destroy: function () {},')==1
s.trusted.HOST=h.replace(old,new).replace(b' global: globalThis, destroy: function () {},',b' global: globalThis, agent: $262.agent, destroy: function () {},')
host_hash=hashlib.sha256(s.trusted.HOST).hexdigest()
assert host_hash=="8931dc45002f8f068ca202c8958941780ea10dff500231f790c49540dd8506d8"
rows=json.loads(args.cases.read_text()) if args.cases.suffix==".json" else [json.loads(l) for l in args.cases.open()]
keys=[(r["file"],r["scenario"]) for r in rows]
assert len(keys)==len(set(keys))
assert all((root/f).is_file() and f.startswith("test/") for f,_ in keys)
snap=hashlib.sha256(args.binary.read_bytes()).hexdigest()
sourcehash={f:s.trusted.digest(root/f) for f,_ in keys}
args.out.mkdir(parents=True,exist_ok=False)
manifest={"binary":str(args.binary),"binary_sha256":snap,"strict_verifier_sha256":s.trusted.digest(src),"trusted_verifier_sha256":s.trusted.digest(s.TRUSTED),"host_adapter_sha256":host_hash,"scenario_count":len(keys),"case_manifest_sha256":s.trusted.digest(args.cases),"source_hashes":sourcehash}
(args.out/"manifest.json").write_text(json.dumps(manifest,indent=2))
start=time.monotonic()
counts=collections.Counter()
with tempfile.TemporaryDirectory(dir=args.out,prefix="work-") as d:
 def one(key):
  z=s.trusted.assess(key,root,args.binary,args.timeout,P(d))
  z["status"],z["reason"]=s.certify(z)
  return {"file":key[0],"scenario":key[1],"status":z["status"],"reason":z["reason"],"source_sha256":z.get("source_sha256")}
 with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool, (args.out/"results.jsonl").open("w",buffering=1) as f:
  for i,z in enumerate(pool.map(one,keys),1):
   f.write(json.dumps(z)+"\n");counts[(z["status"],z["reason"])]+=1
   if i%50==0:print("PROGRESS",i,len(keys),dict((str(k),v) for k,v in counts.items()),flush=True)
assert hashlib.sha256(args.binary.read_bytes()).hexdigest()==snap
assert all(s.trusted.digest(root/f)==h for f,h in sourcehash.items())
summary={"completed":True,"scenario_count":len(keys),"binary_sha256":snap,"host_adapter_sha256":host_hash,"counts":dict((str(k),v) for k,v in counts.items()),"elapsed_seconds":round(time.monotonic()-start,2)}
(args.out/"summary.json").write_text(json.dumps(summary,indent=2))
print("COMPLETE",json.dumps(summary),flush=True)
