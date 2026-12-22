#!/usr/bin/env python3
"""Round 55 strict VM-only official Test262 family replay; independent of result status."""
import argparse, collections, hashlib, importlib.util, json, pathlib, sys
P=pathlib.Path
S=P(__file__).resolve().parents[1]/'tier_audit/strict_vm_test262_replay.py'
spec=importlib.util.spec_from_file_location('strict_vm_test262_replay',S)
mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
mod.trusted.run=mod.vm_run

def main():
 a=argparse.ArgumentParser()
 a.add_argument('--binary',type=P,required=True)
 a.add_argument('--root',type=P,required=True)
 a.add_argument('--family',required=True)
 a.add_argument('--out',type=P,required=True)
 a.add_argument('--timeout',type=float,default=4.)
 a.add_argument('--recursive',action='store_true',help='include all official subtree test files')
 x=a.parse_args()
 root=x.root.resolve();binary=x.binary.resolve()
 mod.controls()
 tests=sorted((root/x.family).rglob('*.js') if x.recursive else (root/x.family).glob('*.js'))
 tests=[p for p in tests if '_FIXTURE' not in str(p) and not p.name.startswith('.')]
 if not tests:raise ValueError('no official test262 cases')
 scenarios=[]
 for file in tests:
  meta=mod.trusted.metadata(file.read_bytes())
  if meta is None:continue
  flags=set(meta.get('flags',[]))
  if 'onlyStrict' not in flags:scenarios.append((str(file.relative_to(root)),'default'))
  if 'noStrict' not in flags and 'raw' not in flags:scenarios.append((str(file.relative_to(root)),'strict mode'))
 if x.out.exists():raise ValueError('out directory already exists')
 x.out.mkdir(parents=True);work=x.out/'work';work.mkdir()
 sha=mod.trusted.digest
 bh=sha(binary)
 manifest={'input_root':str(root),'binary':str(binary),'binary_sha256':bh,'runner_sha256':sha(P(__file__)),'strict_verifier_sha256':sha(S),'trusted_runner_sha256':sha(mod.TRUSTED),'scenario_count':len(scenarios),'family':x.family,'timeout':x.timeout,'inputs':{s:sha(root/s) for s,_ in scenarios},'harness_manifest_sha256':mod.trusted.manifest(root/'harness')}
 (x.out/'manifest.json').write_text(json.dumps(manifest,indent=2))
 counts=collections.Counter();reasons=collections.Counter()
 with (x.out/'results.jsonl').open('x',buffering=1) as f:
  for path,scenario in scenarios:
   row=mod.trusted.assess((path,scenario),root,binary,x.timeout,work)
   row['raw_status']=row['status'];row['raw_reason']=row['reason']
   row['status'],row['reason']=mod.certify(row)
   counts[row['status']]+=1;reasons[row['reason']]+=1
   f.write(json.dumps(row,ensure_ascii=True)+'\n')
 if sha(binary)!=bh or any(sha(root/s)!=h for s,h in manifest['inputs'].items()) or mod.trusted.manifest(root/'harness')!=manifest['harness_manifest_sha256']:
  raise RuntimeError('input or binary changed during run')
 summary={'complete':True,'scenarios':len(scenarios),'counts':dict(counts),'reasons':dict(reasons),'binary_sha256':bh}
 (x.out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
