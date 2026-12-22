#!/usr/bin/env python3
"""Reconstructed positive synchronous runtime cohort; source bytes pinned locally."""
import pathlib as p, json, collections, shutil, hashlib, importlib.util, sys, re, concurrent.futures
D=p.Path(__file__).resolve().parent
ROOT=D/'suite'
T=D/'trusted_verify.py'
spec=importlib.util.spec_from_file_location('trusted',T)
t=importlib.util.module_from_spec(spec);spec.loader.exec_module(t)
GROUPS=['Object/defineProperty','Object/setPrototypeOf','Object/keys','Object/preventExtensions','Object/isExtensible','Object/freeze','Object/isFrozen','Object/seal','Object/isSealed','Object/getOwnPropertyNames','Array/length']+['Reflect/'+s for s in ['defineProperty','deleteProperty','get','getOwnPropertyDescriptor','getPrototypeOf','has','isExtensible','ownKeys','preventExtensions','set','setPrototypeOf','apply','construct']]+['Proxy']
def create():
 src=p.Path('/root/extraction/dataset/test262')
 assert not ROOT.exists()
 ROOT.mkdir();shutil.copytree(src/'harness',ROOT/'harness')
 tasks=[];counts=collections.Counter()
 for g in GROUPS:
  for f in sorted((src/'test/built-ins'/g).rglob('*.js')):
   rel=str(f.relative_to(src))
   if '_FIXTURE' in rel or f.name.startswith('.'):continue
   m=t.metadata(f.read_bytes()) or {};flags=set(m.get('flags',[]))
   if m.get('negative') or flags & {'async','raw','module'}:continue
   dest=ROOT/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(f,dest)
   for sc in ['default','strict mode']:
    if sc=='default' and 'onlyStrict' in flags or sc=='strict mode' and 'noStrict' in flags:continue
    tasks.append(dict(file=rel,scenario=sc,source_sha256=t.digest(dest),group=g));counts[g]+=1
 assert len(tasks)==4074,len(tasks)
 assert len({(r['file'],r['scenario']) for r in tasks})==len(tasks)
 (D/'tasks.json').write_text(json.dumps(tasks,indent=2))
 (D/'suite_manifest.json').write_text(json.dumps(dict(counts=dict(counts),suite_sha256=t.manifest(ROOT),assessor_sha256=t.digest(T),tasks_sha256=t.digest(D/'tasks.json')),indent=2))
 print('frozen',len(tasks),dict(counts),flush=True)
def run(mode,tier):
 tasks=json.loads((D/'tasks.json').read_text())
 manifest=json.loads((D/'suite_manifest.json').read_text())
 assert t.manifest(ROOT)==manifest['suite_sha256'] and t.digest(T)==manifest['assessor_sha256'] and t.digest(D/'tasks.json')==manifest['tasks_sha256']
 binary=D/('jx-'+mode);bh=t.digest(binary)
 out=D/(mode+'-'+tier+'.jsonl');work=D/(mode+'-'+tier+'-work');work.mkdir(exist_ok=True)
 orig=t.run;expected='vm' if tier=='vm-only' else 'interpreter'
 def wrapped(binary,args,timeout,work):
  r=orig(binary,['--tier='+tier,*args],timeout,work)
  r['tier_evidence']={k:re.findall(pattern,r['stderr'],re.M) for k,pattern in [('enter',r'^JX-TIER-ENTER: (\w+)\s*$'),('done',r'^JX-TIER: (\w+)\s*$'),('backend',r'^JX-BACKEND: ([^\r\n]+)$')]}
  return r
 t.run=wrapped
 def one(row):
  z=t.assess((row['file'],row['scenario']),ROOT,binary,5,work)
  assert z['source_sha256']==row['source_sha256']
  for phase in ('execution','witness','parse'):
   ev=z.get(phase,{}).get('tier_evidence',{})
   if any(x!=expected for x in ev.get('enter',[])+ev.get('done',[])) or ev.get('backend') or len(ev.get('enter',[]))>1 or len(ev.get('done',[]))>1:
    z['status']='fail';z['reason']='wrong_tier';break
  if z['status']=='pass':
   for phase in ('execution','witness'):
    e=z.get(phase,{}).get('tier_evidence',{})
    if e.get('enter')!=[expected] or e.get('done')!=[expected]:
     z['status']='unverified';z['reason']='missing_tier_evidence'
  z['group']=row['group'];return z
 counts=collections.Counter()
 with out.open('x',buffering=1) as f, concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
  for i in range(0,len(tasks),128):
   for z in pool.map(one,tasks[i:i+128]):
    f.write(json.dumps(z,ensure_ascii=True)+'\n');counts[z['status']]+=1
   print(mode,tier,sum(counts.values()),dict(counts),flush=True)
 assert t.digest(binary)==bh and t.manifest(ROOT)==manifest['suite_sha256']
 (D/(mode+'-'+tier+'-summary.json')).write_text(json.dumps(dict(counts=dict(counts),binary_sha256=bh,complete=True),indent=2))
if __name__=='__main__':
 if sys.argv[1]=='create':create()
 else:run(*sys.argv[1:])
