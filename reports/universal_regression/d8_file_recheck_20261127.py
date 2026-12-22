"""Real d8.file.execute shell support. Execute original sources with upstream
mjsunit and native d8, without pretending to implement V8 intrinsics or Wasm."""
import pathlib,sys,json,collections,concurrent.futures as cf,tempfile,re
P=pathlib.Path;U=P('/mnt/temp/jx-universal-matrix-20261126');S=U/'revision7-snapshot';sys.path[:0]=[str(S),str(S/'revision2')]
import runner as r,sandbox,vendor
D=P(sys.argv[1]);B=P(sys.argv[2]);W=D/'work';W.mkdir();pin=r.sha(B)
root=sandbox.EXT/'v8';d8=vendor.S/'v8';h=root/'test/mjsunit/mjsunit.js';assert sandbox.available()
m={(x['suite'],x['file']):x for x in map(json.loads,(U/'v6-all-corpus/manifest.jsonl').open())}
old=[x for x in map(json.loads,open('/mnt/temp/jx-full-external-runtime-v2-20261126/results.jsonl')) if x['suite']=='v8-mjsunit' and x['status'] in ('unsupported','unverified') and 'd8' in x['host_dependencies']]
C=D/'control-suite';(C/'test/mjsunit').mkdir(parents=True)
(C/'test/mjsunit/dep.js').write_text('var loaded=41; function f(){return ++loaded;}')
(C/'outside.js').write_text('throw Error("outside root ran")')
def jx(p,w,base,headers=(),enabled=True):
 e=w/'ev.json';q=sandbox.proc([B,'--source',p,'--evidence',e,*[v for f in headers for v in ('--include',f)],*(['--d8-shell-root',base] if enabled else [])],w,25)
 ev=json.loads(e.read_text()) if r.clean(q) and e.is_file() else None
 return q,ev,r.native_verdict(ev)[0]
controls=[]
for name,source,want,enabled in [
 ('load','d8.file.execute("test/mjsunit/dep.js");if(f()!==42)throw Error("bad");print("ok");','observed_pass',True),
 ('throws','d8.file.execute("test/mjsunit/dep.js");if(f()!==43)throw Error("bad");','fail',True),
 ('escape','var denied=false;try{d8.file.execute("outside.js")}catch(e){denied=true}if(!denied)throw Error("escape");print("denied");','observed_pass',True),
 ('disabled','d8.file.execute("test/mjsunit/dep.js");','fail',False)]:
 p=C/'test/mjsunit'/f'{name}.js';p.write_text(source)
 with tempfile.TemporaryDirectory(dir=W) as td:
  w=P(td);w.chmod(0o777);q,e,st=jx(p,w,C,enabled=enabled);controls.append(dict(name=name,status=st,process=q,evidence=e));assert st==want,(name,q,e)
(D/'controls.json').write_text(json.dumps(controls,indent=2))
print('Four d8 file loader controls passed',flush=True)
def run(x):
 k=x['suite'],x['file'];c=m[k];p=P(c['path']);assert r.sha(p)==c['source_sha256']==x['source_sha256']
 plan=vendor.plan_v8(p);a=c['ast'];z=dict(suite=k[0],file=k[1],source_sha256=c['source_sha256'],before=x['status'],status='unverified',reason='unclassified',original_jit_certification=False)
 text=p.read_text(errors='replace')
 deps=[P(f) for f in plan.get('dependencies',[])] if plan['status']=='ready' else ([] if re.search(r'^// NO HARNESS$',text,re.M) else [h])
 # If declared dependencies are unresolved, do not award pass.
 with tempfile.TemporaryDirectory(dir=W) as td:
  w=P(td);w.chmod(0o777);(w/'test').symlink_to(root/'test',target_is_directory=True)
  q,ev,st=jx(p,w,root,deps)
  z.update(process=q,evidence=ev,metadata=plan.get('flags',[]))
  diag=(ev or {}).get('diagnostic') or ''
  if plan['status']!='ready':
   z.update(status='unsupported' if x['status']=='unsupported' else 'unverified',reason='original_vendor_contract_not_admitted');return z
  n=sandbox.proc(plan['cmd'],w,25);z['reference']=n
  if q['timeout'] or n['timeout']:z['reason']='resource_budget_timeout';return z
  if not r.clean(n):z['reason']='native_reference_not_passed';return z
  other=set(a.get('hosts',[]))-{'d8','console'}
  # Only d8.file.execute is implemented. The presence of another d8 API
  # or engine-specific flags blocks original-contract pass credit.
  calls=set(re.findall(r'\bd8\s*\.\s*(\w+(?:\s*\.\s*\w+)?)',text))
  extra={re.sub(r'\s+','',v) for v in calls}-{'file.execute'}
  if other or extra or plan.get('flags') or a.get('dynamic') or a.get('async') or a.get('nondeterministic'):
   z.update(status='unsupported',reason='remaining_vendor_or_async_contract',remaining_hosts=sorted(other),other_d8=sorted(extra));return z
  if st=='fail':
   if 'WebAssembly' in diag or 'unexpected token `%`' in diag or re.search(r'ReferenceError: (?:gc|Realm|Worker|quit|load) is not defined',diag):
    z.update(status='unsupported',reason='remaining_runtime_host_missing')
   else:z.update(status='fail',reason='runtime_error_against_native_pass')
  elif st=='observed_pass':
   if q['stdout']!=n['stdout']:z.update(status='fail',reason='native_reference_output_mismatch')
   elif ev['assertions_entered']>0:z.update(status='pass',reason='executed_original_assertions_and_native_output_match')
   else:z.update(status='observed_pass',reason='native_output_match_without_counted_assertion')
  else:z['reason']=st
  return z
counts=collections.Counter();trans=collections.Counter();reasons=collections.Counter()
def report(done=False):
 t=D/'summary.tmp';t.write_text(json.dumps(dict(expected=len(old),completed=sum(counts.values()),complete=done,counts=dict(counts),transitions=dict(trans),reasons=dict(reasons),binary_sha256=pin),indent=2));t.replace(D/'summary.json')
report()
with (D/'results.jsonl').open('x',buffering=1) as f,cf.ThreadPoolExecutor(max_workers=4) as pool:
 for z in pool.map(run,old):
  counts[z['status']]+=1;trans[z['before']+'->'+z['status']]+=1;reasons[z['reason']]+=1;f.write(json.dumps(z)+'\n')
  if sum(counts.values())%10==0:report()
assert r.sha(B)==pin
report(True)
