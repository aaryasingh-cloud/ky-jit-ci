"""Re-execute every original test blocked by the shared SM harness boundary.
Use the upstream source and original native results, not a synthetic assertion substitute.
"""
import pathlib,sys,json,collections,concurrent.futures as cf,tempfile,re,os
P=pathlib.Path;U=P('/mnt/temp/jx-universal-matrix-20261126');S=U/'revision7-snapshot'
sys.path[:0]=[str(S),str(S/'revision2')]
import runner as r,sandbox
D=P(sys.argv[1]);W=D/'work';W.mkdir();B=P(sys.argv[2]);pin=r.sha(B);OLD=P('/mnt/temp/jx-array-join-cycle-20261126/jx-test262')
src=sandbox.EXT/'spidermonkey/js/src';root=src/'jit-test';assert sandbox.available()
m={(x['suite'],x['file']):x for x in map(json.loads,(U/'v6-all-corpus/manifest.jsonl').open())}
v={x['file']:x for x in map(json.loads,(U/'v2-native-vendor/results.jsonl').open())}
plan={x['file']:x for x in map(json.loads,(U/'v2-native-vendor/manifest.jsonl').open())}
blocked=list(map(json.loads,(D/'blocked-before.jsonl').open()))
append=re.search(r'var appendToActual = function\(s\) \{\s*actual \+= s \+ \x27,\x27;\s*\}',(root/'lib/prologue.js').read_text()).group(0)
def run(p,bin,base,w,headers=(),module=False,tag=''):
 e=w/('ev-'+tag+'.json')
 q=sandbox.proc([bin,'--source',p,'--sm-shell-root',base,'--evidence',e,*[a for f in headers for a in ('--include',f)],*(['--module'] if module else [])],w,20)
 ev=None
 if r.clean(q) and e.is_file():
  try:ev=json.loads(e.read_text())
  except ValueError:pass
 st,reason=r.native_verdict(ev)
 return dict(status=st,reason=reason,evidence=ev,process=q)
# Explicitly verify the real cross-directory helper loads and negative assertions still fail.
C=D/'control-suite';C.mkdir();(C/'jit-test/lib').mkdir(parents=True);(C/'tests/non262').mkdir(parents=True)
(C/'tests/non262/shell.js').write_text('function sharedAssert(x){if(!x)throw new Error("shared assertion failed");} var sharedValue=42;')
(C/'jit-test/lib/non262.js').write_text('loadRelativeToScript("../../tests/non262/shell.js");')
(C/'jit-test/lib/fixture.js').write_text('load(libdir+"non262.js");')
(C/'outside.js').write_text('throw Error("outside permitted roots executed");')
controls=[]
for name,body,want in [
 ('positive','load(libdir+"fixture.js");sharedAssert(sharedValue===42);print("shared-ok");',True),
 ('negative','load(libdir+"fixture.js");sharedAssert(sharedValue===41);',False),
 ('escape','var denied=false;try{load(libdir+"../../outside.js")}catch(e){denied=true}if(!denied)throw Error("escape");print("denied");',True),
 ('real-harness','load(libdir+"fixture.js");sharedAssert(typeof sharedAssert==="function");print("checked");',True)]:
 p=C/'jit-test'/f'{name}.js';p.write_text(body)
 with tempfile.TemporaryDirectory(dir=W) as td:
  w=P(td);w.chmod(0o777);x=run(p,B,C,w,tag=name)
  controls.append(dict(name=name,want=want,result=x))
  assert (x['status']=='observed_pass')==want,(name,x)
(D/'controls.json').write_text(json.dumps(controls,indent=2))
print('Four shared harness controls passed',flush=True)
# All 835 cases, with their original byte-identical script and helper dependencies.
def test(old):
 k=old['suite'],old['file'];c=m[k];p=P(c['path']);assert r.sha(p)==c['source_sha256']==old['source_sha256']
 o=v.get(str(p));vm=plan.get(str(p),{});a=c['ast']
 with tempfile.TemporaryDirectory(dir=W) as td:
  w=P(td);w.chmod(0o777)
  hs=[r.write(w/'assert.js',(S/'assert_eq.js').read_text()),r.write(w/'append.js',append+'\n')]
  missing=[]
  for i,n in enumerate(vm.get('dependencies',[])):
   f=P(n)
   if f.name=='prologue.js':continue
   if not f.is_file():missing.append(str(f));continue
   if vm.get('dependency_sha256',{}).get(str(f)):assert r.sha(f)==vm['dependency_sha256'][str(f)]
   hs.append(f)
  q=run(p,B,src,w,hs,c['parse_goal']=='module' or bool(vm.get('module')),tag='new')
  ev=q['evidence'] or {};diag=ev.get('diagnostic') or '';status=q['status'];reason=q['reason']
  native_good=bool(o and o.get('results') and all(z['status']=='native_observed_pass' for z in o['results']))
  outputs={z['process']['stdout'] for z in o['results']} if native_good else set()
  flags=vm.get('flags') or any(z.get('flags') for z in vm.get('variants',[]))
  specialized=bool(vm.get('skip_condition') or vm.get('expected_exit') or vm.get('expected_error') or any(z.get('skip_condition') for z in vm.get('variants',[])))
  supported={'libdir','scriptdir','platform','load','loadRelativeToScript','read','readRelativeToScript','snarf','drainJobQueue','assertDeepEq','assertEqArray'}
  other=set(a.get('hosts',[]))-supported
  if status=='observed_pass':
   if ev.get('unsupported_host_calls') or ev.get('queued_jobs') or ev.get('unhandled_rejections') or missing:
    status,reason='unverified','incomplete_or_unsupported_runtime'
   elif not native_good or len(outputs)!=1 or specialized or flags or other or a.get('nondeterministic') or a.get('dynamic'):
    status,reason='unverified','original_contract_not_corroborated'
   elif q['process']['stdout']!=next(iter(outputs)):
    status,reason='fail','native_reference_output_mismatch'
   elif ev.get('assertions_entered',0)>0:
    status,reason='pass','actual_assertion_and_reference_output'
   else:
    status,reason='observed_pass','completed_self_checks_without_assertion_counter'
  elif status=='fail':
   if not native_good or specialized:status,reason='unverified','native_contract_not_corroborated'
   elif "can't open ../../tests/non262/shell.js" in diag:reason='shared_harness_still_blocked'
   else:reason='original_case_runtime_failure'
  elif q['process']['timeout']:reason='resource_budget_timeout'
  return dict(suite=k[0],file=k[1],source_sha256=c['source_sha256'],before=old['status'],status=status,reason=reason,evidence=ev,process=q['process'],shared_loader_error_resolved="can't open ../../tests/non262/shell.js" not in diag,original_jit_certification=False,other_hosts=sorted(other))
counts=collections.Counter();trans=collections.Counter();reasons=collections.Counter();resolved=0
def report(done=False):
 t=D/'summary.tmp';t.write_text(json.dumps(dict(expected=len(blocked),completed=sum(counts.values()),complete=done,counts=dict(counts),transitions=dict(trans),reasons=dict(reasons),shared_loader_error_resolved=resolved,binary_sha256=pin),indent=2));t.replace(D/'summary.json')
report()
with (D/'results.jsonl').open('x',buffering=1) as f,cf.ThreadPoolExecutor(max_workers=3) as pool:
 for x in pool.map(test,blocked):
  counts[x['status']]+=1;trans[x['before']+'->'+x['status']]+=1;reasons[x['reason']]+=1;resolved+=int(x['shared_loader_error_resolved']);f.write(json.dumps(x)+'\n')
  if sum(counts.values())%10==0:report()
assert r.sha(B)==pin
report(True)
