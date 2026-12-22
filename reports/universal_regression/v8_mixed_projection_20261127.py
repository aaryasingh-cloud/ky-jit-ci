"""Mixed V8 tests: derived portable semantics, original vendor assertion certification kept separate."""
import pathlib,sys,json,collections,tempfile,subprocess,re,concurrent.futures as cf
P=pathlib.Path;U=P('/mnt/temp/jx-universal-matrix-20261126');S=U/'revision7-snapshot';sys.path[:0]=[str(S),str(S/'revision2')];import sandbox,runner as r,vendor
D=P(sys.argv[1]);D.mkdir(exist_ok=True);W=D/'work';W.mkdir(exist_ok=True);B=P(sys.argv[2]);pin=r.sha(B);old=P('/mnt/temp/jx-executable-corpus-20261127');assert sandbox.available()
orig_prefix=sandbox.prefix
def bounded_prefix(wd,cmd,timeout):
 a=orig_prefix(wd,cmd,timeout)
 if P(str(cmd[0])).name=='jx-test262':a.insert(a.index('/usr/bin/prlimit')+1,'--as=3221225472')
 return a
sandbox.prefix=bounded_prefix
root=sandbox.EXT/'v8';H=root/'test/mjsunit/mjsunit.js';V=vendor.S/'v8';allrows=[x for x in map(json.loads,(P(sys.argv[3])/'remaining-original-manifest.jsonl').open()) if x['suite']=='v8-mjsunit' and x['reason']!='fixture_or_helper'];covered={(x['suite'],x['file']) for x in map(json.loads,(P('/mnt/temp/jx-v8-direct-recovery-20261127')/'manifest.jsonl').open())};allrows=[x for x in allrows if (x['suite'],x['file']) not in covered];rows=[];reasons=collections.Counter()
for x in allrows:
 p=P(x['path']);assert r.sha(p)==x['source_sha256'];plan=vendor.plan_v8(p)
 if plan['status']!='ready':reasons['native_plan_not_ready']+=1;continue
 if plan['dependencies']!=[str(H)]:reasons['nonstandard_dependency_contract']+=1;continue
 # Keep only optimization policy flags; no proposed-language feature flags.
 if any(f.startswith(('--harmony','--js-','--experimental','--no-experimental','--wasm','--no-wasm','--liftoff','--no-liftoff')) for f in plan['flags']):reasons['language_or_wasm_flags']+=1;continue
 rows.append(dict(x,id=x['source_sha256'][:16],flags=plan['flags']))
trans=subprocess.run(['node',str(P(__file__).with_suffix('.cjs'))],input=''.join(json.dumps(x)+'\n' for x in rows),text=True,stdout=subprocess.PIPE,check=True);variants={x['path']:x for x in map(json.loads,filter(None,trans.stdout.split('\n')))};assert len(variants)==len(rows)
keys=[]
for x in rows:
 t=variants[x['path']]
 if 'plain' not in t:reasons[t['reason']]+=1;continue
 keys.append(dict(x,removed_contracts=t['removed'],assertion_sites=t['sites']))
admission=dict(original_candidates=len(allrows),preselected=len(rows),portable_candidates=len(keys),remaining_reasons=dict(reasons));(D/'admission.json').write_text(json.dumps(admission,indent=2));print('Admission',len(allrows),len(rows),len(keys),flush=True)
def proc(p,w,flags=None):return sandbox.proc([V,*(flags if flags is not None else ['--jitless']),H,p],w,15)
def jx(p,w):
 ev=w/'evidence.json';ev.unlink(missing_ok=True);q=sandbox.proc([B,'--source',p,'--evidence',ev,'--include',H],w,15);e=json.loads(ev.read_text()) if ev.exists() and r.clean(q) else None;return q,e
def count(q,marker):
 lines=q['stdout'].splitlines();v=[i for i in lines if i.startswith(marker)]
 if len(v)!=1 or not lines or lines[-1]!=v[0]:return None,None
 try:counts=json.loads(v[0][len(marker):])
 except ValueError:return None,None
 if not isinstance(counts,list) or any(type(i) is not int or i<0 for i in counts):return None,None
 return counts,lines[:-1]
def run(x):
 t=variants[x['path']];p=P(x['path']);z=dict(x,binary_sha256=pin,original_jit_certification=False)
 with tempfile.TemporaryDirectory(dir=W) as td:
  w=P(td);w.chmod(0o777);plain=r.write(w/'portable.js',t['plain']);ins=r.write(w/'instrumented.js',t['instr']);z.update(projection_sha256=r.sha(plain),instrumented_sha256=r.sha(ins));n=proc(p,w,x['flags']);np=proc(plain,w);ni=proc(ins,w);j,e=jx(plain,w);ji,ei=jx(ins,w);cn,on=count(ni,t['marker']);cj,oj=count(ji,t['marker']);z.update(native_original=n,native_portable=np,native_instrumented=ni,jx_portable=j,jx_instrumented=ji,evidence=e,instrumented_evidence=ei,native_checks=cn,jx_checks=cj)
  if not all(r.clean(q) for q in (n,np,ni)) or n['stdout']!=np['stdout'] or cn is None or len(cn)!=len(x['assertion_sites']) or sum(cn)==0 or on!=np['stdout'].splitlines() or re.search(r'(?:unknown|unrecognized|invalid|unsupported) (?:command line )?(?:option|flag)|ignoring (?:unknown )?(?:option|flag)',n['stderr'],re.I):reason='reference_or_projection_contract_failed'
  elif not r.clean(j) or r.native_verdict(e)[0]!='observed_pass':reason='portable_jx_execution_failed'
  elif not r.clean(ji) or r.native_verdict(ei)[0]!='observed_pass':reason='instrumented_jx_execution_failed'
  elif j['stdout']!=np['stdout'] or cj!=cn or oj!=on:reason='output_or_assertion_count_mismatch'
  else:reason='original_and_derived_semantic_site_counts_match'
  return dict(z,verdict='PASS' if reason=='original_and_derived_semantic_site_counts_match' else 'FAIL',reason=reason)
# Calibration verifies bad or unreachable assertions cannot pass. Also
# confirm native optimization queries and value-producing intrinsics reject.
for label,src,want in [('pass','function f(){return 4;} %PrepareFunctionForOptimization(f); assertEquals(4,f());',True),('fail','function f(){return 4;} %PrepareFunctionForOptimization(f); assertEquals(5,f());',False),('dead','function f(){return 4;} %PrepareFunctionForOptimization(f); if(false)assertEquals(4,f());',False),('vendor_only','function f(){} %PrepareFunctionForOptimization(f); assertOptimized(f);',None),('mixed','function f(){return 4;} %PrepareFunctionForOptimization(f); assertOptimized(f); assertEquals(4,f());',True),('mixed_condition','function f(){return 4;} %PrepareFunctionForOptimization(f); assertTrue(%HaveSameMap(f,f)&&f()===4);',None)]:
 with tempfile.TemporaryDirectory(dir=W) as td:
  w=P(td);w.chmod(0o777);p=r.write(w/'control.js',src);t=json.loads(subprocess.run(['node',str(P(__file__).with_suffix('.cjs'))],input=json.dumps(dict(path=str(p),id=label))+'\n',text=True,stdout=subprocess.PIPE,check=True).stdout)
  if want is None:assert 'plain' not in t,t;continue
  assert 'plain' in t,t;q=r.write(w/'instrumented.js',t['instr']);n=proc(q,w);j,e=jx(q,w);cn,_=count(n,t['marker']);cj,_=count(j,t['marker']);got=r.clean(n) and r.clean(j) and r.native_verdict(e)[0]=='observed_pass' and cn==cj and cn is not None and sum(cn)>0;assert got==want,(label,n,j,e)
print('Six projection controls passed',flush=True)
if len(sys.argv)>4:keys=keys[:int(sys.argv[4])]
(D/'manifest.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in keys));counts=collections.Counter();reasons=collections.Counter()
with (D/'results.jsonl').open('x',buffering=1) as f,cf.ThreadPoolExecutor(max_workers=1) as pool:
 for z in pool.map(run,keys):
  f.write(json.dumps(z)+'\n');counts[z['verdict']]+=1;reasons[z['reason']]+=1
  if sum(counts.values())%10==0:print(dict(counts),dict(reasons),flush=True)
assert r.sha(B)==pin
(D/'summary.json').write_text(json.dumps(dict(expected=len(keys),executed=sum(counts.values()),counts=dict(counts),reasons=dict(reasons),binary_sha256=pin),indent=2));print((D/'summary.json').read_text(),flush=True)
