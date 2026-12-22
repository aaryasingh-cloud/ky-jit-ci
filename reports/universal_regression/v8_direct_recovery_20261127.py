"""Original V8 tests with real mjsunit closures and implemented host APIs.
No optimization-state emulation; native flags are applied only to native d8.
"""
import pathlib,sys,json,collections,re,tempfile,hashlib
P=pathlib.Path;M=P('/mnt/temp');U=M/'jx-universal-matrix-20261126';S=U/'revision7-snapshot';sys.path[:0]=[str(S),str(S/'revision2')];import sandbox,runner as r,vendor
D=P(sys.argv[1]);B=P(sys.argv[2]);snap=P(sys.argv[3]);D.mkdir();W=D/'work';W.mkdir();pin=r.sha(B);assert sandbox.available()
orig=sandbox.prefix
def bounded(wd,cmd,timeout):
 a=orig(wd,cmd,timeout)
 if P(str(cmd[0])).name=='jx-test262':a.insert(a.index('/usr/bin/prlimit')+1,'--as=3221225472')
 return a
sandbox.prefix=bounded
root=sandbox.EXT/'v8';H=root/'test/mjsunit/mjsunit.js';V=vendor.S/'v8';m={(x['suite'],x['file']):x for x in map(json.loads,(U/'v6-all-corpus/manifest.jsonl').open())}
candidates=[dict(x,origin='separated') for x in map(json.loads,(snap/'remaining-original-manifest.jsonl').open()) if x['suite']=='v8-mjsunit' and x['reason']!='fixture_or_helper']
candidates.extend(dict(m[x['suite'],x['file']],origin='previous_failure') for x in map(json.loads,(snap/'failures.jsonl').open()) if x['suite']=='v8-mjsunit')
intrinsic=re.compile(r'%\s*([A-Za-z_$][\w$]*)\s*\(');supported={'ArrayBufferDetach','PerformMicrotaskCheckpoint','Is64Bit'}
blocked=re.compile(r'\b(?:assertOptimized|assertUnoptimized|assertMaglevved|assertTurbofan|isOptimized|isUnoptimized|isMaglevved|isTurboFanned|optimizationStatus|getOptimizationStatus|WebAssembly|wasmEvalText|Realm|Worker|gc|gczeal|oomTest|load|readbuffer|readFile|read|quit|exit|setTimeout|setInterval|SharedArrayBuffer|Atomics|HermesInternal|Sandbox|externalizeString)\b')
d8call=re.compile(r'\bd8\s*\.\s*file\s*\.\s*execute\s*\(\s*(["\x27])([^"\x27\\\r\n]+)\1\s*\)')
# Validate each literal, recursive file load before any execution.
def inspect(p,seen):
 if p in seen:return None
 seen.add(p)
 if not p.is_file() or not p.resolve().is_relative_to(root/'test'):return 'missing_or_outside_dependency'
 if p==H:return None
 if p.stat().st_size>4*1024*1024:return 'large_dependency'
 t=p.read_text(errors='replace')
 if blocked.search(t):return 'vendor_private_or_special_host'
 if set(intrinsic.findall(t))-supported:return 'unsupported_intrinsic'
 calls=list(d8call.finditer(t))
 if re.search(r'\bd8\b',d8call.sub('',t)):return 'nonliteral_or_other_d8_contract'
 for match in calls:
  dep=(root/match[2]).resolve();why=inspect(dep,seen)
  if why:return why
 return None
rows=[];reasons=collections.Counter()
for x in candidates:
 p=P(x['path']);c=m[x['suite'],x['file']];a=c['ast'];assert r.sha(p)==c['source_sha256'];plan=vendor.plan_v8(p)
 if plan['status']!='ready':why='native_plan_not_ready'
 elif any(f.startswith(('--harmony','--js-','--experimental','--no-experimental','--wasm','--no-wasm','--liftoff','--no-liftoff','--expose-gc','--no-expose-gc')) for f in plan['flags']):why='feature_or_gc_flags'
 elif c['parse_goal'] not in ('script','unknown') or a.get('dynamic') or a.get('nondeterministic'):why='dynamic_or_environment_contract'
 elif set(a.get('hosts',[]))-{'d8','console'}:why='other_host_contract'
 else:
  seen=set();why=inspect(p,seen)
  if not why:
   for f in plan['dependencies']:
    why=inspect(P(f),seen)
    if why:break
  t=p.read_text(errors='replace')
  if not why and a.get('async') and 'PerformMicrotaskCheckpoint' not in intrinsic.findall(t):why='async_completion_not_explicit'
  if not why and not (a.get('asserts') or a.get('printing') or re.search(r'\b(?:assert\w+|print)\s*\(',t)):why='no_explicit_check_or_output'
  if not why:
   rows.append(dict(suite=x['suite'],file=x['file'],path=str(p),source_sha256=c['source_sha256'],origin=x['origin'],flags=plan['flags'],dependencies=plan['dependencies'],dependency_sha256={str(f):r.sha(f) for f in seen}));continue
 reasons[why]+=1
(D/'admission.json').write_text(json.dumps(dict(reviewed=len(candidates),eligible=len(rows),by_origin=dict(collections.Counter(x['origin'] for x in rows)),remaining_reasons=dict(reasons)),indent=2));print((D/'admission.json').read_text(),flush=True)
def jx(p,w,headers,natives,base=root):
 e=w/'ev.json';e.unlink(missing_ok=True)
 q=sandbox.proc([B,'--source',p,'--evidence',e,'--d8-shell-root',base,*(['--d8-native-syntax'] if natives else []),*[z for f in headers for z in ('--include',f)]],w,20)
 ev=json.loads(e.read_text()) if e.exists() and r.clean(q) else None;return q,ev
# Test actual closure capture and supported intrinsic behavior.
C=D/'control-suite';(C/'test/mjsunit').mkdir(parents=True);(C/'test/mjsunit/dep.js').write_text('var a=42;');controls=[]
for name,t,want,nat in [('assert','assertEquals(42,6*7);',True,False),('false','assertEquals(41,6*7);',False,False),('dead','if(false)assertEquals(42,6*7);',False,False),('load','d8.file.execute("test/mjsunit/dep.js");assertEquals(42,a);',True,False),('detach','let b=new ArrayBuffer(4);%ArrayBufferDetach(b);assertEquals(0,b.byteLength);',True,True)]:
 p=C/'test/mjsunit'/f'{name}.js';p.write_text(t)
 with tempfile.TemporaryDirectory(dir=W) as td:
  w=P(td);w.chmod(0o777);q,e=jx(p,w,[H],nat,C);got=r.native_verdict(e)[0]=='observed_pass' and e.get('assertions_entered',0)>0;assert got==want,(name,q,e);controls.append(dict(name=name,expected=want,actual=got,evidence=e))
(D/'controls.json').write_text(json.dumps(controls,indent=2));print('Five controls passed',flush=True)
def run(x):
 p=P(x['path']);assert all(r.sha(P(f))==h for f,h in x['dependency_sha256'].items());z=dict(x,binary_sha256=pin,original_jit_certification=False)
 with tempfile.TemporaryDirectory(dir=W) as td:
  w=P(td);w.chmod(0o777);(w/'test').symlink_to(root/'test',target_is_directory=True)
  n=sandbox.proc([V,*x['flags'],*x['dependencies'],p],w,20);q,e=jx(p,w,x['dependencies'],'--allow-natives-syntax' in x['flags']);z.update(native=n,process=q,evidence=e)
  if not r.clean(n) or re.search(r'(?:unknown|unrecognized|invalid|unsupported) (?:command line )?(?:option|flag)|ignoring (?:unknown )?(?:option|flag)',n['stderr'],re.I):reason='reference_contract_failed'
  elif r.native_verdict(e)[0]!='observed_pass' or not r.clean(q):reason='jx_runtime_or_resource_failure'
  elif q['stdout']!=n['stdout']:reason='reference_output_mismatch'
  elif not e['assertions_entered'] and not n['stdout']:reason='no_actual_assertion_or_transcript'
  else:reason='real_mjsunit_assertions_or_native_transcript'
  return dict(z,verdict='PASS' if reason=='real_mjsunit_assertions_or_native_transcript' else 'FAIL',reason=reason)
rows.sort(key=lambda x:(x['origin']!='previous_failure',x['file']));(D/'manifest.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows));counts=collections.Counter();reasons=collections.Counter()
def report(done=False):
 t=D/'summary.tmp';t.write_text(json.dumps(dict(expected=len(rows),completed=sum(counts.values()),complete=done,counts=dict(counts),reasons=dict(reasons),binary_sha256=pin),indent=2));t.replace(D/'summary.json')
report()
with (D/'results.jsonl').open('x',buffering=1) as f:
 for x in rows:
  z=run(x);f.write(json.dumps(z)+'\n');counts[z['verdict']]+=1;reasons[z['reason']]+=1
  if sum(counts.values())%10==0:report();print(dict(counts),flush=True)
assert r.sha(B)==pin
report(True);print((D/'summary.json').read_text(),flush=True)
