"""Recover JSC native semantic checks with real microtask execution,
standalone policy separation, and per-site true/false guard evidence.
"""
import pathlib,sys,json,collections,re,tempfile,subprocess
P=pathlib.Path;M=P('/mnt/temp');U=M/'jx-universal-matrix-20261126';S=U/'revision7-snapshot';sys.path[:0]=[str(S),str(S/'revision2')];import sandbox,runner as r,vendor
D=P(sys.argv[1]);B=P(sys.argv[2]);snap=P(sys.argv[3]);D.mkdir();W=D/'work';W.mkdir();pin=r.sha(B);R=vendor.S/'jsc';assert sandbox.available()
orig=sandbox.prefix
def bounded(wd,cmd,timeout):
 a=orig(wd,cmd,timeout)
 if P(str(cmd[0])).name=='jx-test262':a.insert(a.index('/usr/bin/prlimit')+1,'--as=3221225472')
 return a
sandbox.prefix=bounded
m={(x['suite'],x['file']):x for x in map(json.loads,(U/'v6-all-corpus/manifest.jsonl').open())}
candidates=[dict(x,origin='separated') for x in map(json.loads,(snap/'remaining-original-manifest.jsonl').open()) if x['suite']=='jsc-stress' and x['reason']!='fixture_or_helper']
candidates.extend(dict(m[x['suite'],x['file']],origin='previous_failure') for x in map(json.loads,(snap/'failures.jsonl').open()) if x['suite']=='jsc-stress')
with tempfile.TemporaryDirectory(dir=W) as td:
 w=P(td);w.chmod(0o777);p=r.write(w/'loop.js','print(testLoopCount);');q=sandbox.proc([R,'--useJIT=false',p],w,10);assert r.clean(q) and q['stdout'].strip().isdigit();loop=int(q['stdout'].strip())
rows=[];reasons=collections.Counter()
for x in candidates:
 p=P(x['path']);c=m[x['suite'],x['file']];a=c['ast'];assert r.sha(p)==c['source_sha256'];plan=vendor.plan_jsc(p)
 if plan['status']!='ready':why='native_plan_not_ready'
 elif any(not re.fullmatch(r'--(?:use(?:JIT|DFGJIT|FTLJIT|BaselineJIT|ConcurrentJIT)|jitPolicyScale|thresholdFor[A-Za-z0-9]+)=[A-Za-z0-9.+-]+',f) for f in plan['flags']):why='nonoptimization_native_option'
 elif c['parse_goal']!='script' or a.get('dynamic') or a.get('nondeterministic'):why='dynamic_or_environment_contract'
 elif set(a.get('hosts',[]))-{'noInline','noDFG','noFTL','neverInline','optimizeNextInvocation','testLoopCount','$vm','drainMicrotasks','ensureArrayStorage'}:why='other_host_contract'
 else:rows.append(dict(suite=x['suite'],file=x['file'],path=str(p),source_sha256=c['source_sha256'],id=c['source_sha256'][:16],origin=x['origin'],flags=plan['flags'],loop=loop));continue
 reasons[why]+=1
T=P(__file__).with_suffix('.cjs');z=subprocess.run(['node',str(T)],input=''.join(json.dumps(x)+'\n' for x in rows),text=True,stdout=subprocess.PIPE,check=True);variants={x['path']:x for x in map(json.loads,filter(None,z.stdout.split('\n')))};keys=[]
for x in rows:
 t=variants[x['path']]
 if 'plain' not in t:reasons[t['reason']]+=1;continue
 keys.append(dict(x,removed_contracts=t['removed'],guard_sites=t['sites'],microtask_host=t['drain']))
(D/'admission.json').write_text(json.dumps(dict(reviewed=len(candidates),eligible=len(keys),by_origin=dict(collections.Counter(x['origin'] for x in keys)),loop_count=loop,remaining_reasons=dict(reasons)),indent=2));print((D/'admission.json').read_text(),flush=True)
def jx(p,w,drain=False):
 e=w/'ev.json';e.unlink(missing_ok=True);q=sandbox.proc([B,'--source',p,'--evidence',e,*(['--jsc-shell'] if drain else [])],w,20);ev=json.loads(e.read_text()) if e.exists() and r.clean(q) else None;return q,ev
def native(p,w,flags):return sandbox.proc([R,*flags,p],w,20)
def counts(q,marker):
 lines=q['stdout'].splitlines();v=[l for l in lines if l.startswith(marker)]
 if len(v)!=1 or not lines or lines[-1]!=v[0]:return None,None
 try:c=json.loads(v[0][len(marker):])
 except ValueError:return None,None
 if not isinstance(c,list) or not all(isinstance(y,list) and len(y)==2 and all(type(i) is int and i>=0 for i in y) for y in c):return None,None
 return c,lines[:-1]
for label,src,want in [('pass','if(2+2!==4)throw Error("bad");',True),('fail','if(2+2!==5)throw Error("bad");',False),('dead','if(false){if(true)throw Error("bad");}',False),('policy','function f(x){return x+1;} noInline(f); if(f(testLoopCount)!==101)throw Error("bad");',loop==100),('async','var x=0;Promise.resolve().then(()=>x=42);drainMicrotasks();if(x!==42)throw Error("bad");',True)]:
 with tempfile.TemporaryDirectory(dir=W) as td:
  w=P(td);w.chmod(0o777);p=r.write(w/'control.js',src);t=json.loads(subprocess.run(['node',str(T)],input=json.dumps(dict(path=str(p),id=label,loop=loop))+'\n',text=True,stdout=subprocess.PIPE,check=True).stdout);assert 'instr' in t,t;q=r.write(w/'instrumented.js',t['instr']);n=native(q,w,['--useJIT=false']);j,e=jx(q,w,t['drain']);cn,on=counts(n,t['marker']);cj,oj=counts(j,t['marker']);got=r.clean(n) and r.clean(j) and r.native_verdict(e)[0]=='observed_pass' and cn==cj and cn is not None and sum(map(sum,cn))>0;assert got==want,(label,n,j,e,cn,cj)
print('Five per-site/async controls passed',flush=True)
def run(x):
 t=variants[x['path']];p=P(x['path']);z=dict(x,binary_sha256=pin,original_jit_certification=False)
 with tempfile.TemporaryDirectory(dir=W) as td:
  w=P(td);w.chmod(0o777);plain=r.write(w/'portable.js',t['plain']);ins=r.write(w/'instrumented.js',t['instr']);z.update(projection_sha256=r.sha(plain),instrumented_sha256=r.sha(ins));n=native(p,w,x['flags']);np=native(plain,w,['--useJIT=false']);ni=native(ins,w,['--useJIT=false']);j,e=jx(plain,w,t['drain']);ji,ei=jx(ins,w,t['drain']);cn,on=counts(ni,t['marker']);cj,oj=counts(ji,t['marker']);z.update(native_original=n,native_portable=np,native_instrumented=ni,jx_portable=j,jx_instrumented=ji,evidence=e,instrumented_evidence=ei,native_sites=cn,jx_sites=cj)
  if not all(r.clean(q) for q in (n,np,ni)) or n['stdout']!=np['stdout'] or cn is None or len(cn)!=len(t['sites']) or sum(map(sum,cn))==0 or on!=np['stdout'].splitlines() or re.search(r'(?:unknown|unrecognized|invalid|unsupported) (?:command line )?(?:option|flag)',n['stderr'],re.I):reason='reference_or_projection_contract_failed'
  elif not r.clean(j) or r.native_verdict(e)[0]!='observed_pass':reason='jx_original_semantics_failed'
  elif not r.clean(ji) or r.native_verdict(ei)[0]!='observed_pass':reason='jx_instrumented_semantics_failed'
  elif j['stdout']!=np['stdout'] or cj!=cn or oj!=on:reason='semantic_site_or_output_mismatch'
  else:reason='native_original_and_derived_guard_outcomes_match'
  return dict(z,verdict='PASS' if reason=='native_original_and_derived_guard_outcomes_match' else 'FAIL',reason=reason)
# Interleave new cases and previous failures.
a=[x for x in keys if x['origin']=='previous_failure'];b=[x for x in keys if x['origin']=='separated'];keys=[]
for i in range(max(len(a),len(b))):
 if i<len(a):keys.append(a[i])
 if i<len(b):keys.append(b[i])
(D/'manifest.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in keys));c=collections.Counter();reasons=collections.Counter()
def report(done=False):
 z=dict(expected=len(keys),completed=sum(c.values()),complete=done,counts=dict(c),reasons=dict(reasons),binary_sha256=pin);p=D/'summary.tmp';p.write_text(json.dumps(z,indent=2));p.replace(D/'summary.json')
report()
with (D/'results.jsonl').open('x',buffering=1) as f:
 for x in keys:
  z=run(x);f.write(json.dumps(z)+'\n');c[z['verdict']]+=1;reasons[z['reason']]+=1
  if sum(c.values())%10==0:report();print(dict(c),flush=True)
assert r.sha(B)==pin
report(True);print((D/'summary.json').read_text(),flush=True)
