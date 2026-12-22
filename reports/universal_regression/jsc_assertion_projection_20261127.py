"""Recover portable JSC checks; no vendor-tier certification or pass by exit alone."""
import pathlib,sys,json,collections,re,tempfile,subprocess,concurrent.futures as cf,hashlib
P=pathlib.Path;U=P('/mnt/temp/jx-universal-matrix-20261126');S=U/'revision7-snapshot';sys.path[:0]=[str(S),str(S/'revision2')];import sandbox,runner as r,vendor
# Avoid global OOM kills without changing the frozen sandbox for other lanes.
_original_prefix=sandbox.prefix
def bounded_prefix(wd,cmd,timeout):
 a=_original_prefix(wd,cmd,timeout)
 if P(str(cmd[0])).name=='jx-test262':a.insert(a.index('/usr/bin/prlimit')+1,'--as=3221225472')
 return a
sandbox.prefix=bounded_prefix
D=P(sys.argv[1]);D.mkdir(exist_ok=True);W=D/'work';W.mkdir(exist_ok=True);B=P(sys.argv[2]);pin=r.sha(B);old=P('/mnt/temp/jx-executable-corpus-20261127');assert sandbox.available()
m={(x['suite'],x['file']):x for x in map(json.loads,(U/'v6-all-corpus/manifest.jsonl').open())};policy={'noInline','noDFG','noFTL','testLoopCount'};R=vendor.S/'jsc';policyfile=U/'revision6-jsc-snapshot/revision6/jsc-reference-policy.js'
previous=[x for x in map(json.loads,(old/'results.jsonl').open()) if x['reason']=='corroborated_completion_assertion_count_unavailable'];separated=[x for x in map(json.loads,(old/'separated-corpus.jsonl').open()) if x['suite']=='jsc-stress' and x['reason']!='fixture_or_helper'];rows=[]
if D.name=='jx-jsc-original-supplement-20261127':
 covered={(x['suite'],x['file']) for x in map(json.loads,(P('/mnt/temp/jx-jsc-assertion-guards-v3-20261127')/'manifest.jsonl').open())}
 previous=[dict(x,verdict='PENDING') for x in map(json.loads,(old/'executable-manifest.jsonl').open()) if x['suite']=='jsc-stress' and (x['suite'],x['file']) not in covered];separated=[]
for x in previous+separated:
 c=m[x['suite'],x['file']];a=c['ast'];p=P(c['path']);assert r.sha(p)==c['source_sha256'];plan=vendor.plan_jsc(p)
 if plan['status']!='ready' or plan.get('flags') or c['parse_goal']!='script' or set(a.get('hosts',[]))-policy or any(a.get(k) for k in ('async','dynamic','nondeterministic')):continue
 rows.append(dict(suite=c['suite'],file=c['file'],path=str(p),source_sha256=c['source_sha256'],id=c['source_sha256'][:16],origin='counter_failure' if 'verdict' in x else 'separated',policy=sorted(set(a.get('hosts',[]))&policy)))
# Parse all candidates now, without evaluating their source.
trans=subprocess.run(['node',str(P(__file__).with_suffix('.cjs'))],input=''.join(json.dumps(x)+'\n' for x in rows),text=True,stdout=subprocess.PIPE,check=True)
variants={x['path']:x for x in map(json.loads,filter(None,trans.stdout.split('\n')))};eligible=[x for x in rows if variants[x['path']].get('guards')];(D/'admission.json').write_text(json.dumps(dict(candidates=len(rows),instrumentable=len(eligible),by_origin=dict(collections.Counter(x['origin'] for x in eligible))),indent=2));print((D/'admission.json').read_text(),flush=True)
# Do not use native JIT for these projections. Real JSC runs the same
# original and instrumented assertions. JX's policy header is reference-only.
def proc(b,p,w,kind,policy_on=False):
 if kind=='jsc':return sandbox.proc([R,'--useJIT=false',p],w,20),None
 ev=w/'evidence.json';ev.unlink(missing_ok=True);hs=[]
 if policy_on:
  h=r.write(w/'policy.js',policyfile.read_text().replace('var testLoopCount = 10000;', 'var testLoopCount = '+str(loop_count)+';'));hs=['--include',h]
 q=sandbox.proc([b,'--source',p,'--evidence',ev,*hs],w,20);e=json.loads(ev.read_text()) if ev.exists() and r.clean(q) else None;return q,e
# Query the actual nonoptimizing native shell's loop-count contract.
with tempfile.TemporaryDirectory(dir=W) as td:
 w=P(td);w.chmod(0o777);p=r.write(w/'policy-probe.js','print(testLoopCount);');q,_=proc(B,p,w,'jsc');assert r.clean(q) and q['stdout'].strip().isdigit(),q;loop_count=int(q['stdout'].strip());assert loop_count>0
 print('Native JSC testLoopCount:',loop_count,flush=True)
def count(q,marker):
 lines=q['stdout'].splitlines();v=[i for i in lines if i.startswith(marker)];
 if len(v)!=1 or not lines or lines[-1]!=v[0] or not v[0][len(marker):].isdigit():return None,None
 return int(v[0][len(marker):]),lines[:-1]
def run(x):
 t=variants[x['path']];p=P(x['path']);z=dict(x,guards=t['guards'],binary_sha256=pin,original_jit_certification=False)
 with tempfile.TemporaryDirectory(dir=W) as td:
  w=P(td);w.chmod(0o777);q=r.write(w/'instrumented.js',t['source']);z['projection_sha256']=r.sha(q)
  n,_=proc(B,p,w,'jsc');ni,_=proc(B,q,w,'jsc');j,e=proc(B,p,w,'jx',bool(x['policy']));ji,ei=proc(B,q,w,'jx',bool(x['policy']));cn,on=count(ni,t['marker']);cj,oj=count(ji,t['marker']);z.update(native_original=n,native_instrumented=ni,jx_original=j,jx_instrumented=ji,original_evidence=e,instrumented_evidence=ei,native_checks=cn,jx_checks=cj)
  if not r.clean(n) or not r.clean(ni) or cn is None or cn==0 or on!=n['stdout'].splitlines():reason='reference_or_instrumentation_contract_failed'
  elif r.native_verdict(e)[0]!='observed_pass' or not r.clean(j):reason='original_jx_execution_failed'
  elif r.native_verdict(ei)[0]!='observed_pass' or not r.clean(ji):reason='instrumented_jx_execution_failed'
  elif j['stdout']!=n['stdout'] or oj!=on or cj!=cn:reason='output_or_guard_count_mismatch'
  else:reason='original_and_instrumented_assertion_guards_match'
  return dict(z,verdict='PASS' if reason=='original_and_instrumented_assertion_guards_match' else 'FAIL',reason=reason)
# Negative and positive calibration; dead guard never receives a pass.
controls=[]
for label,src,want in [('positive','if (2+2!==4) throw Error("bad");',True),('negative','if (2+2!==5) throw Error("bad");',False),('dead','if(false){if(true)throw Error("bad");}',False)]:
 with tempfile.TemporaryDirectory(dir=W) as td:
  w=P(td);w.chmod(0o777);p=r.write(w/'control.js',src);x=json.loads(subprocess.run(['node',str(P(__file__).with_suffix('.cjs'))],input=json.dumps(dict(path=str(p),id=label))+'\n',text=True,stdout=subprocess.PIPE,check=True).stdout);q=r.write(w/'instrumented.js',x['source']);j,e=proc(B,q,w,'jx');n,_=proc(B,q,w,'jsc');cn,_=count(n,x['marker']);cj,_=count(j,x['marker']);got=r.clean(n) and r.clean(j) and r.native_verdict(e)[0]=='observed_pass' and cn==cj and cn is not None and cn>0;assert got==want,(label,j,n,e);controls.append(dict(label=label,expected=want,actual=got,checks=cj))
(D/'controls.json').write_text(json.dumps(controls,indent=2));print('Three controls passed',flush=True)
# Interleave recovered and formerly excluded checks; do not starve either lane.
a=[x for x in eligible if x['origin']=='counter_failure'];b=[x for x in eligible if x['origin']=='separated'];keys=[]
for i in range(max(len(a),len(b))):
 if i<len(a):keys.append(a[i])
 if i<len(b):keys.append(b[i])
if len(sys.argv)>3:keys=keys[:int(sys.argv[3])]
manifest=''.join(json.dumps(x)+'\n' for x in keys);mp=D/'manifest.jsonl';assert not mp.exists() or mp.read_text()==manifest;mp.write_text(manifest);counts=collections.Counter();reasons=collections.Counter()
prior=list(map(json.loads,(D/'results.jsonl').open())) if (D/'results.jsonl').exists() else []
assert len(prior)<=len(keys)
for i,z in enumerate(prior):
 assert z['file']==keys[i]['file'] and z['source_sha256']==keys[i]['source_sha256'] and z['binary_sha256']==pin
 counts[z['verdict']]+=1;reasons[z['reason']]+=1
keys_total=len(keys);keys=keys[len(prior):]
with (D/'results.jsonl').open('a',buffering=1) as f,cf.ThreadPoolExecutor(max_workers=1) as pool:
 for z in pool.map(run,keys):
  f.write(json.dumps(z)+'\n');counts[z['verdict']]+=1;reasons[z['reason']]+=1
  if sum(counts.values())%10==0:print(dict(counts),dict(reasons),flush=True)
assert r.sha(B)==pin
(D/'summary.json').write_text(json.dumps(dict(expected=keys_total,executed=sum(counts.values()),counts=dict(counts),reasons=dict(reasons),binary_sha256=pin),indent=2));print((D/'summary.json').read_text(),flush=True)
