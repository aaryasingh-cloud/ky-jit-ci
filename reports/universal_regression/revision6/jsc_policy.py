"""JSC interpreter-policy semantic projection. No original JIT credit."""
import argparse,collections,json,pathlib,re,subprocess,sys,tempfile,secrets,os
P=pathlib.Path;HERE=P(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent));sys.path.insert(0,str(HERE.parent/'revision2'))
import runner as r,sandbox
import corpus
D=corpus.D
POLICY=HERE/'jsc-reference-policy.js'
S=corpus.a.BENCH/'engine-home/.jsvu/bin'
POLICIES={'noInline','noDFG','noFTL','testLoopCount'}
def plan(out):
 vendor={x['file']:x for x in corpus.rows(corpus.VENDOR) if x['suite']=='jsc' and x['status']=='ready'}
 good={x['file'] for x in corpus.rows(corpus.VRESULT) if x['suite']=='jsc' and x.get('results') and all(q['status']=='native_observed_pass' for q in x['results'])}
 candidates=[]
 for c in corpus.rows(D/'v6-all-corpus/manifest.jsonl'):
  if c['suite']!='jsc-stress' or c['original_status']!='deferred':continue
  ast=c['ast'];hosts=set(ast.get('hosts',[]))
  if not hosts or not hosts<=POLICIES or ast.get('goal')!='script' or ast.get('async') or ast.get('dynamic') or ast.get('nondeterministic') or ast.get('evalCode'):continue
  if not (ast.get('asserts') or ast.get('throwing')):continue
  if c['path'] not in good or c['path'] not in vendor:continue
  v=vendor[c['path']];p=P(c['path']);t=p.read_text()
  if len(t)>512000:continue
  # Only genuine default shell runs or flags that govern JIT policy, not
  # language feature switches or resource-policy directives.
  if any(not re.fullmatch(r'--(?:useConcurrentJIT|useDFGJIT|useFTLJIT|useJIT|jitPolicyScale|thresholdFor[A-Za-z0-9]+|forceUnlinkedDFG)=[A-Za-z0-9.]+',f) for f in v['flags']):continue
  if any(n in ast['asserts'] and not re.search(r'function\s+'+n+r'\s*\(',t) for n in ('assertEq','assertSame','shouldBe','shouldThrow')):continue
  if re.search(r'\b(?:OSRExit|optimizeNextInvocation|numberOfDFGCompiles|numberOfFTLCompiles|isFinalTier|isDFG|isFTL|forceOSRExit|fiatInt52|forceGCSlowPaths)\b',t):continue
  candidates.append(c|dict(flags=v['flags']))
 inp=out/'policy-scan-input.jsonl';inp.write_text(''.join(json.dumps(c['path'])+'\n' for c in candidates))
 p=out/'policy-scan.jsonl'
 with inp.open() as f,p.open('x') as dst:subprocess.run([str(corpus.NODE),str(HERE/'jsc-policy-scan.cjs')],stdin=f,stdout=dst,check=True,timeout=300)
 valid={x['path'] for x in corpus.rows(p) if x['ok']}
 cases=[c for c in candidates if c['path'] in valid]
 return cases
def shell(p,flags,files,wd,timeout):
 if p.name=='sm':cmd=[p,*flags,*[x for f in files for x in ('-f',f)]]
 else:cmd=[p,*flags,*files]
 return sandbox.proc(cmd,wd,timeout)
def run(c,native,work,timeout,control=False):
 p=P(c['path']);raw=p.read_bytes();assert r.sha(p)==c['source_sha256']
 with tempfile.TemporaryDirectory(dir=work) as d:
  wd=P(d);wd.chmod(0o777);src=wd/'original.js';src.write_bytes(raw);src.chmod(0o644)
  helper=r.write(wd/'policy.js',POLICY.read_text());marker='JX_REGRESSION_END_'+secrets.token_hex(16);end=r.write(wd/'end.js','print('+json.dumps(marker)+');')
  refs=[]
  for name,flags,files in [('jsc',c['flags'],[src,end]),('v8',['--jitless'],[helper,src,end]),('sm',['--no-ion','--no-baseline','--no-blinterp'],[helper,src,end])]:
   q=shell(S/name,flags,files,wd,timeout);verdict=r.classify_shell(q,{},marker)
   refs.append(dict(engine=name,flags=flags,process=q,verdict=verdict))
  evidence=wd/'native.json';proc=sandbox.proc([native,'--source',src,'--include',helper,'--evidence',evidence],wd,timeout)
  ev=None
  if r.clean(proc) and evidence.is_file():
   try:ev=r.jread(evidence)
   except (ValueError,OSError):pass
  status,reason=r.native_verdict(ev)
  outputs=[x['verdict'].get('output') for x in refs if x['verdict']['status']=='observed_pass']
  # Require actual JSC output and BOTH no-JIT reference observations.
  # A missing reference, differing output or resource failure is unresolved.
  oracle=outputs[0] if len(outputs)==3 and all(x==outputs[0] for x in outputs) else None
  if oracle is None:status,reason='unverified','original_and_nonoptimizing_references_do_not_agree'
  elif status=='observed_pass' and proc['stdout'].splitlines()!=oracle:status,reason='fail','reference_semantic_output_mismatch'
  elif status=='observed_pass':status,reason='observed_pass','reference_only_policy_and_completion_match'
  return dict(suite=c['suite'],file=c['file'],source_sha256=c['source_sha256'],contract='reference_only_no_native_inlining',jx_reference=dict(status=status,reason=reason,evidence=ev,process=proc),jx_vm=dict(status='unverified',reason='policy_not_proven_in_vm'),jx_compiled=dict(status='unverified',reason='original_jsc_jit_contract_not_implemented'),original_jit_certification=False,oracle=oracle,references=refs,policy_sha256=r.sha(helper))
def gate(work,native):
 # First verify the current native JSC loop count and policy return values.
 with tempfile.TemporaryDirectory(dir=work) as d:
  wd=P(d);wd.chmod(0o777)
  src=r.write(wd/'probe.js','print(testLoopCount);print(String(noInline(function(){})));print(String(noDFG(null)));print(String(noFTL(1)));')
  q=shell(S/'jsc',[],[src],wd,10)
  assert r.clean(q) and q['stdout'].splitlines()==['10000','undefined','undefined','undefined'],q
 cases=[('valid','function f(x){return x+1;}noInline(f);if(f(41)!==42||testLoopCount!==10000)throw Error("bad");',True),('invalid','function f(x){return x+1;}noInline(f);if(f(41)!==43)throw Error("bad");',False)]
 controls=[]
 for name,src,want in cases:
  p=work/(name+'.js');p.write_text(src)
  c=dict(suite='control',file=p.name,path=str(p),source_sha256=r.sha(p),flags=[])
  x=run(c,native,work,10,True)
  assert (x['jx_reference']['status']=='observed_pass')==want,x
  assert x['jx_compiled']['status']=='unverified'
  controls.append(x)
 return controls
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=P,required=True);ap.add_argument('--native',type=P,required=True);ap.add_argument('--workers',type=int,default=2);ap.add_argument('--limit',type=int,default=0);arg=ap.parse_args()
 assert 1<=arg.workers<=3 and sandbox.available()
 out=arg.out.resolve();out.mkdir();work=out/'work';work.mkdir()
 controls=gate(work,arg.native.resolve());(out/'controls.json').write_text(json.dumps(controls,indent=2))
 cases=plan(out)
 print('Eligible reference-only semantic projections',len(cases),flush=True)
 if arg.limit:cases=cases[:arg.limit]
 (out/'manifest.jsonl').write_text(''.join(json.dumps(c)+'\n' for c in cases))
 pins={str(p):r.sha(p) for p in [arg.native,POLICY,HERE/'jsc-policy-scan.cjs',P(__file__),P(sandbox.__file__),S/'v8',S/'jsc',S/'sm',corpus.VENDOR,corpus.VRESULT]}
 (out/'pins.json').write_text(json.dumps(pins,indent=2))
 corpus.campaign(cases,lambda c:run(c,arg.native.resolve(),work,20),out,'runtime',arg.workers,lambda x:x['jx_reference']['status'])
 assert all(r.sha(P(p))==h for p,h in pins.items())
if __name__=='__main__':main()
