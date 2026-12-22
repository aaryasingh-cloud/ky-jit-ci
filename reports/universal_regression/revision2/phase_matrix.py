"""Phase-aware Test262 module/negative/async lane; never trust print markers."""
import argparse,collections,concurrent.futures as cf,json,pathlib,sys,tempfile,os,time
P=pathlib.Path;HERE=P(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent));import runner as r;import adapters as a
import sandbox
r.proc=sandbox.proc;r.sandbox_available=sandbox.available
PIN=P('/mnt/temp/jx-release-current-20261126-1115');sys.path.insert(0,str(PIN))
import native_supervisor_v2 as n
import trusted_verify as b
NODE=P('/mnt/temp/jx-v8-modern-20261126/node-v26.13.1-linux-x64/bin/node')
NODE_FLAGS=['--harmony-temporal','--js-explicit-resource-management','--experimental-vm-modules','--no-warnings','--max-old-space-size=256']
def decide(ev,m):
 if ev.get('protocol')!=1 or ev.get('adapterFailure') or ev.get('unsupported') or ev.get('outcome')=='incomplete':return 'unverified','unsupported_or_incomplete'
 if ev.get('phase')=='setup':return 'unverified','helper_setup'
 for k in ('done','doneFailure','assertionsEntered','assertionsReturned','assertionsThrew'):
  if type(ev.get(k)) is not int or ev[k]<0:return 'unverified','malformed_counter'
 if ev['assertionsEntered']!=ev['assertionsReturned']+ev['assertionsThrew']:return 'unverified','unbalanced_assertion_evidence'
 if ev.get('unhandled') or ev.get('doneFailure'):return 'fail','async_failure_or_unhandled'
 neg=m.get('negative') or {}
 if neg:
  phase='parse' if neg.get('phase')=='early' else neg.get('phase')
  if ev.get('outcome')!='error' or ev.get('phase')!=phase:return 'fail','wrong_phase_or_no_error'
  if not ev.get('typed'):return 'unverified','untyped_exception'
  return ('pass','typed_negative') if ev.get('type')==neg.get('type') else ('fail','wrong_error_type')
 if ev.get('outcome')!='success':return 'fail','unexpected_exception'
 if ev['assertionsThrew']:return 'unverified','caught_assertion_exception'
 if 'async' in m.get('flags',[]):
  if not ev.get('doneCaptured'):return 'unverified','missing_done_identity'
  if ev.get('done')!=1:return 'fail','missing_or_duplicate_done'
 return 'pass','phase_and_completion'
def assess(root,file,mode,native,work,timeout):
 p=root/file;raw=p.read_bytes();m=b.metadata(raw);flags=set(m.get('flags',[]));neg=m.get('negative') or {}
 unsupported=set(m.get('features',[])) & {'IsHTMLDDA','host-gc-required','source-phase-imports-module-source','cross-realm'}
 with tempfile.TemporaryDirectory(dir=work) as t:
  wd=P(t);wd.chmod(0o777);includes=[] if 'raw' in flags or neg.get('phase') in ('parse','early') else list(dict.fromkeys(['assert.js','sta.js']+(['doneprintHandle.js'] if 'async' in flags else [])+m.get('includes',[])))
  paths=[root/'harness'/x for x in includes]
  hashes={str(x):r.sha(x) for x in paths}
  ne=wd/'native.json';args=[native,'--source',p,'--evidence',ne,*[x for q in paths for x in ('--include',q)]]
  if mode=='strict mode':args+=['--strict']
  if mode=='module':args+=['--module']
  if neg.get('phase') in ('early','parse'):args+=['--parse-only']
  q=r.proc(args,wd,timeout);nv=None
  if r.clean(q) and ne.is_file():
   try:nv=r.jread(ne);js,jwhy=n.verdict(nv,m,mode)
   except (ValueError,TypeError,KeyError):js,jwhy='unverified','invalid_native_evidence'
  else:js,jwhy='unverified',r.fail_reason(q) if not r.clean(q) else 'no_native_evidence'
  ev=wd/'ref.json';spec=wd/'spec.json';spec.write_text(json.dumps(dict(root=str(root),file=str(p),mode=mode,negative=neg,includes=list(map(str,paths)),evidence=str(ev))));spec.chmod(0o644)
  driver=wd/'async-reference.cjs';driver.write_bytes((HERE/'async-reference.cjs').read_bytes());driver.chmod(0o644)
  nr=r.proc([NODE,*NODE_FLAGS,driver,spec],wd,timeout);ref=None
  if unsupported or flags & {'CanBlockIsFalse','CanBlockIsTrue'}:vs,vwhy='unverified','known_unsupported_host_feature'
  elif r.clean(nr) and ev.is_file():
   try:ref=r.jread(ev);vs,vwhy=decide(ref,m)
   except (ValueError,TypeError,KeyError):vs,vwhy='unverified','invalid_reference_evidence'
  else:vs,vwhy='unverified',r.fail_reason(nr) if not r.clean(nr) else 'no_reference_evidence'
  # Both ledgers remain independent. No automatic promotion of a JX
  # failure or unresolved phase using the reference verdict.
  disposition='corroborated_pass' if js==vs=='pass' else 'disputed_pass' if js=='pass' else 'failure_candidate' if js=='fail' and vs=='pass' else 'unresolved'
  assert p.read_bytes()==raw and all(r.sha(P(x))==h for x,h in hashes.items())
  return dict(file=file,scenario=mode,disposition=disposition,source_sha256=b.sha(raw),includes=hashes,flags=sorted(flags),negative=neg,jx=dict(status=js,reason=jwhy,evidence=nv,process=q),reference=dict(status=vs,reason=vwhy,evidence=ref,process=nr),vm=dict(status='unverified',reason='native_phase_evidence_not_implemented'),compiled=dict(status='unverified',reason='native_phase_evidence_not_implemented'))
def controls(out,native,timeout):
 root=out/'control-suite';root.mkdir();(root/'harness').symlink_to(a.T262/'harness',target_is_directory=True);(root/'test').mkdir()
 cases=[
 ('async-good','flags: [async]','Promise.resolve(4).then(function(x){assert.sameValue(x,4);$DONE();},$DONE);','pass'),
 ('async-forged','flags: [async]','print("Test262:AsyncTestComplete");','fail'),
 ('async-duplicate','flags: [async]','$DONE();$DONE();','fail'),
 ('async-replaced','flags: [async]','$DONE=function(){print("Test262:AsyncTestComplete");};$DONE();','fail'),
 ('async-fail','flags: [async]','$DONE(new Error("bad"));','fail'),
 ('async-late','flags: [async]','$DONE();Promise.resolve().then(function(){throw new Error("late");});','fail'),
 ('async-alias','flags: [async]','var f=$DONE;$DONE=function(){};f();','pass'),
 ('async-pending','flags: [async]','new Promise(function(){}).then($DONE);','fail'),
 ('negative-parse','negative:\n  phase: parse\n  type: SyntaxError','var = ;','pass'),
 ('negative-runtime','negative:\n  phase: runtime\n  type: TypeError','throw new TypeError("ok");','pass'),
 ('wrong-negative-type','negative:\n  phase: runtime\n  type: TypeError','throw new RangeError("bad");','fail'),
 ('spoof-error-prototype','negative:\n  phase: runtime\n  type: TypeError','throw Object.create(TypeError.prototype);','unverified'),
 ('wrong-negative-phase','negative:\n  phase: parse\n  type: SyntaxError','throw new SyntaxError("runtime");','fail'),
 ('module-good','flags: [module]','import {x} from "./fixture.mjs";assert.sameValue(x,42);','pass'),
 ('module-link','flags: [module]\nnegative:\n  phase: resolution\n  type: SyntaxError','import {missing} from "./fixture.mjs";','pass'),
 ]
 (root/'test/fixture.mjs').write_text('export const x=42;')
 rows=[]
 for name,meta,body,want in cases:
  p=root/'test'/(name+'.js');p.write_text('/*---\ndescription: control\n'+meta+'\n---*/\n'+body+'\n')
  x=assess(root,'test/'+p.name,'module' if 'module' in meta else 'default',native,out/'work',timeout)
  assert x['reference']['status']==want,(name,x)
  assert want=='pass' or x['disposition']!='corroborated_pass',(name,x)
  if want=='fail':assert x['jx']['status']!='pass',(name,x)
  # Native resolution type evidence can remain unverified; never fake it.
  if want=='pass' and name!='module-link':assert x['jx']['status']=='pass',(name,x)
  rows.append(dict(name=name,expected=want,result=x))
 (out/'controls.json').write_text(json.dumps(rows,indent=2))
 print('phase controls',len(rows),'passed admission',flush=True)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=P,required=True);ap.add_argument('--native',type=P,default=PIN/'jx-test262');ap.add_argument('--limit',type=int,default=0);ap.add_argument('--workers',type=int,default=4);ap.add_argument('--timeout',type=float,default=15);ap.add_argument('--controls-only',action='store_true');arg=ap.parse_args()
 assert r.sandbox_available() and 1<=arg.workers<=8
 out=arg.out.resolve();out.mkdir(parents=True,exist_ok=False);work=out/'work';work.mkdir()
 controls(out,arg.native.resolve(),arg.timeout)
 if arg.controls_only:return
 tasks=[]
 for file,mode in n.plan(a.T262):
  m=b.metadata((a.T262/file).read_bytes())
  if mode=='module' or 'async' in m.get('flags',[]) or m.get('negative'):tasks.append((file,mode))
 if arg.limit:
  groups=collections.defaultdict(list)
  for f,mode in tasks:
   m=b.metadata((a.T262/f).read_bytes())
   key=('module' if mode=='module' else 'async' if 'async' in m.get('flags',[]) else (m.get('negative') or {}).get('phase','other'))
   groups[key].append((f,mode))
  tasks=[]
  while len(tasks)<arg.limit and any(groups.values()):
   for k in sorted(groups):
    if groups[k] and len(tasks)<arg.limit:tasks.append(groups[k].pop(0))
 counts=collections.Counter();dispositions=collections.Counter();completed=0;seen=set()
 pins={str(p):r.sha(p) for p in (arg.native.resolve(),NODE,HERE/'phase_matrix.py',HERE/'async-reference.cjs',HERE/'sandbox.py',sandbox.BWRAP,PIN/'native_supervisor_v2.py',PIN/'trusted_verify.py')}
 (out/'pins.json').write_text(json.dumps(pins,indent=2))
 (out/'manifest.jsonl').write_text(''.join(json.dumps(dict(file=f,scenario=m,source_sha256=r.sha(a.T262/f)))+'\n' for f,m in tasks))
 expected={(f,m) for f,m in tasks};assert len(expected)==len(tasks)
 planned={(f,m):r.sha(a.T262/f) for f,m in tasks}
 def report(done=False):
  d=dict(expected=len(tasks),completed=completed,complete=done,transitions=dict(counts),dispositions=dict(dispositions));p=out/'summary.tmp';p.write_text(json.dumps(d,indent=2));p.replace(out/'summary.json');print('phase',completed,'/',len(tasks),flush=True)
 report()
 with (out/'results.jsonl').open('x',buffering=1) as f,cf.ThreadPoolExecutor(max_workers=arg.workers) as pool:
  it=iter(tasks);active=set()
  def submit():
   x=next(it,None)
   if x:active.add(pool.submit(assess,a.T262,*x,arg.native.resolve(),work,arg.timeout))
  for _ in range(arg.workers):submit()
  last=time.monotonic()
  while active:
   done,_=cf.wait(active,timeout=5,return_when=cf.FIRST_COMPLETED)
   for fut in done:
    active.remove(fut);x=fut.result();key=(x['file'],x['scenario']);assert key in expected and key not in seen and planned[key]==x['source_sha256'];seen.add(key);dispositions[x['disposition']]+=1;f.write(json.dumps(x)+'\n');completed+=1;counts[x['jx']['status']+'->'+x['reference']['status']]+=1;submit()
   if time.monotonic()-last>5:report();last=time.monotonic()
  f.flush();os.fsync(f.fileno())
 assert seen==expected and all(r.sha(P(p))==h for p,h in pins.items())
 report(True)
if __name__=='__main__':main()
