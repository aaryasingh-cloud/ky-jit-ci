"""Reexecute original JSC drainMicrotasks tests and native error controls.
Only reference-tier evidence; no claim of JSC optimization policy compatibility."""
import pathlib,sys,tempfile,json,collections,concurrent.futures as cf,re
P=pathlib.Path;U=P('/mnt/temp/jx-universal-matrix-20261126');S=U/'revision7-snapshot';sys.path[:0]=[str(S),str(S/'revision2')]
import runner as r,sandbox
D=P(sys.argv[1]);D.mkdir();W=D/'work';W.mkdir();B=P(sys.argv[2]);old=P('/mnt/temp/jx-sm-shell-host-20261126/jx-test262');pin=r.sha(B)
J=sandbox.BENCH/'engine-home/.jsvu/bin/jsc';NODE=sandbox.NODE/'bin/node'
assert sandbox.available()
def run(p,b,mode,wd,headers=()):
 e=wd/('ev-'+str(b==B)+str(mode)+'.json')
 cmd=[b,'--source',p,'--evidence',e,*(['--jsc-shell'] if mode else []),*[v for h in headers for v in ('--include',h)]]
 q=sandbox.proc(cmd,wd,20);ev=None
 if r.clean(q) and e.is_file():
  try:ev=json.loads(e.read_text())
  except ValueError:pass
 st,why=r.native_verdict(ev)
 return dict(status=st,reason=why,evidence=ev,process=q)
controls=[
('native-error',"""function check(x){if(!x)throw Error("bad native error");}
function expectType(f,C){let caught=false;try{f()}catch(e){caught=true;check(e instanceof C);check(!Object.hasOwn(e,"name"));check(Object.hasOwn(e,"message"));check(!Object.getOwnPropertyDescriptor(e,"message").enumerable);check(!e.message.startsWith(e.name+": "));}check(caught);}
expectType(()=>Reflect.get(null,"x"),TypeError);
expectType(()=>Array(4294967296),RangeError);
expectType(()=>{let x=1; x();},TypeError);
let own=new TypeError("TypeError: deliberate");check(own.message==="TypeError: deliberate");
try{throw own;}catch(e){check(e===own);}
print("native-error-ok");""",False),
('jsc-queue',"""function check(x){if(!x)throw Error("bad job order");}
let log=[];Promise.resolve().then(()=>{log.push(1);Promise.resolve().then(()=>log.push(2));});check(log.length===0);check(drainMicrotasks.length===0);check(drainMicrotasks.name==="drainMicrotasks");check(drainMicrotasks()===undefined);check(log.join(",")==="1,2");check(drainMicrotasks()===undefined);print("queue-ok");""",True),
('negative-queue',"""let log=[];Promise.resolve().then(()=>log.push(1));drainMicrotasks();if(log.length!==2)throw Error("deliberate negative");""",True),
('no-host-leak',"""if(typeof drainMicrotasks!=="undefined")throw Error("host leaked");print("isolated");""",False)]
rows=[]
for name,src,mode in controls:
 with tempfile.TemporaryDirectory(dir=W) as t:
  wd=P(t);wd.chmod(0o777);p=r.write(wd/'control.js',src);a=run(p,old,False,wd);b=run(p,B,mode,wd)
  refs=sandbox.proc([J,p],wd,10) if name!='no-host-leak' else None
  want=name!='negative-queue'
  rows.append(dict(name=name,before=a,after=b,reference=refs,expected=want))
  assert (b['status']=='observed_pass')==want,(name,b)
  if refs is not None:assert r.clean(refs)==want,(name,refs)
(D/'controls.json').write_text(json.dumps(rows,indent=2))
print('controls passed',flush=True)
v={x['file']:x for x in map(json.loads,(U/'v2-native-vendor/results.jsonl').open())}
cases=[]
for c in map(json.loads,(U/'v6-all-corpus/manifest.jsonl').open()):
 if c['suite']!='jsc-stress':continue
 p=P(c['path']);a=c['ast'];o=v.get(c['path'])
 if 'drainMicrotasks' not in a.get('hosts',[]):continue
 if not o or not o.get('results') or not all(z['status']=='native_observed_pass' for z in o['results']):continue
 if a.get('goal')!='script' or a.get('nondeterministic') or a.get('dynamic'):continue
 if o.get('flags') or set(a.get('hosts',[]))-{'drainMicrotasks'}:continue
 if not (a.get('asserts') or a.get('throwing')):continue
 if re.search(r'\b(?:quit|exit|gc|noInline|noDFG|noFTL|testLoopCount|\$vm)\b',p.read_text(errors='replace')):continue
 outs={z['process']['stdout'] for z in o['results']}
 if len(outs)!=1:continue
 cases.append((c,next(iter(outs))))
def check(item):
 c,want=item;p=P(c['path']);assert r.sha(p)==c['source_sha256']
 with tempfile.TemporaryDirectory(dir=W) as t:
  wd=P(t);wd.chmod(0o777);a=run(p,old,False,wd);b=run(p,B,True,wd)
  # JSC's original self-checks and async completion plus independent output.
  # Test-local assertions aren't counted by current JX audit, so label observed.
  def verdict(x):
   if x['status']!='observed_pass':return x['status']
   return 'observed_pass' if x['process']['stdout']==want else 'fail'
  return dict(suite=c['suite'],file=c['file'],source_sha256=c['source_sha256'],before=verdict(a),after=verdict(b),before_evidence=a,after_evidence=b,expected_stdout=want,original_jit_certification=False)
counts=collections.Counter()
def report(done=False):
 p=D/'summary.tmp';p.write_text(json.dumps(dict(expected=len(cases),completed=sum(counts.values()),complete=done,transitions=dict(counts),binary_sha256=pin),indent=2));p.replace(D/'summary.json')
report()
with (D/'results.jsonl').open('x',buffering=1) as f,cf.ThreadPoolExecutor(max_workers=2) as pool:
 for x in pool.map(check,cases):
  counts[x['before']+'->'+x['after']]+=1;f.write(json.dumps(x)+'\n')
  if sum(counts.values())%5==0:report()
assert r.sha(B)==pin
report(True)
