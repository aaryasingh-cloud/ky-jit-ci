"""Compare real SpiderMonkey load and job-queue host operations against pinned native reference."""
import pathlib,json,sys,hashlib,tempfile,collections,concurrent.futures as cf,re
P=pathlib.Path;U=P('/mnt/temp/jx-universal-matrix-20261126');S=U/'revision7-snapshot';sys.path[:0]=[str(S),str(S/'revision2')]
import runner as r,sandbox
D=P(sys.argv[1]);D.mkdir(exist_ok=True);W=D/'work';W.mkdir()
B=P(sys.argv[2]);old=P('/mnt/temp/jx-external-indexof-fix-20261126/jx-test262');pin=r.sha(B)
root=sandbox.EXT/'spidermonkey/js/src/jit-test';assert sandbox.available()
prologue=root/'lib/prologue.js';append=re.search(r'var appendToActual = function\(s\) \{\s*actual \+= s \+ \x27,\x27;\s*\}',prologue.read_text()).group(0)
C=D/'control-suite';C.mkdir();(C/'lib').mkdir();(C/'lib/nested').mkdir()
(C/'lib/fixture.js').write_text('var loaded = 40; loadRelativeToScript("nested/child.js");')
(C/'lib/nested/child.js').write_text('loaded += 2;')
(C/'lib/data.txt').write_text('read-ok')
(C/'control.js').write_text('''
function check(x){if(!x)throw new Error("bad host behavior");}
var log=[];
Promise.resolve().then(function(){log.push("job");});
check(log.length===0);
check(load(libdir+"fixture.js")===undefined);
check(loaded===42);
check(log.length===0);
check(read(libdir+"data.txt")==="read-ok");
check(drainJobQueue()===undefined);
check(log.join(",")==="job");
var denied=false;
try {read("/etc/passwd");}catch(e){denied=true;}
check(denied);
print("shell-ok");
''')
def run(p,bin,rootdir,mode,headers=True):
 with tempfile.TemporaryDirectory(dir=W) as t:
  w=P(t);w.chmod(0o777);h=r.write(w/'assert.js',(S/'assert_eq.js').read_text());a=r.write(w/'append.js',append+'\n')
  e=w/'evidence.json';cmd=[bin,'--source',p,'--evidence',e]
  if headers:cmd+=['--include',h,'--include',a]
  if mode:cmd+=['--sm-shell-root',rootdir]
  q=sandbox.proc(cmd,w,20);ev=None
  if r.clean(q) and e.exists():
   try:ev=json.loads(e.read_text())
   except ValueError:pass
  st,why=r.native_verdict(ev)
  return dict(status=st,reason=why,evidence=ev,process=q)
control=run(C/'control.js',B,C,True,False);without=run(C/'control.js',B,C,False,False)
(D/'controls.json').write_text(json.dumps(dict(with_shell=control,without_shell=without),indent=2))
assert control['status']=='observed_pass' and control['process']['stdout'].strip()=='shell-ok',control
assert without['status']!='observed_pass',without
print('shell controls passed',flush=True)
v={x['file']:x for x in map(json.loads,(U/'v2-native-vendor/results.jsonl').open())}
cases=[]
for c in map(json.loads,(U/'v6-all-corpus/manifest.jsonl').open()):
 if c['suite']!='sm-jit':continue
 a=c['ast'];hosts=set(a.get('hosts',[]));p=P(c['path'])
 if not hosts&{'load','loadRelativeToScript','read','drainJobQueue','libdir','scriptdir'} and 'appendToActual' not in p.read_text(errors='replace'):continue
 if hosts-{'load','loadRelativeToScript','read','drainJobQueue','libdir','scriptdir','assertEqArray','assertDeepEq','platform'}:continue
 o=v.get(c['path'])
 if not o or o.get('expected_error') or o.get('expected_exit') or o.get('skip_condition') or o.get('module') or len(o.get('dependencies',[]))>1:continue
 if not o.get('results') or not all(z['status']=='native_observed_pass' for z in o['results']):continue
 if any(z.get('skip_condition') for z in o.get('variants',[])):continue
 if a.get('goal')!='script' or a.get('nondeterministic') or a.get('dynamic'):continue
 if not (a.get('asserts') or a.get('throwing')):continue
 outs={z['process']['stdout'] for z in o['results']}
 if len(outs)!=1:continue
 cases.append((c,next(iter(outs))))
def test(item):
 c,want=item;p=P(c['path']);assert r.sha(p)==c['source_sha256']
 before=run(p,old,root,False);after=run(p,B,root,True)
 def verdict(x):
  e=x['evidence'] or {};return x['status']=='observed_pass' and x['process']['stdout']==want and e.get('assertions_entered',0)>0
 return dict(suite=c['suite'],file=c['file'],source_sha256=c['source_sha256'],before_pass=verdict(before),after_pass=verdict(after),before=before,after=after,expected_stdout=want,original_jit_certification=False)
counts=collections.Counter()
def summary(done=False):
 x=dict(expected=len(cases),completed=sum(counts.values()),complete=done,transitions=dict(counts),binary_sha256=pin)
 p=D/'summary.tmp';p.write_text(json.dumps(x,indent=2));p.replace(D/'summary.json')
summary()
with (D/'results.jsonl').open('x',buffering=1) as f,cf.ThreadPoolExecutor(max_workers=2) as pool:
 for fut in cf.as_completed([pool.submit(test,c) for c in cases]):
  x=fut.result();counts[f"{x['before_pass']}->{x['after_pass']}"]+=1;f.write(json.dumps(x)+'\n')
  if sum(counts.values())%10==0:summary()
assert r.sha(B)==pin
summary(True)
