"""Verify cyclic join, UTF16 and original V8 mjsunit array tests."""
import pathlib,sys,tempfile,json,collections,concurrent.futures as cf,re
P=pathlib.Path;U=P('/mnt/temp/jx-universal-matrix-20261126');S=U/'revision7-snapshot';sys.path[:0]=[str(S),str(S/'revision2')]
import runner as r,sandbox
D=P(sys.argv[1]);D.mkdir();W=D/'work';W.mkdir();B=P(sys.argv[2]);old=P('/mnt/temp/jx-external-errors-jsc-20261126/jx-test262');pin=r.sha(B)
root=sandbox.EXT/'v8/test/mjsunit';v8=sandbox.BENCH/'engine-home/.jsvu/bin/v8'
assert sandbox.available()
def run(p,bin,wd,headers=()):
 e=wd/('ev-'+('new' if bin==B else 'old')+'.json')
 q=sandbox.proc([bin,'--source',p,'--evidence',e,*[v for h in headers for v in ('--include',h)]],wd,20)
 ev=None
 if r.clean(q) and e.exists():
  try:ev=json.loads(e.read_text())
  except ValueError:pass
 st,why=r.native_verdict(ev)
 return dict(status=st,reason=why,evidence=ev,process=q)
control=P(__file__).resolve().parents[2]/'tests/standalone/reference_array_join_cycle_utf16.js'
with tempfile.TemporaryDirectory(dir=W) as td:
 w=P(td);w.chmod(0o777);p=r.write(w/'control.js',control.read_text());a=run(p,old,w);b=run(p,B,w);ref=sandbox.proc([v8,p],w,10)
 (D/'controls.json').write_text(json.dumps(dict(before=a,after=b,reference=ref),indent=2))
 assert r.clean(ref) and b['status']=='observed_pass' and b['process']['stdout']==ref['stdout'],b
v={x['file']:x for x in map(json.loads,(U/'v2-native-vendor/results.jsonl').open())}
cases=[]
for c in map(json.loads,(U/'v6-all-corpus/manifest.jsonl').open()):
 if c['suite']!='v8-mjsunit':continue
 p=P(c['path']);a=c['ast'];o=v.get(c['path'])
 if not o or o.get('flags') or not o.get('results') or not all(z['status']=='native_observed_pass' for z in o['results']):continue
 if a.get('goal')!='script' or a.get('hosts') or a.get('async') or a.get('dynamic') or a.get('nondeterministic'):continue
 if len(o.get('dependencies',[]))!=1:continue
 if not re.search(r'\.(?:join|toLocaleString)\s*\(',p.read_text(errors='replace')):continue
 if not a.get('asserts'):continue
 outs={z['process']['stdout'] for z in o['results']}
 if len(outs)!=1:continue
 cases.append((c,next(iter(outs))))
def check(item):
 c,want=item;p=P(c['path']);assert r.sha(p)==c['source_sha256']
 with tempfile.TemporaryDirectory(dir=W) as td:
  w=P(td);w.chmod(0o777)
  h=r.write(w/'mjsunit.js',(root/'mjsunit.js').read_text())
  a=run(p,old,w,[h]);b=run(p,B,w,[h])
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
  if sum(counts.values())%10==0:report()
assert r.sha(B)==pin
report(True)
