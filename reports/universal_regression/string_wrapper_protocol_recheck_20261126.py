"""Independent boxed String protocol controls and real external runtime tests."""
import pathlib,sys,json,tempfile,collections,concurrent.futures as cf,re,importlib.util
P=pathlib.Path;U=P('/mnt/temp/jx-universal-matrix-20261126');S=U/'revision7-snapshot';sys.path[:0]=[str(S),str(S/'revision2')]
import runner as r,sandbox
D=P(sys.argv[1]);W=D/'work';W.mkdir();B=P(sys.argv[2]);OLD=P('/mnt/temp/jx-sm-shared-harness-20261126/jx-test262');pin=r.sha(B)
root=sandbox.EXT/'v8/test/webkit';V8=sandbox.BENCH/'engine-home/.jsvu/bin/v8';H=U/'revision5-hermes-snapshot/revision3/webkit-print.js';pre=root/'resources/standalone-pre.js';post=root/'resources/standalone-post.js'
assert sandbox.available()
project=P(__file__).resolve().parents[2]
control=project/'tests/standalone/reference_string_wrapper_protocol_20261126.js'
def run(p,bin,wd,headers=(),tag='new'):
 e=wd/('ev-'+tag+'.json')
 q=sandbox.proc([bin,'--source',p,'--evidence',e,*[a for h in headers for a in ('--include',h)]],wd,20)
 ev=None
 if r.clean(q) and e.exists():
  try:ev=json.loads(e.read_text())
  except ValueError:pass
 st,reason=r.native_verdict(ev)
 return dict(status=st,reason=reason,evidence=ev,process=q)
with tempfile.TemporaryDirectory(dir=W) as td:
 w=P(td);w.chmod(0o777);p=r.write(w/'control.js',control.read_text());a=run(p,OLD,w,tag='old');b=run(p,B,w);ref=sandbox.proc([V8,p],w,10)
 (D/'controls.json').write_text(json.dumps(dict(before=a,after=b,reference=ref),indent=2))
 assert r.clean(ref) and b['status']=='observed_pass' and b['process']['stdout']==ref['stdout'],b
print('StringData/overrides/deletion/receiver controls passed',flush=True)
m={(x['suite'],x['file']):x for x in map(json.loads,(U/'v6-all-corpus/manifest.jsonl').open())}
v={x['file']:x for x in map(json.loads,(U/'v2-native-vendor/results.jsonl').open())}
cases=[]
for c in m.values():
 p=P(c['path']);a=c['ast']
 if c['suite'] not in ('v8-webkit','v8-mjsunit'):continue
 if a.get('goal')!='script' or a.get('hosts') or a.get('async') or a.get('nondeterministic'):continue
 t=p.read_text(errors='replace')
 if not re.search(r'\b(?:new\s+String|String\.prototype|Object\s*\(\s*["\x27])\b|String\.prototype',t):continue
 if c['suite']=='v8-webkit':
  exp=p.with_name(p.stem+'-expected.txt')
  if not exp.is_file():continue
  cases.append((c,None))
 else:
  o=v.get(str(p))
  if not o or o.get('flags') or not o.get('results') or not all(z['status']=='native_observed_pass' for z in o['results']) or len(o.get('dependencies',[]))!=1 or not a.get('asserts'):continue
  outputs={z['process']['stdout'] for z in o['results']}
  if len(outputs)!=1:continue
  cases.append((c,next(iter(outputs))))
def check(item):
 c,want=item;p=P(c['path']);assert r.sha(p)==c['source_sha256']
 with tempfile.TemporaryDirectory(dir=W) as td:
  w=P(td);w.chmod(0o777)
  if c['suite']=='v8-webkit':
   h=r.write(w/'print.js',H.read_text());body=r.write(w/'body.js',p.read_text()+'\n;\n'+post.read_text());hs=[h,pre];exp=p.with_name(p.stem+'-expected.txt')
   ref=sandbox.proc([V8,pre,p,post],w,20)
   def verdict(x):
    if x['status']!='observed_pass':return x['status']
    if not r.clean(ref) or not r.expected_ok({'expected':str(exp)},ref['stdout'].splitlines()):return 'unverified'
    return 'pass' if r.expected_ok({'expected':str(exp)},x['process']['stdout'].splitlines()) else 'fail'
  else:
   body=p;hs=[sandbox.EXT/'v8/test/mjsunit/mjsunit.js'];ref=None
   def verdict(x):
    if x['status']!='observed_pass':return x['status']
    return 'observed_pass' if x['process']['stdout']==want else 'fail'
  a=run(body,OLD,w,hs,'old');b=run(body,B,w,hs)
  return dict(suite=c['suite'],file=c['file'],source_sha256=c['source_sha256'],before=verdict(a),after=verdict(b),before_evidence=a,after_evidence=b,reference=ref)
counts=collections.Counter()
def report(done=False):
 p=D/'summary.tmp';p.write_text(json.dumps(dict(expected=len(cases),completed=sum(counts.values()),complete=done,transitions=dict(counts),binary_sha256=pin),indent=2));p.replace(D/'summary.json')
report()
with (D/'results.jsonl').open('x',buffering=1) as f,cf.ThreadPoolExecutor(max_workers=3) as pool:
 for x in pool.map(check,cases):
  counts[x['before']+'->'+x['after']]+=1;f.write(json.dumps(x)+'\n')
  if sum(counts.values())%10==0:report()
assert r.sha(B)==pin
report(True)
