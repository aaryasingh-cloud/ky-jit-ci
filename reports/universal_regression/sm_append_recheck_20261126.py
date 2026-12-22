"""Recheck the 104 previously unverified cases missing actual upstream appendToActual."""
import pathlib,json,sys,tempfile,collections,concurrent.futures as cf,re
P=pathlib.Path;U=P('/mnt/temp/jx-universal-matrix-20261126');S=U/'revision7-snapshot';sys.path[:0]=[str(S),str(S/'revision2')]
import runner as r,sandbox
D=P(sys.argv[1]);D.mkdir();W=D/'work';W.mkdir();B=P(sys.argv[2]);pin=r.sha(B)
m={(x['suite'],x['file']):x for x in map(json.loads,(U/'v6-all-corpus/manifest.jsonl').open())}
v={x['file']:x for x in map(json.loads,(U/'v2-native-vendor/results.jsonl').open())}
root=sandbox.EXT/'spidermonkey/js/src/jit-test'
prologue=root/'lib/prologue.js';append=re.search(r'var appendToActual = function\(s\) \{\s*actual \+= s \+ \x27,\x27;\s*\}',prologue.read_text()).group(0)
cases=[]
for x in map(json.loads,open('/mnt/temp/jx-external-semantic-rerun-20261126/results.jsonl')):
 if x['status']=='unverified' and 'appendToActual' in str(x.get('evidence')):
  c=m[x['suite'],x['file']];o=v[c['path']]
  assert not c['ast'].get('hosts') and all(z['status']=='native_observed_pass' for z in o['results'])
  cases.append((c,o))
assert len(cases)==104 and sandbox.available()
def run(item):
 c,o=item;p=P(c['path']);assert r.sha(p)==c['source_sha256']==o['source_sha256']
 with tempfile.TemporaryDirectory(dir=W) as t:
  w=P(t);w.chmod(0o777);h=r.write(w/'assert.js',(S/'assert_eq.js').read_text());a=r.write(w/'append.js',append+'\n')
  e=w/'evidence.json';q=sandbox.proc([B,'--source',p,'--evidence',e,'--include',h,'--include',a],w,12);ev=None
  if r.clean(q) and e.exists():
   try:ev=json.loads(e.read_text())
   except ValueError:pass
  st,reason=r.native_verdict(ev)
  outs={z['process']['stdout'] for z in o['results']};expected=next(iter(outs)) if len(outs)==1 else None
  if o.get('expected_error') or o.get('expected_exit') or o.get('skip_condition') or len(o.get('dependencies',[]))>1 or any(z.get('skip_condition') for z in o.get('variants',[])) or expected is None:
   st,reason='unverified','specialized_original_contract'
  elif st=='observed_pass' and q['stdout']==expected and ev.get('assertions_entered',0)>0:st,reason='pass','executed_assertions_and_native_reference_output'
  elif st=='observed_pass':st,reason='unverified','assertions_or_output_not_confirmed'
  elif q['timeout']:st,reason='fail','timeout_under_budget'
  return dict(suite=c['suite'],file=c['file'],source_sha256=c['source_sha256'],status=st,reason=reason,evidence=ev,process=q,original_jit_certification=False)
counts=collections.Counter();reasons=collections.Counter()
def summary(done=False):
 p=D/'summary.tmp';p.write_text(json.dumps(dict(expected=len(cases),completed=sum(counts.values()),complete=done,counts=dict(counts),reasons=dict(reasons),binary_sha256=pin,prologue_sha256=r.sha(prologue)),indent=2));p.replace(D/'summary.json')
summary()
with (D/'results.jsonl').open('x',buffering=1) as f,cf.ThreadPoolExecutor(max_workers=2) as pool:
 for fut in cf.as_completed([pool.submit(run,c) for c in cases]):
  x=fut.result();counts[x['status']]+=1;reasons[x['reason']]+=1;f.write(json.dumps(x)+'\n')
  if sum(counts.values())%10==0:summary()
assert r.sha(B)==pin
summary(True)
