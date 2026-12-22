import pathlib,sys,json,collections,tempfile,concurrent.futures as cf
P=pathlib.Path;U=P('/mnt/temp/jx-universal-matrix-20261126');S=U/'revision7-snapshot';sys.path[:0]=[str(S),str(S/'revision2')];import runner as r,sandbox
D=P(sys.argv[1]);D.mkdir();B=P(sys.argv[2]);pin=r.sha(B);W=D/'work';W.mkdir()
H=U/'revision5-hermes-snapshot/revision3/webkit-print.js'
m={(x['suite'],x['file']):x for x in map(json.loads,(U/'baseline-full/manifest.jsonl').open()) if x['suite'] in ('hermes','static-hermes') and x.get('status')=='eligible' and x['kind']=='hermes'}
old={(x['suite'],x['file']):x for x in map(json.loads,(U/'baseline-full/results.jsonl').open()) if (x['suite'],x['file']) in m}
assert sandbox.available()
def run(k):
 c=m[k];o=old[k];p=P(c['path']);assert r.sha(p)==o['source_sha256']==c['source_sha256']
 with tempfile.TemporaryDirectory(dir=W) as t:
  w=P(t);w.chmod(0o777);f=w/'test.js';f.write_bytes(p.read_bytes());h=r.write(w/'print.js',H.read_text())
  e=w/'evidence.json';q=sandbox.proc([B,'--source',f,'--evidence',e,'--include',h],w,15);ev=json.loads(e.read_text()) if e.exists() else {};oracle=o['oracle'];lines=q['stdout'].splitlines()
  ok=r.clean(q) and r.native_verdict(ev)[0]=='observed_pass' and oracle is not None and lines==oracle and r.expected_ok(c,lines)
  status='pass' if ok else 'unverified' if oracle is None or q['timeout'] or q['code'] is None else 'fail'
  return dict(suite=k[0],file=k[1],previous=o['jx_reference']['status'],status=status,diagnostic=ev.get('diagnostic'),process=q,source_sha256=r.sha(p),adapter_sha256=r.sha(h))
counts=collections.Counter();t=collections.Counter()
with (D/'results.jsonl').open('x',buffering=1) as f,cf.ThreadPoolExecutor(max_workers=2) as pool:
 for z in pool.map(run,sorted(old)):
  counts[z['status']]+=1;t[z['previous']+'->'+z['status']]+=1;f.write(json.dumps(z)+'\n')
  if sum(counts.values())%20==0:print(dict(counts),flush=True)
assert r.sha(B)==pin
(D/'summary.json').write_text(json.dumps(dict(expected=len(old),counts=dict(counts),transitions=dict(t),binary_sha256=pin),indent=2));print(dict(t),flush=True)
