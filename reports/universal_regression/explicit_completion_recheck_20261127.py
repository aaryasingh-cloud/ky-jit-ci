"""Verify explicitly documented no-crash contracts separately from semantic
assertions and separately from native optimizer/collector certification."""
import pathlib,sys,json,collections,concurrent.futures as cf,tempfile,re
P=pathlib.Path;U=P('/mnt/temp/jx-universal-matrix-20261126');S=U/'revision7-snapshot';sys.path[:0]=[str(S),str(S/'revision2')]
import runner as r,sandbox
D=P(sys.argv[1]);D.mkdir();W=D/'work';W.mkdir();B=P(sys.argv[2]);pin=r.sha(B)
assert sandbox.available()
m={(x['suite'],x['file']):x for x in map(json.loads,(U/'v6-all-corpus/manifest.jsonl').open())};v={x['file']:x for x in map(json.loads,(U/'v2-native-vendor/results.jsonl').open())};p={x['file']:x for x in map(json.loads,(U/'v2-native-vendor/manifest.jsonl').open())}
pattern=re.compile(r"(?i)(?:should(?: not|n't) (?:crash|assert|hang)|must not (?:crash|assert|hang)|don.t (?:crash|assert|hang)|does not crash|no[- ]crash|pass(?:es)? if (?:it|this|the engine) (?:does not|doesn't) crash|test(?:s)? (?:that )?(?:we|it) do(?:es)? not crash)")
cases=[]
for x in map(json.loads,open('/mnt/temp/jx-full-external-runtime-v2-20261126/results.jsonl')):
 if x['status']!='unverified' or x['host_dependencies'] or x['suite'] not in ('sm-jit','v8-mjsunit','jsc-stress'):continue
 y=m[x['suite'],x['file']];z=v.get(y['path']);pl=p.get(y['path'],{});ast=y['ast']
 if not z or not z.get('results') or not all(q['status']=='native_observed_pass' for q in z['results']) or pl.get('flags') or pl.get('expected_error') or pl.get('skip_condition') or pl.get('expected_exit') or any(q.get('flags') or q.get('skip_condition') for q in pl.get('variants',[])) or ast.get('async') or ast.get('dynamic') or ast.get('nondeterministic'):continue
 t=P(y['path']).read_text(errors='replace')
 # Require an explicit comment, not a matching string literal.
 matches=[line.strip() for line in t.splitlines() if line.lstrip().startswith(('//','/*','*')) and pattern.search(line)]
 if not matches:continue
 cases.append((x,y,z,pl,matches))
def run(item):
 x,c,native,pl,comments=item;p=P(c['path']);assert r.sha(p)==c['source_sha256']==x['source_sha256']
 z=dict(suite=x['suite'],file=x['file'],source_sha256=c['source_sha256'],before=x['status'],documented_condition=comments,status='unverified',reason='unclassified',original_jit_certification=False)
 with tempfile.TemporaryDirectory(dir=W) as td:
  w=P(td);w.chmod(0o777);hs=[];flags=[]
  if x['suite']=='sm-jit':
   hs.append(r.write(w/'assert_eq.js',(S/'assert_eq.js').read_text()))
   for dep in pl.get('dependencies',[]):
    f=P(dep)
    if f.name=='prologue.js':continue
    hs.append(f)
   flags=['--sm-shell-root',sandbox.EXT/'spidermonkey/js/src']
  elif x['suite']=='v8-mjsunit':hs=[P(f) for f in pl.get('dependencies',[])]
  elif x['suite']=='jsc-stress':flags=['--jsc-shell']
  e=w/'ev.json';q=sandbox.proc([B,'--source',p,'--evidence',e,*[v for f in hs for v in ('--include',f)],*flags],w,30)
  ev=json.loads(e.read_text()) if r.clean(q) and e.is_file() else None
  st,reason=r.native_verdict(ev);outs={v['process']['stdout'] for v in native['results']}
  z.update(process=q,evidence=ev,native_reference_outputs=list(outs))
  if q['timeout']:z['reason']='timeout';return z
  if not r.clean(q):z.update(status='fail' if q['code'] in (134,139,-6,-11) else 'unverified',reason='process_crash_or_infrastructure');return z
  if st=='fail':z.update(status='fail',reason='unexpected_exception');return z
  if st!='observed_pass':z['reason']=reason;return z
  if len(outs)!=1 or q['stdout']!=next(iter(outs)):z.update(status='fail',reason='native_output_mismatch');return z
  # If no assertions were exercised, this is only completion verification.
  # No promotion to semantic pass or proof of JIT behavior.
  z.update(status='verified_completion',reason='explicit_no_crash_condition_and_native_output_matched')
  return z
counts=collections.Counter()
def report(done=False):
 t=D/'summary.tmp';t.write_text(json.dumps(dict(expected=len(cases),completed=sum(counts.values()),complete=done,counts=dict(counts),binary_sha256=pin,semantic_pass_credit=0),indent=2));t.replace(D/'summary.json')
report()
with (D/'results.jsonl').open('x',buffering=1) as f,cf.ThreadPoolExecutor(max_workers=2) as pool:
 for z in pool.map(run,cases):
  counts[z['status']]+=1;f.write(json.dumps(z)+'\n')
  if sum(counts.values())%10==0:report()
assert r.sha(B)==pin
report(True)
