"""Recheck frozen failures and deterministic held-out passes on a NEW binary.
Never merge different binary hashes into a single compatibility claim."""
import sys,pathlib,json,collections,hashlib,traceback,random
P=pathlib.Path;here=P(__file__).resolve().parent;M=P('/mnt/temp');out=P(sys.argv[1]);binary=P(sys.argv[2]);lane=sys.argv[3];snap=P(sys.argv[4]);out.mkdir(exist_ok=False)
ledger={(x['suite'],x['file']):x for x in map(json.loads,(snap/'executed-ledger.jsonl').open())};fail=[dict(ledger[x['suite'],x['file']],**{k:v for k,v in x.items() if k not in ('source_sha256',)}) for x in map(json.loads,(snap/'failures.jsonl').open()) if x['lane']==lane];allrows=[json.loads(l) for l in (snap/'executed-ledger.jsonl').open() if json.loads(l)['lane']==lane and json.loads(l)['verdict']=='PASS'];random.Random(20261127).shuffle(allrows);sample=allrows[:40];selected={(x['suite'],x['file']):dict(x,before='FAIL') for x in fail};selected.update({(x['suite'],x['file']):dict(x,before='PASS') for x in sample});scripts={'original':'jx_executable_corpus_20261127.py','jsc_guard_projection':'jsc_assertion_projection_20261127.py','jsc_original_supplement':'jsc_assertion_projection_20261127.py','v8_optimization_projection':'v8_optimization_projection_20261127.py','sm_portable_host':'sm_portable_host_recovery_20261127.py'};src=here/scripts[lane];s=src.read_text();sys.argv=[str(src),str(out/'runner'),str(binary)];g={'__file__':str(src),'__name__':'__main__'}
if lane=='original':s=s.split('\ncounts=collections.Counter();reasons=collections.Counter()\n')[0]
elif lane.startswith('jsc'):
 s=s.split('# Interleave recovered')[0]
 if lane=='jsc_original_supplement':s=s.replace("if D.name=='jx-jsc-original-supplement-20261127':",'if True:')
elif lane=='v8_optimization_projection':s=s.split('if len(sys.argv)>3:keys=')[0]
else:s=s.split('counts=collections.Counter();reasons=collections.Counter()')[0]
exec(compile(s,str(src),'exec'),g)
if lane=='original':
 original_prefix=g['sandbox'].prefix
 def bounded_prefix(wd,cmd,timeout):
  a=original_prefix(wd,cmd,timeout)
  if P(str(cmd[0])).name=='jx-test262':a.insert(a.index('/usr/bin/prlimit')+1,'--as=3221225472')
  return a
 g['sandbox'].prefix=bounded_prefix
 lookup=g['admitted'];args={k:k for k in lookup}
else:
 rows=g['eligible'] if lane.startswith('jsc') else g['keys'] if lane=='v8_optimization_projection' else g['rows'];args={(x['suite'],x['file']):x for x in rows}
assert set(selected)<=set(args),(lane,list(set(selected)-set(args))[:20]); pin=hashlib.sha256(binary.read_bytes()).hexdigest(); counts=collections.Counter();reasons=collections.Counter();(out/'manifest.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in selected.values()))
def summary(done=False):
 z=dict(lane=lane,expected=len(selected),completed=sum(counts.values()),complete=done,binary_sha256=pin,transitions=dict(counts),reasons=dict(reasons));p=out/'summary.tmp';p.write_text(json.dumps(z,indent=2));p.replace(out/'summary.json')
summary(); print('recheck',lane,len(fail),'failures',len(sample),'prior passes',flush=True)
# Sample prior passes first; prioritize iterator failures among the failures.
order=sorted(selected,key=lambda k:(0 if selected[k]['before']=='PASS' else 1,0 if 'iterator' in k[1].lower() else 1,k))
with (out/'results.jsonl').open('x',buffering=1) as f:
 for k in order:
  try:z=g['run'](args[k]);assert z['binary_sha256']==pin
  except Exception as e:z=dict(suite=k[0],file=k[1],source_sha256=selected[k]['source_sha256'],binary_sha256=pin,verdict='FAIL',reason='runner_exception',diagnostic=repr(e),traceback=traceback.format_exc())
  z['before']=selected[k]['before'];assert z['source_sha256']==selected[k]['source_sha256'];counts[z['before']+'->'+z['verdict']]+=1;reasons[z['reason']]+=1;f.write(json.dumps(z)+'\n')
  if sum(counts.values())%10==0:summary();print(dict(counts),flush=True)
assert hashlib.sha256(binary.read_bytes()).hexdigest()==pin
summary(True);print((out/'summary.json').read_text(),flush=True)
