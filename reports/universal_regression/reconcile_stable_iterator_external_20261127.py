import pathlib,json,collections,datetime,hashlib
P=pathlib.Path; M=P('/mnt/temp'); O=M/'jx-external-stable-iterator-reconciled-20261127'; O.mkdir(exist_ok=True)
def read(p):
 b=p.read_bytes()
 return [json.loads(l) for l in b.split(b'\n')[:-1] if l] if b and not b.endswith(b'\n') else [json.loads(l) for l in b.split(b'\n') if l]
def key(x): return x['suite'],x['file']
old=M/'jx-executable-corpus-20261127'; snap=M/'jx-external-recheck-20261127-0149'; prior=M/'jx-external-reconciled-20261127'
inv={key(x):x for x in read(old/'executable-manifest.jsonl')+read(old/'separated-corpus.jsonl')}; assert len(inv)==29600
baseline={key(x):x['verdict'] for x in read(snap/'executed-ledger.jsonl')}
remaining={key(x) for x in read(snap/'remaining-original-manifest.jsonl')}
pin=hashlib.sha256((M/'jx-iterator-override-20261127/next/jx-test262').read_bytes()).hexdigest()
ds=[(p.parent.name,p.parent) for p in snap.glob('*/results.jsonl') if not p.parent.name.endswith('-initial')]
ds += [(s,M/d) for s,d in [('v8_direct','jx-v8-direct-recovery-20261127'),('v8_mixed','jx-v8-mixed-projection-20261127'),('sm_negative','jx-sm-typed-negative-20261127'),('jsc_mixed','jx-jsc-mixed-semantics-20261127')]]
allrows=collections.defaultdict(list); counts={}; admissions=set()
for lane,d in ds:
 manifest=d/'manifest.jsonl'
 if manifest.exists(): admissions.update(key(x) for x in read(manifest))
 p=d/'results.jsonl'
 if not p.exists(): continue
 rows=read(p); counts[lane]=dict(collections.Counter(x['verdict'] for x in rows))
 for x in rows:
  k=key(x); assert x['binary_sha256']==pin and x['source_sha256']==inv[k]['source_sha256']
  allrows[k].append(dict(lane=lane,verdict=x['verdict'],reason=x['reason']))
for x in json.loads((M/'jx-iterator-stable-regression-20261127/targeted.json').read_text()):
 k=('jsc-stress',x['file']); assert k in inv and x['verified']
 allrows[k].append(dict(lane='targeted_iterator',verdict='PASS',reason='native_guard_counts_match'))
def verdict(rows):
 v={x['verdict'] for x in rows}
 return next(iter(v)) if len(v)==1 else 'CONFLICT'
records=[dict(suite=k[0],file=k[1],source_sha256=inv[k]['source_sha256'],binary_sha256=pin,verdict=verdict(rows),observations=rows) for k,rows in sorted(allrows.items())]
c=collections.Counter(x['verdict'] for x in records); new=collections.Counter(x['verdict'] for x in records if key(x) in remaining)
base=read(prior/'executed-ledger.jsonl')
a=len(admissions & remaining)
s=dict(timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),binary_sha256=pin,inventory=len(inv),newly_admitted=a,total_admitted=29600-len(remaining)+a,still_separated=len(remaining)-a,stable_binary_unique_executed=len(records),stable_binary_verdicts=dict(c),newly_admitted_executed_verdicts=dict(new),previous_failure_pass_only=sum(x['verdict']=='PASS' and baseline.get(key(x))=='FAIL' for x in records),previous_pass_fail_or_conflict=sum(x['verdict']!='PASS' and baseline.get(key(x))=='PASS' for x in records),previous_pass_pass_only=sum(x['verdict']=='PASS' and baseline.get(key(x))=='PASS' for x in records),historical_unique_execution_coverage=len(set(map(key,base))|set(allrows)),lanes=counts)
for name,content in [('summary.json',json.dumps(s,indent=2)),('executed-ledger.jsonl',''.join(json.dumps(x)+'\n' for x in records)),('failure-ledger.jsonl',''.join(json.dumps(x)+'\n' for x in records if x['verdict']!='PASS'))]:
 t=O/(name+'.tmp');t.write_text(content);t.replace(O/name)
print(json.dumps(s,indent=2))
