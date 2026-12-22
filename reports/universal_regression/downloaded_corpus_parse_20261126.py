import pathlib as pl,sys,json,hashlib,tempfile,collections,concurrent.futures as cf,os
P=pl.Path
U=P('/mnt/temp/jx-universal-matrix-20261126/revision7-snapshot/revision7')
sys.path.insert(0,str(U));import supplemental as sup
a=sup.a;r=a.r; B=r.B; E=P('/mnt/temp/jx-external-test-suites-20261126')
out=P(sys.argv[1]);out.mkdir();work=out/'work';work.mkdir()
binary=P(sys.argv[2]);pin=r.sha(binary);mount=B/'tools'/('jx-library-audit-'+pin[:16])
if not mount.exists():os.link(binary,mount)
assert r.sha(mount)==pin and a.sandbox.available()
roots={'jetstream2':B/'suites/jetstream2','jetstream3':B/'suites/jetstream3','octane':B/'suites/octane','kraken':B/'suites/kraken','sunspider':B/'suites/webkit-legacy/PerformanceTests/SunSpider','ares6':B/'suites/webkit-legacy/PerformanceTests/ARES-6','lodash':E/'lodash','acorn-dist':B/'tools/node_modules/acorn/dist','rxjs-dist':B/'tools/node_modules/rxjs/dist/bundles','typescript-dist':E/'typescript-distribution/package/lib','core-js':E/'core-js','babel':E/'babel','esprima':E/'esprima'}
plan=[]
for suite,root in roots.items():
 for f in sorted(root.rglob('*')):
  if not f.is_file() or f.suffix not in ('.js','.mjs','.cjs') or '.git' in f.parts:continue
  goal='module' if f.suffix=='.mjs' else 'script'
  plan.append(dict(suite=suite,file=str(f.relative_to(root)),path=str(f),source_sha256=r.sha(f),parse_goal=goal,ast={'goal':goal},vendor_flags=[],original_reason='downloaded corpus'))
(out/'manifest.jsonl').write_text(''.join(json.dumps(c)+'\n' for c in plan))
(out/'pins.json').write_text(json.dumps(dict(binary=str(binary),sha256=pin,expected=len(plan)),indent=2))
print('inventory',dict(collections.Counter(x['suite'] for x in plan)),flush=True)
# Script goal is explicit, retry modules only if all three script oracles reject.
def batch(tasks):
 j=sup.batch(tasks,mount,work); refs=a.batch(tasks,work,100)
 fallback=[]
 for i,(c,z,v) in enumerate(zip(tasks,j,refs)):
  if c['parse_goal']=='script' and not c['file'].endswith('.cjs') and v['reference']=='rejected':
   fallback.append((i,c|dict(parse_goal='module',ast={'goal':'module'})))
 if fallback:
  cc=[c for _,c in fallback]; rr=a.batch(cc,work,100)
  for (i,c),v in zip(fallback,rr):
   if v['reference']=='accepted':
    j[i]=sup.batch([c],mount,work)[0];refs[i]=v
 rows=[]
 for z,v in zip(j,refs):
  assert (z['suite'],z['file'],z['source_sha256'],z['goal'])==(v['suite'],v['file'],v['source_sha256'],v['goal'])
  rows.append(z|dict(reference=v['reference'],oracles=v['oracles'],classification=v['reference']+'__'+z['status']))
 return rows
counts=collections.defaultdict(collections.Counter);done=0
def summary(complete=False):
 q=dict(expected=len(plan),completed=done,complete=complete,binary_sha256=pin,by_suite={k:dict(v) for k,v in counts.items()})
 p=out/'summary.tmp';p.write_text(json.dumps(q,indent=2));p.replace(out/'summary.json')
with (out/'results.jsonl').open('x',buffering=1) as f,cf.ThreadPoolExecutor(max_workers=2) as pool:
 # Keep benchmarks and library entry points first.
 for fut in cf.as_completed([pool.submit(batch,plan[i:i+24]) for i in range(0,len(plan),24)]):
  for row in fut.result():
   counts[row['suite']][row['classification']]+=1;done+=1;f.write(json.dumps(row)+'\n')
  summary()
summary(True);print('complete',done,flush=True)
