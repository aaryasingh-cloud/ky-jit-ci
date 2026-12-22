"""Resume the original, immutable 6917-test manifest without dropping failed rows."""
import pathlib,sys,json,collections,concurrent.futures as cf,traceback
P=pathlib.Path;original=P(__file__).with_name('jx_executable_corpus_20261127.py');prior_dir=P('/mnt/temp/jx-executable-corpus-20261127');base=original.read_text().split('\ncounts=collections.Counter();reasons=collections.Counter()\n')[0]
# Preserve the original script's __file__-relative imports.
exec(compile(base,str(original),'exec'))
orig_prefix=sandbox.prefix
def bounded_prefix(wd,cmd,timeout):
 a=orig_prefix(wd,cmd,timeout)
 if P(str(cmd[0])).name=='jx-test262':a.insert(a.index('/usr/bin/prlimit')+1,'--as=3221225472')
 return a
sandbox.prefix=bounded_prefix
for name in ('executable-manifest.jsonl','separated-corpus.jsonl'):
 assert (D/name).read_bytes()==(prior_dir/name).read_bytes(),name
prior=list(map(json.loads,(prior_dir/'results.jsonl').open()));keys=list(admitted);assert len(prior)<=len(keys)
for i,z in enumerate(prior):assert (z['suite'],z['file'])==keys[i] and z['binary_sha256']==pin and z['source_sha256']==admitted[keys[i]]['source_sha256']
counts=collections.Counter(x['verdict'] for x in prior);reasons=collections.Counter(x['reason'] for x in prior if x['verdict']=='FAIL');source_counts=collections.Counter()
def summary(complete=False):
 x=dict(expected=len(keys),executed=sum(counts.values()),complete=complete,counts=dict(counts),failure_reasons=dict(reasons),binary_sha256=pin,separated=len(excluded),reused_original_rows=len(prior),memory_limit_bytes=3221225472)
 p=D/'summary.tmp';p.write_text(json.dumps(x,indent=2));p.replace(D/'summary.json')
summary()
with (D/'results.jsonl').open('x',buffering=1) as f,(D/'failures.jsonl').open('x',buffering=1) as bad,cf.ThreadPoolExecutor(max_workers=1) as pool:
 for z in prior:
  line=json.dumps(z)+'\n';f.write(line)
  if z['verdict']=='FAIL':bad.write(line)
 for z in pool.map(run,keys[len(prior):]):
  counts[z['verdict']]+=1;line=json.dumps(z)+'\n';f.write(line)
  if z['verdict']=='FAIL':bad.write(line);reasons[z['reason']]+=1
  if sum(counts.values())%25==0:summary();print(sum(counts.values()),dict(counts),flush=True)
assert r.sha(native)==pin
summary(True)
(D/'failure-report.md').write_text('# Resumed executable corpus\n\n'+(D/'summary.json').read_text()+'\n\nPrior FAIL labels include evidence and harness failures, not only proven engine defects. Reconcile against separate assertion-projection ledgers using source and binary hashes; never count duplicate tests twice.\n')
