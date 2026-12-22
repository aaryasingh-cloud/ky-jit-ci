"""Reconcile every external-file manifest row, preserving all unexecuted states."""
import argparse,collections,hashlib,json,pathlib,sys,os
P=pathlib.Path
ROOT=P('/mnt/temp/jx-universal-matrix-20261126')
sys.path.insert(0,str(ROOT/'revision3-snapshot'))
import runner as r
def rows(p):
 # A live writer may be appending the final line. Snapshot only complete
 # records; capture prefix length and digest in the output provenance.
 raw=p.read_bytes();end=raw.rfind(b'\n')+1;raw=raw[:end]
 return [json.loads(x,object_pairs_hook=unique) for x in raw.splitlines()],dict(bytes=end,sha256=hashlib.sha256(raw).hexdigest())
def unique(pairs):
 out={}
 for k,v in pairs:
  if k in out:raise ValueError('duplicate JSON key '+k)
  out[k]=v
 return out
def load(p,key):
 data,meta=rows(p);out={}
 for x in data:
  k=key(x)
  if k in out:raise ValueError('duplicate row '+str(k))
  out[k]=x
 return out,meta
def assert_result(c,x):
 assert c['source_sha256']==x['source_sha256']
 # Recompute observed reference verdicts from raw process evidence.
 for e in x['engines']:
  if 'process' in e:
   assert r.classify_shell(e['process'],c,x['completion_marker'])==e['verdict'],(c['file'],e['engine'])
 oracle,families=r.consensus(x['engines'])
 assert oracle==x['oracle'] and families==x['reference_families'],c['file']
 ref=x['jx_reference'];ev=ref.get('evidence');proc=ref.get('process',{})
 if ref['status'] in ('corroborated_pass','observed_pass'):
  assert r.clean(proc) and r.native_verdict(ev)[0]=='observed_pass'
  assert oracle is not None and proc['stdout'].splitlines()==oracle and r.expected_ok(c,oracle)
  if ref['status']=='corroborated_pass':assert ev['assertions_entered'] or c.get('checks') or c.get('expected') or c.get('exact_output') is not None
 if ref['status']=='fail':
  # A failure is a candidate unless its phase/expected output proves a
  # mismatch. Do not substitute an unrelated oracle or promote missing evidence.
  assert ref['reason'] in ('native_error','expected_output_mismatch','differential_output_mismatch','unexpected_async_error')
  if ref['reason']=='native_error':assert r.native_verdict(ev)[0]=='fail' and oracle is not None
  if ref['reason']=='expected_output_mismatch':assert not r.expected_ok(c,proc['stdout'].splitlines())
  if ref['reason']=='differential_output_mismatch':assert oracle is not None and proc['stdout'].splitlines()!=oracle
 for lane,wanted in [('jx_vm','vm'),('jx_compiled','compiled')]:
  t=x[lane]
  if t['status']=='observed_pass':
   assert oracle is not None and r.compare_tier(t['process'],wanted,oracle+['190734863'])['status']=='observed_pass'
 return {k:x[k]['status'] for k in ('jx_reference','jx_vm','jx_compiled')}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=P,required=True);arg=ap.parse_args();out=arg.out;out.mkdir(parents=True,exist_ok=False)
 key=lambda x:(x['suite'],x['file'])
 manifest,mm=load(ROOT/'baseline-full/manifest.jsonl',key)
 assert len(manifest)==29600
 pathkeys={str(P(c['path']).resolve()):k for k,c in manifest.items()};assert len(pathkeys)==len(manifest)
 provenance={'baseline_manifest':mm};evidence={};verified=0
 for lane in ('baseline-full','v3-webkit-recheck','v2-portable-dependencies'):
  d=ROOT/lane
  m,meta=load(d/'manifest.jsonl',key);xs,xmeta=load(d/'results.jsonl',key)
  provenance[lane]={'manifest':meta,'results':xmeta}
  assert set(xs)<=set(m)
  for k,x in xs.items():
   c=m[k];p=P(c['path']);assert r.sha(p)==c['source_sha256']==x['source_sha256']
   actual=pathkeys[str(p.resolve())]
   status=assert_result(c,x)
   if actual in evidence and lane=='v2-portable-dependencies':
    # Preserve both contracts if the file happened to be in both lanes.
    evidence[actual].setdefault('alternate_contracts',[]).append(dict(lane=lane,status=status));continue
   old=evidence.get(actual)
   evidence[actual]=dict(lane=lane,status=status,reason=x['jx_reference']['reason'],previous=old)
   verified+=1
 vendorm,vm=load(ROOT/'v2-native-vendor/manifest.jsonl',key);vendorx,vx=load(ROOT/'v2-native-vendor/results.jsonl',key)
 provenance['vendor']={'manifest':vm,'results':vx};assert set(vendorx)<=set(vendorm)
 vendor_by_path={}
 for k,m in vendorm.items():
  p=str(P(m['file']).resolve())
  if p not in pathkeys:continue
  x=vendorx.get(k)
  if x:
   assert x['source_sha256']==m['source_sha256']==r.sha(P(p))
   assert x['jx']['status']=='unverified'
  vendor_by_path[p]=dict(admission=m['status'],reason=m.get('reason'),results=[q['status'] for q in x['results']] if x else [],variants_complete=x.get('all_declared_variants_executed') if x else None)
 counts=collections.defaultdict(collections.Counter);reasons=collections.Counter()
 with (out/'all-cases.jsonl').open('x') as f:
  for k,c in manifest.items():
   p=P(c['path']);assert r.sha(p)==c['source_sha256']
   ev=evidence.get(k)
   if ev:
    status=ev['status']['jx_reference'];reason=ev['reason']
   elif c['status']=='eligible':status='not_yet_executed';reason='portable_campaign_pending'
   else:status='deferred';reason=c['reason']
   counts[k[0]][status]+=1;counts['TOTAL'][status]+=1
   if status in ('deferred','unverified','not_yet_executed'):reasons[reason]+=1
   f.write(json.dumps(dict(suite=k[0],file=k[1],source_sha256=c['source_sha256'],jx_status=status,reason=reason,evidence=ev,vendor_reference=vendor_by_path.get(str(p.resolve()))))+'\n')
  f.flush();os.fsync(f.fileno())
 assert sum(counts['TOTAL'].values())==29600
 data=dict(indexed=29600,unique_jx_observed_files=len(evidence),recomputed_ledger_rows=verified,counts={k:dict(v) for k,v in counts.items()},unresolved_reasons=dict(reasons),native_vendor_files_with_manifest=len(vendor_by_path),native_vendor_files_with_results=sum(bool(x['results']) for x in vendor_by_path.values()),provenance=provenance,all_cases_sha256=r.sha(out/'all-cases.jsonl'),scope='Frozen baseline release only; corrected WebKit host contract supersedes original observation, not a new engine pass. Live ledger snapshot, not full completion certification.')
 (out/'summary.json').write_text(json.dumps(data,indent=2));print(json.dumps({k:v for k,v in data.items() if k not in ('provenance','unresolved_reasons')},indent=2))
if __name__=='__main__':main()
