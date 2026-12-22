"""Independent admission, binary verdicts, immutable original inventory.
Reference interpreter correctness lane; not vendor optimization certification."""
import pathlib,sys,json,collections,re,concurrent.futures as cf,traceback
P=pathlib.Path
# Reuse pinned portable harness construction and execution, not old JX verdicts.
base=P(__file__).with_name('full_external_runtime_v2_20261126.py')
src=base.read_text().split('counts=collections.Counter();reasons=collections.Counter();by=')[0]
exec(compile(src,str(base),'exec'))
allowed={'console','reportCompare','reportMatch','printBugNumber','printStatus','inSection','assertEqArray','assertDeepEq'}
intrinsic=re.compile(r'%\s*[A-Za-z_$][\w$]*\s*\(')
completion=re.compile(r'(?im)^\s*//[^\n]*(?:should not crash|must not crash|should not assert|should not hang|no crash)')
admitted={};excluded=[]
for k,c in sorted(inventory.items()):
 p=P(c['path']);assert r.sha(p)==c['source_sha256']
 a=c['ast'];v=vendor.get(c['path']);vm=vendor_plan.get(c['path'],{});ok=path_keys.get(c['path']);o=old.get(ok,{});t=p.read_text(errors='replace')
 why=None;lane=None
 if c['runtime_contract']=='fixture_or_helper' or c['original_reason']=='helper_or_fixture':why='fixture_or_helper'
 elif intrinsic.search(t):why='vendor_intrinsic_syntax'
 elif set(a.get('hosts',[]))-allowed:why='nonportable_host_contract'
 elif vm.get('flags') or c.get('vendor_flags') or vm.get('skip_condition') or vm.get('expected_exit',0) or any(z.get('skip_condition') for z in vm.get('variants',[])):why='vendor_flags_or_specialized_execution'
 elif a.get('nondeterministic'):why='nondeterministic_or_environment_sensitive'
 elif a.get('async') or a.get('dynamic'):why='requires_separate_async_or_dynamic_harness'
 elif ok is not None and o.get('oracle') is not None and (a.get('asserts') or a.get('throwing') or o.get('oracle') or completion.search(t)):
  cc=cases[ok]
  if cc['kind']=='sm-report' and not o.get('original_spidermonkey',{}).get('oracle_matches'):why='original_sm_report_not_corroborated'
  elif cc['kind']=='hermes-filecheck' and not (o.get('llvm_filecheck',{}).get('native') and all(r.clean(z) for z in o['llvm_filecheck']['native'])):why='original_filecheck_not_corroborated'
  else:lane='pinned_portable_oracle'
 elif v and v.get('results') and v.get('all_declared_variants_executed') and all(z['status']=='native_observed_pass' and r.clean(z['process']) for z in v['results']) and len({z['process']['stdout'] for z in v['results']})==1 and (a.get('asserts') or a.get('throwing') or vm.get('expected_error') or any(z['process']['stdout'] for z in v['results'])) and c['suite'] in ('v8-mjsunit','sm-jit','hermes','static-hermes','v8-webkit'):
  # A nonportable dependency must not be silently converted into a passing test.
  deps=[P(f) for f in vm.get('dependencies',[]) if P(f).name not in ('mjsunit.js','prologue.js')]
  if any(not f.is_file() or intrinsic.search(f.read_text(errors='replace')) or re.search(r'\b(?:WebAssembly|newGlobal|gczeal|oomTest|d8|HermesInternal)\b',f.read_text(errors='replace')) for f in deps):why='nonportable_or_missing_dependency'
  else:lane='original_native_oracle'
 else:why='no_admitted_deterministic_oracle'
 row=dict(suite=k[0],file=k[1],path=c['path'],source_sha256=c['source_sha256'])
 if lane:admitted[k]=dict(row,lane=lane)
 else:excluded.append(dict(row,reason=why))
assert len(admitted)+len(excluded)==29600
def dump(name,rows):
 with (D/name).open('w') as f:
  for x in rows:f.write(json.dumps(x)+'\n')
dump('executable-manifest.jsonl',admitted.values());dump('separated-corpus.jsonl',excluded)
(D/'admission.json').write_text(json.dumps(dict(original=29600,executable=len(admitted),separated=len(excluded),by_lane=dict(collections.Counter(x['lane'] for x in admitted.values())),separation_reasons=dict(collections.Counter(x['reason'] for x in excluded))),indent=2))
print((D/'admission.json').read_text(),flush=True)
def run(k):
 row=admitted[k];c=inventory[k]
 try:
  z=execute(path_keys[c['path']]) if row['lane']=='pinned_portable_oracle' else full(k)
  q=z.get('process') or {};e=z.get('evidence') or {};st=z['status'];reason=z['reason']
  if st in ('pass','corroborated_pass') and not e.get('unsupported_host_calls') and not q.get('timeout'):verdict='PASS'
  elif st=='observed_pass' and row['lane']=='pinned_portable_oracle' and old[path_keys[c['path']]].get('oracle') and not e.get('unsupported_host_calls'):
   verdict='PASS';reason='pinned_nonempty_output_and_completed_execution'
  else:verdict='FAIL'
  return dict(row,verdict=verdict,reason=reason,raw_status=st,evidence=e,process=q,binary_sha256=pin)
 except Exception as ex:
  return dict(row,verdict='FAIL',reason='harness_execution_error',diagnostic=repr(ex),traceback=traceback.format_exc(),binary_sha256=pin)
counts=collections.Counter();reasons=collections.Counter()
def summary(complete=False):
 x=dict(expected=len(admitted),executed=sum(counts.values()),complete=complete,counts=dict(counts),failure_reasons=dict(reasons),binary_sha256=pin,separated=len(excluded))
 p=D/'summary.tmp';p.write_text(json.dumps(x,indent=2));p.replace(D/'summary.json')
summary()
with (D/'results.jsonl').open('x',buffering=1) as f,(D/'failures.jsonl').open('x',buffering=1) as bad,cf.ThreadPoolExecutor(max_workers=3) as pool:
 for z in pool.map(run,admitted):
  counts[z['verdict']]+=1;line=json.dumps(z)+'\n';f.write(line)
  if z['verdict']=='FAIL':bad.write(line);reasons[z['reason']]+=1
  if sum(counts.values())%25==0:summary()
assert r.sha(native)==pin
summary(True)
(D/'failure-report.md').write_text('# JX executable corpus — reference tier\n\n'+(D/'summary.json').read_text()+'\n\nFull per-test evidence: failures.jsonl. Excluded originals: separated-corpus.jsonl. FAIL includes missing evidence and harness failures, not just proven language defects.\n')
