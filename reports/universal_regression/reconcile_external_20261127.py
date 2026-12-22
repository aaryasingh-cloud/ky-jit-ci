"""Snapshot all current execution evidence without duplicate pass credit."""
import pathlib,json,collections,datetime,os
P=pathlib.Path;M=P('/mnt/temp');old=M/'jx-executable-corpus-20261127';base=M/'jx-executable-resume-20261127';jsc=M/'jx-jsc-assertion-guards-v3-20261127';v8=M/'jx-v8-portable-optimization-20261127';out=M/'jx-external-reconciled-20261127';out.mkdir(exist_ok=True)
def read(p):
 # Writers can be active. Ignore only the incomplete trailing record, never
 # any complete row, and never fabricate a verdict for it.
 b=p.read_bytes();return [json.loads(l) for l in b.split(b'\n')[:-1] if l] if b and not b.endswith(b'\n') else [json.loads(l) for l in b.split(b'\n') if l]
def key(x):return x['suite'],x['file']
initial=read(old/'executable-manifest.jsonl');separated=read(old/'separated-corpus.jsonl');inventory={key(x):x for x in initial+separated};assert len(inventory)==29600
jm=read(jsc/'manifest.jsonl');vm=read(v8/'manifest.jsonl');admitted={key(x):x for x in initial+jm+vm};assert len(admitted)==len(initial)+sum(x['origin']=='separated' for x in jm)+len(vm)
ledgers=[('original',read(base/'results.jsonl')),('jsc_guard_projection',read(jsc/'results.jsonl')),('v8_optimization_projection',read(v8/'results.jsonl'))]
sm=M/'jx-sm-portable-host-20261127'
if (sm/'manifest.jsonl').exists() and (sm/'results.jsonl').exists():
 smm=read(sm/'manifest.jsonl');assert not set(map(key,smm)) & set(admitted);admitted.update({key(x):x for x in smm});ledgers.append(('sm_portable_host',read(sm/'results.jsonl')))
supp=M/'jx-jsc-original-supplement-20261127'
if (supp/'manifest.jsonl').exists() and (supp/'results.jsonl').exists():
 assert set(map(key,read(supp/'manifest.jsonl'))) <= set(admitted);ledgers.append(('jsc_original_supplement',read(supp/'results.jsonl')))
result={};all_evidence={};pin=None
for lane,rows in ledgers:
 for x in rows:
  k=key(x);assert k in admitted and x['source_sha256']==inventory[k]['source_sha256'];assert pin is None or pin==x['binary_sha256'];pin=x['binary_sha256'];all_evidence.setdefault(k,[]).append((lane,x))
  if k not in result or x['verdict']=='PASS' or result[k][1]['verdict']!='PASS':result[k]=(lane,x)
counts=collections.Counter(x['verdict'] for _,x in result.values());reasons=collections.Counter();groups=collections.Counter();diagnostics=collections.Counter();failure_rows=[]
for k,(lane,x) in result.items():
 if x['verdict']!='FAIL':continue
 reason=x['reason'];reasons[reason]+=1;e=x.get('original_evidence') or x.get('evidence') or {};diag=e.get('diagnostic') or x.get('diagnostic') or '';process=x.get('jx_original') or x.get('jx_portable') or x.get('process') or {}
 if 'reference_or_' in reason or reason in ('no_validated_runtime_oracle','corroborated_completion_assertion_count_unavailable','harness_execution_error','no_counted_assertion_or_transcript','original_native_contract_not_reproduced'):group='verification_or_reference_contract'
 elif process.get('timeout') or (isinstance(process.get('code'),int) and process['code'] in (-9,-15,137,143)) or 'timeout' in reason:group='resource_or_timeout'
 elif ' is not defined' in diag:group='missing_binding_or_host_requires_inspection'
 elif 'FileCheck' in reason or 'filecheck' in reason or 'expected_output' in reason:group='output_contract_mismatch'
 else:group='runtime_or_semantic_mismatch_requires_triage'
 groups[group]+=1;diagnostics[diag[:180]]+=1;failure_rows.append(dict(suite=k[0],file=k[1],lane=lane,reason=reason,group=group,diagnostic=diag,binary_sha256=pin))
summary=dict(timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),inventory=len(inventory),admitted_candidates=len(admitted),unique_executed=len(result),unique_pass=counts['PASS'],unique_fail=counts['FAIL'],admitted_pending=len(admitted)-len(result),remaining_originals_outside_current_admission=len(inventory)-len(admitted),recovered_candidate_count=len(admitted)-len(initial),previous_counter_failures_reverified=sum(x['verdict']=='PASS' and x.get('origin')=='counter_failure' for x in ledgers[1][1]),newly_separated_passes=sum(x['verdict']=='PASS' and x.get('origin')=='separated' for x in ledgers[1][1])+sum(x['verdict']=='PASS' for lane,rows in ledgers[2:] if lane!='jsc_original_supplement' for x in rows),failure_groups=dict(groups),failure_reasons=dict(reasons),binary_sha256=pin,lanes={lane:dict(collections.Counter(x['verdict'] for x in rows)) for lane,rows in ledgers})
(out/'summary.json').write_text(json.dumps(summary,indent=2));(out/'failures.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in failure_rows));(out/'executed-ledger.jsonl').write_text(''.join(json.dumps(dict(suite=k[0],file=k[1],source_sha256=x['source_sha256'],lane=lane,verdict=x['verdict'],reason=x['reason'],binary_sha256=pin))+'\n' for k,(lane,x) in sorted(result.items())));(out/'pending-manifest.jsonl').write_text(''.join(json.dumps(x)+'\n' for k,x in sorted(admitted.items()) if k not in result));(out/'remaining-original-manifest.jsonl').write_text(''.join(json.dumps(x)+'\n' for k,x in sorted(inventory.items()) if k not in admitted));(out/'failure-report.md').write_text('# External corpus — verified checkpoint\n\n```json\n'+json.dumps(summary,indent=2)+'\n```\n\nThe PASS/FAIL ledger covers executed candidates, not unexecuted tests. Failure groups distinguish verification, resource, host and runtime issues. JSC and V8 projections certify reference semantics only, not original vendor JIT controls. No original file has been removed.\n');print(json.dumps(summary,indent=2))
