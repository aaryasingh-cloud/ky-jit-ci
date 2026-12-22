"""Audit original source provenance and execution admissions. No guest execution,
no test deletion, no assertion that lexical signals prove a dependency.
"""
import json,pathlib,collections,csv
P=pathlib.Path;M=P('/mnt/temp');U=M/'jx-universal-matrix-20261126';D=M/'jx-corpus-dependency-audit-20261127'
def read(p):return [json.loads(l) for l in p.open() if l.strip()]
def key(x):return x['suite'],x['file']
orig={key(x):x for x in read(U/'v6-all-corpus/manifest.jsonl')}
sig={key(x):x for x in read(D/'source-signals.jsonl')}
plans={x['file']:x for x in read(U/'v2-native-vendor/manifest.jsonl')}
old={key(x):x for x in read(M/'jx-external-reconciled-20261127/executed-ledger.jsonl')}
new={key(x):x for x in read(M/'jx-external-stable-iterator-reconciled-20261127/executed-ledger.jsonl')}
assert len(orig)==29600 and orig.keys()==sig.keys()
covered=set(old)|set(new)
Q={
'assert.js':'fixture',
'fixture_cyclic_import.js':'fixture',
'test_worker_module.js':'fixture',
'microbench.js':'benchmark',
'test_bigint.js':'portable_with_optional_assert_loader',
'test_closure.js':'portable_with_optional_assert_loader',
'test_loop.js':'portable_with_optional_assert_loader',
'test_language.js':'portable_async_with_optional_assert_loader',
'test_intl.js':'portable_intl_data_sensitive',
'test_builtin.js':'mixed_standard_and_quickjs_gc_diagnostics',
'test_cyclic_import.js':'standard_module_with_nonstandard_expected_failure',
'test_bjson.js':'quickjs_native_extension',
'test_rw_handler.js':'quickjs_std_os_host',
'test_std.js':'quickjs_std_os_host',
'test_worker.js':'quickjs_std_os_host',
}
rows=[]
for k,x in sorted(orig.items()):
 z=sig[k];assert x['source_sha256']==z['source_sha256'];s=z['signals'];p=plans.get(x['path'],{});flags=x['vendor_flags'];deps=p.get('dependencies',[])
 private=any(s.get(n) for n in ['v8_intrinsics','v8_private','jsc_private','sm_private','private_other','dynamic_native'])
 v8_internal=k[0].startswith('v8-') and bool(s.get('v8_intrinsics') or s.get('v8_private') or s.get('dynamic_native') or x['original_reason']=='engine_intrinsic')
 fixture=x['runtime_contract']=='fixture_or_helper' or k[0]=='quickjs' and Q[k[1]]=='fixture'
 if fixture:category='fixture_or_helper'
 elif k[0]=='quickjs' and Q[k[1]]=='benchmark':category='benchmark_not_conformance'
 elif k[0]=='quickjs' and Q[k[1]] in ('quickjs_native_extension','quickjs_std_os_host'):category='host_or_environment'
 elif k[0]=='quickjs' and Q[k[1]]=='mixed_standard_and_quickjs_gc_diagnostics':category='vendor_internal_signal'
 elif v8_internal or private:category='vendor_internal_signal'
 elif s.get('vendor_shell') or s.get('environment') or s.get('native_modules'):category='host_or_environment'
 elif z['lex_error'] or x['ast'].get('goal')=='unknown':category='grammar_or_lexical_review'
 elif flags or deps and any(P(f).name not in ('mjsunit.js','prologue.js') for f in deps):category='metadata_or_dependency_review'
 elif not x['ast'].get('asserts') and not x['ast'].get('throwing') and not x['ast'].get('printing') and k[0] not in ('hermes','static-hermes'):category='no_explicit_oracle_signal'
 else:category='no_detected_special_contract'
 if k[0]=='quickjs' and not fixture and Q[k[1]] in ('portable_with_optional_assert_loader','portable_async_with_optional_assert_loader','portable_intl_data_sensitive'):category='no_detected_special_contract'
 a=old.get(k);b=new.get(k);v=(b or a or {}).get('verdict')
 lanes=([a['lane']] if a else [])+([y['lane'] for y in b['observations']] if b else [])
 rows.append(dict(suite=k[0],file=k[1],path=x['path'],source_sha256=x['source_sha256'],category=category,quickjs_manual=Q.get(k[1]) if k[0]=='quickjs' else None,v8_internal_signal=v8_internal,signals=s,flags=flags,declared_dependencies=deps,original_classification=x['runtime_contract'],lex_error=z['lex_error'],admitted_and_executed=k in covered,old_verdict=a['verdict'] if a else None,new_verdict=b['verdict'] if b else None,lanes=lanes))
def count(rs):return dict(collections.Counter(x['category'] for x in rs))
by={}
for suite in sorted({x['suite'] for x in rows}):
 rs=[x for x in rows if x['suite']==suite];a=[x for x in rs if x['admitted_and_executed']]
 by[suite]=dict(total=len(rs),executed=len(a),remaining=len(rs)-len(a),source_categories=count(rs),remaining_categories=count([x for x in rs if not x['admitted_and_executed']]),v8_internal_signal=sum(x['v8_internal_signal'] for x in rs),v8_internal_executed=sum(x['v8_internal_signal'] and x['admitted_and_executed'] for x in rs))
v8=[x for x in rows if x['suite'].startswith('v8-')]
internal=[x for x in v8 if x['v8_internal_signal']]
s=dict(total=len(rows),executed=len(covered),remaining=len(rows)-len(covered),source_categories=count(rows),remaining_categories=count([x for x in rows if not x['admitted_and_executed']]),executed_categories=count([x for x in rows if x['admitted_and_executed']]),v8_total=len(v8),v8_internal_signal=len(internal),v8_internal_executed=sum(x['admitted_and_executed'] for x in internal),v8_without_internal_signal=len(v8)-len(internal),v8_without_internal_executed=sum(x['admitted_and_executed'] and not x['v8_internal_signal'] for x in v8),v8_any_intrinsic_lexical=sum(bool(x['signals'].get('v8_intrinsics')) for x in v8),v8_native_flags=sum(bool(x['flags']) for x in v8),by_suite=by)
# Keep concrete native execution / projection evidence separate from lexical classification.
s['v8_projection_counts']={}
for name,dd in [('optimization',M/'jx-v8-portable-optimization-20261127'),('mixed',M/'jx-v8-mixed-projection-20261127'),('direct',M/'jx-v8-direct-recovery-20261127')]:
 a=read(dd/'results.jsonl');s['v8_projection_counts'][name]=dict(executed=len(a),verdicts=dict(collections.Counter(x['verdict'] for x in a)),new_admission=sum(x.get('origin','separated')=='separated' for x in a))
(D/'summary.json').write_text(json.dumps(s,indent=2))
(D/'all-files.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows))
for name,rs in [('jx-executed-manifest', [x for x in rows if x['admitted_and_executed']]),('remaining-portability-review',[x for x in rows if not x['admitted_and_executed']]),('v8-internal-review',internal),('quickjs-reviewed', [x for x in rows if x['suite']=='quickjs'])]:
 (D/(name+'.jsonl')).write_text(''.join(json.dumps(x)+'\n' for x in rs))
with (D/'all-files.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['suite','file','category','executed','old_verdict','new_verdict','v8_internal_signal','signals','flags','dependencies','quickjs_manual'])
 for x in rows:w.writerow([x['suite'],x['file'],x['category'],x['admitted_and_executed'],x['old_verdict'],x['new_verdict'],x['v8_internal_signal'],json.dumps(x['signals']),json.dumps(x['flags']),json.dumps(x['declared_dependencies']),x['quickjs_manual']])
print(json.dumps(s,indent=2))
