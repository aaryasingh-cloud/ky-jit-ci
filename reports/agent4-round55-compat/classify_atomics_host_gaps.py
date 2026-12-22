#!/usr/bin/env python3
"""Post hoc host-capability evidence, does not rewrite Test262 result statuses.
A missing $262.agent is a host API blocker, not proof of ECMAScript semantics.
"""
import hashlib,json,pathlib,collections
R=pathlib.Path('/root/extraction/dataset/test262')
D=pathlib.Path('/mnt/sharedata/cargo-target/agent4-round55-compat-20261129')
results=D/'atomics-after'/'results.jsonl'
ledger=[];messages=collections.Counter()
for line in results.open():
    row=json.loads(line)
    if row.get('status')!='fail':continue
    diag=(row.get('execution') or {}).get('stderr_tail','')
    if 'TypeError: get_prop of Undefined: cannot read property of null/undefined' not in diag:continue
    source=(R/row['file']).read_bytes()
    if hashlib.sha256(source).hexdigest()!=row['source_sha256']:raise RuntimeError('official source input changed')
    includes=[]
    for f in row.get('includes',[]):
        file=R/'harness'/f
        if file.is_file() and b'$262.agent' in file.read_bytes():includes.append(f)
    if b'$262.agent' not in source and not includes:continue
    ledger.append({'file':row['file'],'scenario':row['scenario'],'source_sha256':row['source_sha256'],'compiled_sha256':row.get('compiled_sha256'),'reason':'requires_unsupplied_262_agent_host_capability','in_source':b'$262.agent' in source,'in_harness_includes':includes,'original_status':row['status'],'original_reason':row['reason'],'raw_diagnostic_tail':diag[-170:]})
    messages[row['file'].split('/')[3]]+=1
assert len(ledger)==224,len(ledger)
out={'NOT_A_PASS_COUNT':True,'original_test_results_unchanged':True,'category':'unsupported_external_host_agent','affected_scenarios':len(ledger),'affected_by_family':dict(messages),'binary_sha256':json.loads((D/'atomics-after'/'summary.json').read_text())['binary_sha256'],'scenarios':ledger}
p=D/'atomics-unsupported-agent-host-evidence.json';p.write_text(json.dumps(out,indent=2));print('HOST_GAP_CASES',len(ledger),'manifest',hashlib.sha256(p.read_bytes()).hexdigest())
