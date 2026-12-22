#!/usr/bin/env python3
"""Strict VM-only supplementary evidence for raw Annex B first-line negative tests.
Preserves official source and first-line parsing. An instrumented *second* VM
execution inserts a uniquely hashed entry marker immediately before the
original explicit runtime throw, requiring the original error type unchanged.
Only these three known raw Test262 cases are in scope; no result is credited
from an unsupported feature, missing tier evidence, or changed source bytes.
"""
import pathlib,hashlib,json,tempfile,subprocess,importlib.util,sys
P=pathlib.Path
ROOT=P('/root/extraction/dataset/test262')
VER=P('/root/extraction/dataset/data/ky-jit/ir/reports/tier_audit/strict_vm_test262_replay.py')
spec=importlib.util.spec_from_file_location('strict_witness',VER)
t=importlib.util.module_from_spec(spec);sys.modules[spec.name]=t;spec.loader.exec_module(t)
BASE=P('/mnt/sharedata/cargo-target/agent4-round55-compat-20261129')
BINARY=BASE/'jx-production-before'
OUT=BASE/'raw-negative-entry'
IDS=[f'test/annexB/language/comments/single-line-html-close-first-line-{i}.js' for i in (1,2,3)]

def main():
    t.controls();OUT.mkdir(exist_ok=False)
    work=OUT/'work';work.mkdir()
    bh=t.trusted.digest(BINARY)
    rows=[]
    for rel in IDS:
        raw=(ROOT/rel).read_bytes()
        h=hashlib.sha256(raw).hexdigest()
        meta=t.trusted.metadata(raw)
        assert meta['flags']==['raw'] and meta['negative']=={'phase':'runtime','type':'EvalError'},meta
        anchor=b'throw new EvalError("This is not in a comment");'
        if raw.count(anchor)!=1:raise AssertionError('not the unique expected runtime throw')
        marker='ROUND55_RAW_ENTER_'+hashlib.sha256((rel+h).encode()).hexdigest()[:24]
        altered=raw.replace(anchor,('print("'+marker+'");\n').encode()+anchor)
        assert altered[:altered.index(('print("'+marker).encode())] == raw[:raw.index(anchor)]
        file=work/('raw-'+str(len(rows))+'.js')
        file.write_bytes(raw)
        first=t.vm_run(BINARY,[str(file)],4,work)
        file.write_bytes(altered)
        second=t.vm_run(BINARY,[str(file)],4,work)
        initial=hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==h
        good_first=(first.get('code')==1 and t.trusted.errtype(first)=='EvalError'
                    and first.get('tier_evidence')=={'entered':['vm'],'completed':[],'backend':[]})
        good_second=(second.get('code')==1 and t.trusted.errtype(second)=='EvalError'
                     and second.get('tier_evidence')=={'entered':['vm'],'completed':[],'backend':[]}
                     and second['stdout'].splitlines()==[marker])
        status='pass' if initial and good_first and good_second else 'unverified'
        rows.append({'file':rel,'scenario':'default','source_sha256':h,'instrumented_sha256':hashlib.sha256(altered).hexdigest(),'status':status,'reason':'verified_raw_negative_entry' if status=='pass' else 'entry_or_error_type_mismatch','original':t.trusted.evidence(first),'witness':t.trusted.evidence(second),'marker':marker})
    if t.trusted.digest(BINARY)!=bh:raise AssertionError('binary hash drift')
    manifest={'binary_sha256':bh,'verifier_sha256':t.trusted.digest(VER),'strict_vm':True,'original_sources_preserved':True,'original_harness_not_used':True,'scenarios':len(rows),'passes':sum(x['status']=='pass' for x in rows)}
    (OUT/'results.json').write_text(json.dumps(rows,indent=2))
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps(manifest,indent=2))
    if manifest['passes']!=3:raise SystemExit(1)
if __name__=='__main__':main()
