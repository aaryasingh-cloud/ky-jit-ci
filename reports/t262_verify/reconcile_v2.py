#!/usr/bin/env python3
"""Reconcile native revision-2 evidence with independent engine results.

Agreement is corroboration, not proof of ECMAScript semantics. A reference
pass never promotes a JX failure or unsupported test to JX pass.
"""
import argparse,collections,json,pathlib
import native_supervisor_v2 as supervisor
import trusted_verify as base
P=pathlib.Path
def load(p):
    rows={}
    for line in p.open():
        r=json.loads(line,object_pairs_hook=supervisor.unique_json)
        k=(r['file'],r['scenario'])
        if k in rows:raise ValueError('duplicate scenario: '+str(k))
        rows[k]=r
    return rows
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=P,required=True);ap.add_argument('--native',type=P,required=True);ap.add_argument('--reference',type=P,required=True);ap.add_argument('--out',type=P,required=True);a=ap.parse_args()
    ns=json.loads((a.native/'summary.json').read_text());rs=json.loads((a.reference/'v8-summary.json').read_text())
    assert ns['complete'] and rs['complete'] and ns['audit_revision']==2
    assert ns['suite_sha256']==supervisor.suite_digest(a.root)
    assert ns['supervisor_sha256']==base.digest(P(supervisor.__file__))
    assert ns['helper_sha256']==base.digest(P(base.__file__))
    assert ns['binary_sha256']==base.digest(a.native.parent/'jx-test262')
    n=load(a.native/'results.jsonl');v=load(a.reference/'v8-results.jsonl')
    assert set(n)==set(v)==set(supervisor.plan(a.root))
    assert len(n)==ns['expected']==rs['expected']==103352
    native_counts=collections.Counter();ref_counts=collections.Counter();paired=collections.Counter();dispositions=collections.Counter();unresolved_reasons=collections.Counter()
    a.out.mkdir(exist_ok=False,parents=True)
    with (a.out/'reconciliation.jsonl').open('x') as ledger:
        for (file,scenario),r in n.items():
            original=(a.root/file).read_bytes();hash_=base.sha(original);meta=base.metadata(original)
            x=v[file,scenario];assert r['source_sha256']==hash_
            if 'source_sha256' in x:assert x['source_sha256']==hash_
            for name,hash_ in r.get('includes',{}).items():assert base.digest(a.root/'harness'/name)==hash_
            status=r['status'];ref=x['v8']
            features=set(meta.get('features',[]))
            ref_unsupported=sorted(features & {'IsHTMLDDA','joint-iteration','source-phase-imports-module-source'})
            if 'native' in r:
                assert supervisor.verdict(r['native'],meta,scenario)==(status,r['reason'])
            assert status in ('pass','fail','unverified') and ref in ('pass','fail','inconclusive')
            native_counts[status]+=1;ref_counts[ref]+=1;paired[status+'->'+ref]+=1
            if status=='pass' and ref=='pass' and not ref_unsupported:disposition='corroborated_pass'
            elif status=='pass':disposition='pass_needs_review'
            elif status=='fail' and ref=='pass' and not ref_unsupported:disposition='strong_failure_candidate'
            elif status=='fail':disposition='failure_needs_review'
            else:disposition='unverified_jx'
            dispositions[disposition]+=1
            if disposition!='corroborated_pass':unresolved_reasons[(disposition,r['reason'])]+=1
            ledger.write(json.dumps(dict(file=file,scenario=scenario,jx=status,reference=ref,disposition=disposition,jx_reason=r['reason'],reference_reason=x.get('reason'),reference_unsupported=ref_unsupported,reference_diagnostic=x.get('evidence',{}).get('diagnostic'),features=meta.get('features',[])))+'\n')
    assert dict(native_counts)==ns['counts']
    expected_ref=collections.Counter()
    for k,c in rs['transitions'].items():expected_ref[k.split('->')[1]]+=c
    assert ref_counts==expected_ref
    result=dict(total=len(n),native=dict(native_counts),reference=dict(ref_counts),transitions=dict(paired),dispositions=dict(dispositions),native_pass_pct=100*native_counts['pass']/len(n),corroborated_pass_pct=100*dispositions['corroborated_pass']/len(n),unresolved_reasons=[dict(disposition=k[0],reason=k[1],count=c) for k,c in unresolved_reasons.most_common()],native_ledger_sha256=base.digest(a.native/'results.jsonl'),reference_ledger_sha256=base.digest(a.reference/'v8-results.jsonl'))
    (a.out/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
