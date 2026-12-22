#!/usr/bin/env python3
"""Check immutable official Test262 IDs, inputs, exact old-to-new transitions.
Treat frontend-only negative parse passes separately from verified VM execution.
Do not claim regression gate acceptance without running the frozen release suite.
"""
import argparse,collections,json,pathlib
P=pathlib.Path

def load(dir):
    man=json.loads((dir/'manifest.json').read_text()); rows={}
    for line in (dir/'results.jsonl').open():
        r=json.loads(line);ident=(r['file'],r['scenario'])
        if ident in rows:raise AssertionError(f'duplicate ID {ident}')
        rows[ident]=r
    return man,rows

def main():
    p=argparse.ArgumentParser();p.add_argument('--before',required=True,type=P);p.add_argument('--after',required=True,type=P);p.add_argument('--out',required=True,type=P);a=p.parse_args()
    bman,old=load(a.before);aman,new=load(a.after)
    if old.keys()!=new.keys():raise AssertionError('scenario ID drift')
    for key in old:
        oldr,newr=old[key],new[key]
        for attr in ['source_sha256','compiled_sha256','header_sha256']:
            if oldr.get(attr)!=newr.get(attr):raise AssertionError(f'input drift {key} {attr}')
    if bman['harness_manifest_sha256']!=aman['harness_manifest_sha256']:raise AssertionError('harness drift')
    transitions=collections.Counter();gains=[];losses=[];remain=[]
    def verified(row):return row['status']=='pass' and row.get('reason')=='verified_vm_execution'
    for key in sorted(old):
        b=old[key];n=new[key];transitions[f"{b['status']} -> {n['status']}"]+=1
        record={'file':key[0],'scenario':key[1],'source_sha256':n['source_sha256'],'before':b['status'],'after':n['status'],'reason':n['reason']}
        if verified(n) and not verified(b):gains.append(record)
        if verified(b) and not verified(n):losses.append(record)
        if not verified(n):remain.append(record)
    out={'family':aman.get('family'),'scenarios':len(old),'before_sha256':bman['binary_sha256'],'after_sha256':aman['binary_sha256'],'source_and_harness_unchanged':True,'before_verified_vm':sum(map(verified,old.values())),'after_verified_vm':sum(map(verified,new.values())),'new_verified_vm_gains':len(gains),'verified_vm_losses':len(losses),'transitions':dict(transitions),'gains':gains,'losses':losses,'not_verified_after':remain}
    a.out.write_text(json.dumps(out,indent=2));print(json.dumps({k:out[k] for k in ['family','scenarios','before_verified_vm','after_verified_vm','new_verified_vm_gains','verified_vm_losses','transitions']},indent=2))
if __name__=='__main__':main()
