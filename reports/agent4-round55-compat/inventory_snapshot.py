#!/usr/bin/env python3
"""Conservative root-cause candidates from a *partial* official strict-VM ledger.
All exact IDs and per-row source hashes remain in original results.jsonl.
Only explicit diagnostic/verifier signatures are classified; nonzero exit is unknown.
"""
import argparse,collections,json,pathlib,re
P=pathlib.Path

def family(path):
    parts=path.split('/')
    if 'prototype' in parts:
        i=parts.index('prototype')
        return '/'.join(parts[1:min(i+2,len(parts))])
    return '/'.join(parts[1:4])

def category(r):
    s=(r.get('execution') or {}).get('stderr_tail','')
    if r.get('status')=='pass':return 'verified_pass' if r.get('reason')!='frontend_parse_negative' else 'frontend_parse_negative'
    if r.get('reason')=='unsupported_host_api':return 'unsupported_host_feature'
    if r.get('reason')=='timeout':return 'timeout_requires_reproduction'
    if r.get('reason') in ('host_failure','signal_or_crash','unexpected_exit','spawn_error'):
        if 'no dominating def' in s:return 'verifier_undefined_register_agent3'
        if 'lowered bytecode failed verification' in s:return 'verifier_failure_agent3'
        return 'crash_or_infrastructure_triage'
    if r.get('reason')=='runtime_error_type_mismatch_or_unclassified':return 'negative_exception_mismatch'
    if r.get('status')=='unverified':return 'unverified_needs_evidence'
    if r.get('reason')=='nonzero_exit':
        if 'Undefined is not a function' in s:return 'callable_dispatch_candidate_unproven'
        if 'not supported' in s or 'requires continuation' in s:return 'unsupported_path_candidate_unproven'
        return 'runtime_failure_requires_reproduction'
    return 'other_requires_reproduction'

def main():
    a=argparse.ArgumentParser();a.add_argument('--results',type=P,required=True);a.add_argument('--out',type=P,required=True);args=a.parse_args()
    summarypath=args.results.parent/'summary.json';live=json.loads(summarypath.read_text());status=collections.Counter();groups=collections.defaultdict(lambda:collections.Counter());samples=collections.defaultdict(list);count=0
    for line in args.results.open():
        try:r=json.loads(line)
        except json.JSONDecodeError:break
        count+=1;stat=r.get('status','missing');status[stat]+=1
        cat=category(r);fam=family(r['file']);groups[cat][fam]+=1
        if len(samples[cat])<10 and stat!='pass':
            samples[cat].append({'file':r['file'],'scenario':r['scenario'],'source_sha256':r.get('source_sha256'),'reason':r.get('reason'),'diagnostic':(r.get('execution') or {}).get('stderr_tail','')[-250:]})
    out={'not_certified_complete':not live.get('complete',False),'ledger_scenarios_observed':count,'declared_total_scenarios':live.get('discovered_scenarios'),'binary_sha256':live.get('binary_sha256'),'counts':dict(status),'classifications':{k:sum(v.values()) for k,v in groups.items()},'families':{k:dict(v.most_common(60)) for k,v in groups.items()},'samples':samples}
    args.out.write_text(json.dumps(out,indent=2))
    print('OBSERVED',count,'of',live.get('discovered_scenarios'),'complete',live.get('complete'),flush=True)
    for k,v in sorted(out['classifications'].items(),key=lambda t:-t[1]):print(v,k)
if __name__=='__main__':main()
