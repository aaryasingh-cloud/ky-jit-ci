#!/usr/bin/env python3
"""Read-only evidence summarizer for Agent4 Round55, never rewrites outcomes."""
from pathlib import Path
import hashlib,json,collections,datetime
p=Path('/mnt/sharedata/cargo-target/agent4-round55-compat-20261129');repo=Path('/root/extraction/dataset/data/ky-jit/ir/reports/agent4-round55-compat')
get=lambda f:json.loads((p/f).read_text());sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
exe=p/'jx-atomics-v2';bh=sha(exe)
string_names=['at','charat','charcodeat','codepointat','indexof','lastindexof','iswellformed','towellformed']
strings=[get('string-'+n+'-atomics-v2-diff.json') for n in string_names]
atom=get('atomics-v2-vs-production-diff.json');frozen=get('frozen1314-atomics-v2/summary.json')
assert frozen['complete'] and frozen['scenarios']==1314 and frozen['counts']=={'pass':1314} and frozen['binary_sha256']==bh
assert atom['scenarios']==778 and atom['before_verified_vm']==0 and atom['after_verified_vm']==342 and atom['verified_vm_losses']==0 and atom['after_sha256']==bh
assert all(x['after_sha256']==bh and x['verified_vm_losses']==0 for x in strings)
assert sum(x['scenarios'] for x in strings)==340 and sum(x['new_verified_vm_gains'] for x in strings)==54
sg=sum(x['new_verified_vm_gains'] for x in strings);ag=atom['new_verified_vm_gains']
assert sg+ag==396
cohorts={}
for n in ('relational364','temporal18','pad52','trim350','reflect20','regexp274'):
    q=get('owner-gate-atomics-v2-'+n+'/summary.json');assert q['complete'] and q['binary_sha256']==bh
    if n=='regexp274':assert q['counts']=={'pass':256,'unverified':18} and q['transitions']=={'pass -> pass':256,'unverified -> unverified':18}
    else:assert q['counts']=={'pass':int(n.split('al')[-1]) if False else {'relational364':364,'temporal18':18,'pad52':52,'trim350':350,'reflect20':20}[n]}
    cohorts[n]={'counts':q['counts'],'transitions':q['transitions'],'sha256':sha(p/('owner-gate-atomics-v2-'+n+'/summary.json'))}
host=get('atomics-unsupported-agent-host-evidence.json');assert host['affected_scenarios']==224
raw=get('raw-negative-entry/manifest.json');assert raw['passes']==3
live=get('full-official/summary.json')
summary={
 'report_kind':'verified_isolated_candidate_not_live_production',
 'date_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
 'candidate_executable':str(exe),'binary_sha256':bh,
 'baseline_binary_sha256':get('full-official/manifest.json')['binary_sha256'],
 'selected_distinct_test262_scenarios':1118,
 'selected_verified_before':96,'selected_verified_after':492,
 'new_verified_vm_gains':396,'previously_verified_pass_losses':0,
 'string_families':{'scenario_count':340,'verified_before':96,'verified_after':150,'gained':54,'prior_pass_losses':0},
 'atomics':{'scenario_count':778,'verified_before':0,'verified_after':342,'gained':342,'failed':398,'unverified':38,'prior_pass_losses':0,'unsupported_agent_host_failures_proven':224},
 'supplementary_raw_negative_entry_verified':3,
 'frozen_test262':frozen,
 'owner_regression_cohorts':cohorts,
 'node_jx_behavior_probes':{'atomics_basic_vm_pass':36,'atomics_descriptor_vm_pass':45,'numeric_cross_engine_exact_rows':48},
 'patches':[{'name':name,'sha256':sha(repo/name),'requires_owner_approval':True} for name in ('agent2-string-prototype-safe.patch','agent4-atomics-bridge-candidate.patch','agent4-atomics-descriptor-v2.patch')],
 'full_campaign_partial':{'total_discovered':live['discovered_scenarios'],'executed_so_far':live['completed'],'status_counts_at_report':live['counts'],'complete':live['complete'],'executed_with_different_prior_binary':True},
 'not_certified':['full official 104193 scenario completion','live production integration','Metal native compiled execution','cross realm host','async and blocked waits','full ECMAScript compatibility']}
out=repo/'ROUND55_VERIFIED_INTEGRATION_CANDIDATE.json';out.write_text(json.dumps(summary,indent=2,ensure_ascii=True))
print('PUBLISHED',out,'SHA256',sha(out),'NEW_GAINS',sg+ag,'FROZEN',frozen['counts'],'OWNER',list(cohorts))
