#!/usr/bin/env python3
"""Read-only strict VM-only exact official Test262 audit of Agent4 V9 bulk port.
Never changes original source, harness, test ledger or compiler binary. Refuses
publication for any previous-pass loss, scenario/source drift or gate regression.
"""
from __future__ import annotations
from pathlib import Path
import json,collections,hashlib,datetime
R=Path('/root/extraction/dataset/data/ky-jit/ir/reports/agent4-round55-compat')
D=Path('/mnt/sharedata/cargo-target/agent4-round55-compat-20261129')
P=Path('/root/extraction/dataset/test262')
sha=lambda b:hashlib.sha256(b).hexdigest()
read=lambda path:json.loads(path.read_text())
exe=D/'jx-legacy-object-v9'
assert exe.is_file() and exe.stat().st_size>10_000_000
binary_sha=sha(exe.read_bytes())
expected_old='296a82f0003e6189b4af6ec788b34a32bca8ce56239ba814239162733f5002be'
old=[];new=[]
for fam,be in [('Atomics','atomics-v7-after'),('Number','number-v7'),('Error','error-v7'),('Object-getOwnPropertyDescriptor','object-getownprop-v7')]:
 suffix='v9-prev-'+fam
 diff=read(D/('v9-v7-'+fam+'-diff.json'))
 before=D/be/'results.jsonl'
 after=D/suffix/'results.jsonl'
 old.append((fam,diff,before,after))
for fam in ['at','charat','charcodeat','codepointat','indexof','lastindexof','iswellformed','towellformed']:
 suffix='v9-prev-string-'+fam
 diff=read(D/('v9-v7-string-'+fam+'-diff.json'))
 old.append(('String.'+fam,diff,D/('string-'+fam+'-v7/results.jsonl'),D/suffix/'results.jsonl'))
for fam in ['defineProperties','create','hasOwn','fromEntries','getOwnPropertyDescriptors']:
 diff=read(D/('legacy-object-'+fam+'-v9-diff.json'))
 new.append(('Object.'+fam,diff,D/('legacy-object-'+fam+'-v7-before/results.jsonl'),D/('legacy-object-'+fam+'-v9-after/results.jsonl')))
all_items=old+new
all_id=set()
rollup=[]
for fam,diff,before,after in all_items:
 assert diff['source_and_harness_unchanged'] is True,(fam,'hash drift')
 assert diff['before_sha256']==expected_old,(fam,'baseline wrong')
 assert diff['after_sha256']==binary_sha,(fam,'candidate binary drift')
 assert diff['verified_vm_losses']==0,(fam,'previous passing scenario loss',diff['verified_vm_losses'])
 b=[json.loads(line) for line in before.open() if line.strip()]
 a=[json.loads(line) for line in after.open() if line.strip()]
 bi={(r['file'],r['scenario']):r for r in b}
 ai={(r['file'],r['scenario']):r for r in a}
 assert len(bi)==len(b)==len(a)==len(ai)==diff['scenarios'],fam
 assert bi.keys()==ai.keys(),(fam,'scenario IDs changed')
 assert all(x not in all_id for x in ai),('overlap between cohorts',fam)
 all_id.update(ai)
 assert all(bi[k]['source_sha256']==ai[k]['source_sha256'] for k in bi),(fam,'source hashes changed')
 passb={k for k,r in bi.items() if r['status']=='pass' and r['reason']=='verified_vm_execution'}
 passa={k for k,r in ai.items() if r['status']=='pass' and r['reason']=='verified_vm_execution'}
 assert passb.issubset(passa),(fam,'prior VM pass regression')
 assert len(passa-passb)==diff['new_verified_vm_gains'],fam
 assert len(passa)==diff['after_verified_vm'],fam
 rollup.append({'family':fam,'total_exact_scenarios':diff['scenarios'],
   'before_verified_vm':len(passb),'after_verified_vm':len(passa),
   'new_verified_vm_gains':len(passa-passb),'prior_verified_vm_losses':0,
   'after_remaining_counts':dict(collections.Counter(r['status'] for r in a))})
frozen=read(D/'frozen1314-v9/summary.json')
assert frozen['complete'] and frozen['binary_sha256']==binary_sha and frozen['counts']=={'pass':1314}
assert frozen['transitions']=={'pass -> pass':1314}
cohorts={}
for n,expected in [('relational364',364),('temporal18',18),('pad52',52),('trim350',350),('reflect20',20),('regexp274',274)]:
 p=D/('owner-gate-v9-'+n+'/summary.json');s=read(p)
 assert s['binary_sha256']==binary_sha and s['complete'] and s['scenarios']==expected,n
 if n=='regexp274':assert s['counts']=={'pass':256,'unverified':18} and s['transitions']=={'pass -> pass':256,'unverified -> unverified':18}
 else:assert s['counts']=={'pass':expected} and s['transitions']=={'pass -> pass':expected}
 cohorts[n]=s['counts']
probe=(D/'object-bulk-v9-probe.stdout').read_text();tier=(D/'object-bulk-v9-probe.stderr').read_text()
assert probe.count('OBJ_BATCH_PASS:')==42 and 'JX-TIER-ENTER: vm' in tier and 'JX-TIER: vm' in tier
counts={name:sum(x[key] for x in rollup) for name,key in [('total','total_exact_scenarios'),('before','before_verified_vm'),('after','after_verified_vm'),('gains','new_verified_vm_gains'),('losses','prior_verified_vm_losses')]}
assert counts['total']==4718 and counts['before']==2138 and counts['after']==3498 and counts['gains']==1360 and counts['losses']==0,counts
report={'kind':'Agent4_isolated_strict_VM_only_candidate_not_production','utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
 'candidate_executable':str(exe),'binary_sha256':binary_sha,'baseline_executable_sha256':expected_old,'uniform_baseline':'V7 pinned JX VM (same binary for every scenario)',
 'selected_distinct_official_scenarios':counts['total'],'selected_verified_before':counts['before'],
 'selected_verified_after':counts['after'],'new_strict_vm_verified_passes':counts['gains'],
 'previously_passing_scenarios_lost':counts['losses'],'families':rollup,
 'additional_legacy_object_gains':sum(r['new_verified_vm_gains'] for r in rollup if r['family'].startswith('Object.') and r['family']!='Object-getOwnPropertyDescriptor'),
 'strict_frozen_test262':frozen,'owner_accepted_cohorts':cohorts,
 'independent_42_check_vm_oracle_passed':True,
 'migration_source':'src/reference/interpreter/property_ops.rs',
 'migrated_vm_source':'src/vm/ops_legacy_object.rs (isolated shadow)',
 'source_migration_patches':[
  {'path':str(R/'agent4-legacy-object-bulk-v9-combined.patch'),'sha256':sha((R/'agent4-legacy-object-bulk-v9-combined.patch').read_bytes())}],
 'known_limitations':['Object.create descriptor getter executes bounded earlier-VM compatibility path; real guest-call continuation still required',
 'Unverified/failed Test262 scenarios are not counted as passes','No AST interpreter fallback was used for Test262 execution',
 'No live production integration/Metal compiled tier/real multi-agent host certification',
 'The separate full 104193 original pinned baseline remains incomplete']}
out=R/'ROUND55_VERIFIED_V9_BULK.json';out.write_text(json.dumps(report,indent=2))
print('BULK_V9_CERTIFIED',json.dumps(counts),'binary_sha256',binary_sha,'report_sha256',sha(out.read_bytes()),'output',str(out))
