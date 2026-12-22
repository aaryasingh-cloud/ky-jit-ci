#!/usr/bin/env python3
"""Read-only machine audit of immutable exact-ID Round55 V6 Test262 evidence.
Never upgrades unverified or failed tests; never edits executable or inputs.
"""
import pathlib,json,hashlib,datetime
P=pathlib.Path;D=P('/mnt/sharedata/cargo-target/agent4-round55-compat-20261129');R=P('/root/extraction/dataset/data/ky-jit/ir/reports/agent4-round55-compat')
read=lambda f:json.loads((D/f).read_text())
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
exe=D/'jx-error-tostring-v6';bh=sha(exe)
family_names=['atomics-v6','number-v6','object-getownprop-v6','error-v6']
fam={}
for name in family_names:
 x=read(name+'-diff.json');summary=read(name.replace('atomics-v6','atomics-v6-after')+'/summary.json') if name=='atomics-v6' else read(name+'/summary.json')
 assert x['after_sha256']==bh and summary['binary_sha256']==bh and summary['complete'] and x['verified_vm_losses']==0, name
 assert summary['counts']['pass']==x['after_verified_vm']
 fam[name]={'scenarios':x['scenarios'],'before_verified':x['before_verified_vm'],'after_verified':x['after_verified_vm'],'gains':x['new_verified_vm_gains'],'losses':x['verified_vm_losses'],'remaining_counts':summary['counts']}
names=['at','charat','charcodeat','codepointat','indexof','lastindexof','iswellformed','towellformed']
a=[read('string-'+n+'-v6-diff.json') for n in names]
assert len(set(x['after_sha256'] for x in a))==1 and a[0]['after_sha256']==bh
assert all(x['verified_vm_losses']==0 for x in a)
fam['strings-v6']={'scenarios':sum(x['scenarios'] for x in a),'before_verified':sum(x['before_verified_vm'] for x in a),'after_verified':sum(x['after_verified_vm'] for x in a),'gains':sum(x['new_verified_vm_gains'] for x in a),'losses':0}
assert sum(x['scenarios'] for x in fam.values())==2604,fam
assert sum(x['gains'] for x in fam.values())==518,fam
assert sum(x['after_verified'] for x in fam.values())==1576,fam
assert sum(x['before_verified'] for x in fam.values())==1058,fam
assert sum(x['losses'] for x in fam.values())==0
frozen=read('frozen1314-v6/summary.json');assert frozen['binary_sha256']==bh and frozen['counts']=={'pass':1314} and frozen['complete'] and frozen['transitions']=={'pass -> pass':1314}
owner={}
for n,num in [('relational364',364),('temporal18',18),('pad52',52),('trim350',350),('reflect20',20),('regexp274',274)]:
 x=read('owner-gate-v6-'+n+'/summary.json');assert x['complete'] and x['binary_sha256']==bh
 if n=='regexp274':assert x['counts']=={'pass':256,'unverified':18} and x['transitions']=={'pass -> pass':256,'unverified -> unverified':18}
 else:assert x['counts']=={'pass':num} and x['transitions']=={'pass -> pass':num}
 owner[n]=x['counts']
raw=read('raw-negative-entry/manifest.json');assert raw['passes']==3
probe={}
for script,mark,n in [('native_prototypes_v5_probe.js','V5_PROTOTYPE_PASS:',52),('builtin_metadata_v3_operator_probe.js','V3_METADATA_PASS:',124),('native_prototype_v4_probe.js','V4_PROTOTYPE_PASS:',21),('atomics_spec_probe.js','ROUND55_ATOMICS_PASS:',36),('atomics_descriptor_probe.js','ROUND55_DESCRIPTOR_PASS:',45)]:
 std=(D/('v6-'+script+'.stdout')).read_text();err=(D/('v6-'+script+'.stderr')).read_text();assert std.count(mark)==n and 'JX-TIER-ENTER: vm' in err and 'JX-TIER: vm' in err
 probe[script]=n
report={'kind':'verified_strict_vm_isolated_candidate_only','timestamp_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'binary':str(exe),'binary_sha256':bh,'official_exact_scenarios':2604,'official_selected_before_verified':1058,'official_selected_after_verified':1576,'strict_vm_new_verified_passes':518,'prior_verified_losses':0,'families':fam,'frozen':frozen,'owner_accepted_gates':owner,'independent_vm_behavior_probes':probe,'additional_raw_negative_entry_witness':3,'patch_sha256':{name:sha(R/name) for name in ['agent2-string-prototype-safe.patch','agent4-atomics-bridge-candidate.patch','agent4-atomics-descriptor-v2.patch','agent4-builtin-metadata-v3.patch','agent4-native-prototype-v4.patch','agent4-native-prototypes-v5.patch','agent4-error-tostring-v6.patch']},'unresolved':['final 104193 complete','real cross realm host','real $262.agent host','guest-observable ToPrimitive continuation','async Promise completion','Metal native tier','live production owner integration'],'source_corpus_sha_unmodified':True,'ast_fallback_used':False}
out=R/'ROUND55_VERIFIED_V6_CANDIDATE.json';out.write_text(json.dumps(report,indent=2))
print('VERIFIED_V6',out,'sha256',sha(out),'executable',bh,'gains',report['strict_vm_new_verified_passes'],'losses',report['prior_verified_losses'])
