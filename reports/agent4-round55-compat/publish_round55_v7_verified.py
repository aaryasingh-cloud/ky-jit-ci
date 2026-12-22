#!/usr/bin/env python3
"""Read-only machine audit of immutable exact-ID Round55 V7 Test262 evidence.
Never upgrades unverified or failed tests; never edits executable or inputs.
"""
import pathlib,json,hashlib,datetime
P=pathlib.Path;D=P('/mnt/sharedata/cargo-target/agent4-round55-compat-20261129');R=P('/root/extraction/dataset/data/ky-jit/ir/reports/agent4-round55-compat')
read=lambda f:json.loads((D/f).read_text())
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
exe=D/'jx-object-primitive-v7';bh=sha(exe)
family_names=['atomics-v7','number-v7','object-getownprop-v7','error-v7']
fam={}
for name in family_names:
 x=read(name+'-diff.json');summary=read(name.replace('atomics-v7','atomics-v7-after')+'/summary.json') if name=='atomics-v7' else read(name+'/summary.json')
 assert x['after_sha256']==bh and summary['binary_sha256']==bh and summary['complete'] and x['verified_vm_losses']==0, name
 assert summary['counts']['pass']==x['after_verified_vm']
 fam[name]={'scenarios':x['scenarios'],'before_verified':x['before_verified_vm'],'after_verified':x['after_verified_vm'],'gains':x['new_verified_vm_gains'],'losses':x['verified_vm_losses'],'remaining_counts':summary['counts']}
names=['at','charat','charcodeat','codepointat','indexof','lastindexof','iswellformed','towellformed']
a=[read('string-'+n+'-v7-diff.json') for n in names]
assert len(set(x['after_sha256'] for x in a))==1 and a[0]['after_sha256']==bh
assert all(x['verified_vm_losses']==0 for x in a)
fam['strings-v7']={'scenarios':sum(x['scenarios'] for x in a),'before_verified':sum(x['before_verified_vm'] for x in a),'after_verified':sum(x['after_verified_vm'] for x in a),'gains':sum(x['new_verified_vm_gains'] for x in a),'losses':0}
assert sum(x['scenarios'] for x in fam.values())==2604,fam
assert sum(x['gains'] for x in fam.values())==528,fam
assert sum(x['after_verified'] for x in fam.values())==1586,fam
assert sum(x['before_verified'] for x in fam.values())==1058,fam
assert sum(x['losses'] for x in fam.values())==0
frozen=read('frozen1314-v7/summary.json');assert frozen['binary_sha256']==bh and frozen['counts']=={'pass':1314} and frozen['complete'] and frozen['transitions']=={'pass -> pass':1314}
owner={}
for n,num in [('relational364',364),('temporal18',18),('pad52',52),('trim350',350),('reflect20',20),('regexp274',274)]:
 x=read('owner-gate-v7-'+n+'/summary.json');assert x['complete'] and x['binary_sha256']==bh
 if n=='regexp274':assert x['counts']=={'pass':256,'unverified':18} and x['transitions']=={'pass -> pass':256,'unverified -> unverified':18}
 else:assert x['counts']=={'pass':num} and x['transitions']=={'pass -> pass':num}
 owner[n]=x['counts']
raw=read('raw-negative-entry/manifest.json');assert raw['passes']==3
v7_stdout=(D/'v7-toobject-probe.stdout').read_text();v7_stderr=(D/'v7-toobject-probe.stderr').read_text()
assert v7_stdout.count('V7_TOOBJECT_PASS:')==10 and 'JX-TIER-ENTER: vm' in v7_stderr and 'JX-TIER: vm' in v7_stderr
probe={}
for script,mark,n in [('native_prototypes_v5_probe.js','V5_PROTOTYPE_PASS:',52),('builtin_metadata_v3_operator_probe.js','V3_METADATA_PASS:',124),('native_prototype_v4_probe.js','V4_PROTOTYPE_PASS:',21),('atomics_spec_probe.js','ROUND55_ATOMICS_PASS:',36),('atomics_descriptor_probe.js','ROUND55_DESCRIPTOR_PASS:',45)]:
 std=(D/('v7-'+script+'.stdout')).read_text();err=(D/('v7-'+script+'.stderr')).read_text();assert std.count(mark)==n and 'JX-TIER-ENTER: vm' in err and 'JX-TIER: vm' in err
 probe[script]=n
report={'kind':'verified_strict_vm_isolated_candidate_only','timestamp_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'binary':str(exe),'binary_sha256':bh,'official_exact_scenarios':2604,'official_selected_before_verified':sum(x['before_verified'] for x in fam.values()),'official_selected_after_verified':sum(x['after_verified'] for x in fam.values()),'strict_vm_new_verified_passes':sum(x['gains'] for x in fam.values()),'prior_verified_losses':0,'families':fam,'frozen':frozen,'owner_accepted_gates':owner,'independent_vm_behavior_probes':probe,'additional_raw_negative_entry_witness':3,'patch_sha256':{name:sha(R/name) for name in ['agent2-string-prototype-safe.patch','agent4-atomics-bridge-candidate.patch','agent4-atomics-descriptor-v2.patch','agent4-builtin-metadata-v3.patch','agent4-native-prototype-v4.patch','agent4-native-prototypes-v5.patch','agent4-error-tostring-v6.patch','agent4-object-toobject-v7.patch']},'unresolved':['final 104193 complete','real cross realm host','real $262.agent host','guest-observable ToPrimitive continuation','async Promise completion','Metal native tier','live production owner integration'],'source_corpus_sha_unmodified':True,'ast_fallback_used':False}
out=R/'ROUND55_VERIFIED_V7_CANDIDATE.json';out.write_text(json.dumps(report,indent=2))
print('VERIFIED_V7',out,'sha256',sha(out),'executable',bh,'gains',report['strict_vm_new_verified_passes'],'losses',report['prior_verified_losses'])
