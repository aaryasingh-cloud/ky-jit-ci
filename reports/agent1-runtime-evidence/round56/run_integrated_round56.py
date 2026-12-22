import pathlib,json,subprocess,hashlib,re,collections,sys
e=pathlib.Path(__file__).resolve().parent
exe=e/'pinned-round56-libtest'
old=json.loads((e.parent/'round55-physical-vm-ordinary'/'round55-integrated-compare.json').read_text())
want={x.removesuffix(' - should panic') for x in old['all_test_names']}
assert len(want)==257
listing=subprocess.run([str(exe),'--list'],capture_output=True,text=True,check=True)
available={x.rsplit(': test',1)[0] for x in listing.stdout.splitlines() if x.endswith(': test')}
new={x for x in available if any(n in x for n in ('checked_aliases_survive_relocation_and_reject_foreign_or_released_roots','repeated_heap_drop_after_evacuating_and_background_marking','migrated_physical_alias_roots_the_transitive_semantic_graph','migrated_root_bridge_rejects_foreign_native_handle'))}
assert len(new)==4,new
missing=want-available
r=subprocess.run([str(exe),'--exact','--test-threads=1',*sorted((want&available)|new)],capture_output=True,text=True,timeout=240)
(e/'round56-integrated-exact.log').write_text(r.stdout+r.stderr)
status={x.removesuffix(' - should panic'):s for x,s in re.findall(r'^test (.*?) \.\.\. (ok|FAILED|ignored)$',r.stdout,re.M)}
result={'binary_sha256':hashlib.sha256(exe.read_bytes()).hexdigest(),'prior_expected':257,'prior_pass':sum(status.get(x)=='ok' for x in want),'prior_missing':sorted(missing),'new_expected':len(new),'new_pass':sum(status.get(x)=='ok' for x in new),'status_counts':dict(collections.Counter(status.values())),'failed':[x for x,s in status.items() if s!='ok'],'not_run':sorted((want|new)-set(status)),'exit':r.returncode}
(e/'round56-integrated-gate.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2),flush=True)
sys.exit(0 if r.returncode==0 and len(status)==261 and not missing and all(x=='ok' for x in status.values()) else 2)
