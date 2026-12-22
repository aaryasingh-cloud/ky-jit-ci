#!/usr/bin/env python3
"""Strict-VM-only replay of the eight frozen source-phase module-code failures."""
import concurrent.futures, collections, hashlib, importlib.util, json, pathlib, sys
P=pathlib.Path
repo=P(__file__).resolve().parents[1]
root=P('/root/extraction/dataset/test262')
baseline=P('/mnt/sharedata/worktrack/agent3-host-resolution-20261129/module-integrated-0546/rows.json')
spec=importlib.util.spec_from_file_location('strict',repo/'reports/tier_audit/strict_vm_test262_replay.py')
strict=importlib.util.module_from_spec(spec);spec.loader.exec_module(strict)
strict.controls()
trusted=strict.trusted;trusted.run=strict.vm_run
binary=P(sys.argv[1]).resolve();out=P(sys.argv[2])
out.mkdir(parents=True,exist_ok=False);work=out/'work';work.mkdir()
base=json.loads(baseline.read_text())
tasks=sorted({(r['file'],r['scenario']) for r in base if r['status']=='fail'})
assert len(tasks)==8
assert all('source-phase-import/' in f or 'namespace-unambiguous-if-import-source-and-export.js' in f for f,_ in tasks)
sources={f:trusted.digest(root/f) for f,_ in tasks}
bh=trusted.digest(binary);harness=trusted.manifest(root/'harness')
manifest={'scenario_count':len(tasks),'baseline_ledger_sha256':trusted.digest(baseline),'binary_sha256':bh,
          'source_hashes':sources,'harness_hashes':harness,
          'scenario_pairs':[list(x) for x in tasks]}
(out/'manifest.json').write_text(json.dumps(manifest,indent=2))
def test(task):
    row=trusted.assess(task,root,binary,3,work)
    row['status'],row['reason']=strict.certify(row)
    return row
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    rows=list(pool.map(test,tasks))
assert trusted.digest(binary)==bh and trusted.manifest(root/'harness')==harness
assert all(trusted.digest(root/f)==v for f,v in sources.items())
(out/'rows.json').write_text(json.dumps(rows,indent=2))
summary={'binary_sha256':bh,'scenarios':len(rows),'counts':dict(collections.Counter(r['status'] for r in rows))}
(out/'summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary),flush=True)
for row in rows:print(row['status'],row['file'],row['scenario'],row['reason'],flush=True)
