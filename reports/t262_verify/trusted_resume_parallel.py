#!/usr/bin/env python3
"""Resume frozen verifier without changing its test semantics or discarding results."""
import concurrent.futures as cf, collections, hashlib, json, os, pathlib, time, shutil
import trusted_verify as v
D=pathlib.Path(__file__).resolve().parent
out=D/'full'; root=D/'suite'; binary=D/'jx'; ledger=out/'results.jsonl'
meta=json.loads((out/'manifest.json').read_text())
assert v.digest(binary)==meta['binary_sha256'], 'binary mismatch'
assert v.digest(D/'trusted_verify.py')==meta['runner_sha256'], 'verifier mismatch'
assert v.manifest(root)==meta['suite_sha256'], 'suite mismatch'
tasks=[(r['file'],r['scenario']) for r in map(json.loads,(out/'scenarios.jsonl').read_text().splitlines())]
expected=set(tasks); assert len(tasks)==len(expected)==meta['expected']
src={}
with (D/'source-full.jsonl').open() as f:
    for r in map(json.loads,f):
        key=(r['file'],r['scenario'])
        assert r['preserved'] and key not in src
        src[key]=r['source_sha256']
assert set(src)==expected
seen=set(); counts=collections.Counter(); reasons=collections.Counter()
def accept(row):
    key=(row['file'],row['scenario'])
    assert key in expected and key not in seen and row['source_sha256']==src[key],key
    assert row['status'] in ('pass','fail','unverified')
    seen.add(key);counts[row['status']]+=1;reasons[row['reason']]+=1
# Original process must be stopped first. Save and truncate only an incomplete
# final record if shutdown interrupted a buffered write; never drop a valid row.
with ledger.open('r+b') as f:
    while True:
        pos=f.tell(); line=f.readline()
        if not line:break
        try:r=json.loads(line)
        except (ValueError,UnicodeDecodeError):
            assert not f.read(1), 'corrupt nonfinal record'
            (out/'interrupted-tail.bin').write_bytes(line)
            f.seek(pos);f.truncate();break
        accept(r)
        if not line.endswith(b'\n'):
            f.seek(0,2);f.write(b'\n');break
    f.flush();os.fsync(f.fileno())
pending=[t for t in tasks if t not in seen]
resume=dict(resumed_at=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),preserved=len(seen),remaining=len(pending),workers=10,original_verifier_sha256=meta['runner_sha256'],resume_runner_sha256=v.digest(pathlib.Path(__file__)),timeout=meta['timeout'])
with (out/'resume-history.jsonl').open('a') as f:f.write(json.dumps(resume)+'\n')
print('RESUME',json.dumps(resume),flush=True)
def report(complete=False):
    summary=dict(expected=len(tasks),completed=len(seen),counts=dict(counts),reasons=dict(reasons),complete=complete,binary_sha256=meta['binary_sha256'],suite_sha256=meta['suite_sha256'],metadata_unverified=len(meta['metadata_unverified']),workers=10,updated_at=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    p=out/'summary.resume.tmp';p.write_text(json.dumps(summary,indent=2));p.replace(out/'summary.json')
    print(json.dumps(summary),flush=True)
report()
with ledger.open('a', buffering=1) as f, cf.ThreadPoolExecutor(max_workers=10) as pool:
    it=iter(pending); active={}
    def submit():
        t=next(it,None)
        if t is not None:active[pool.submit(v.assess,t,root,binary,meta['timeout'],out/'work')]=t
    for _ in range(10):submit()
    last=time.monotonic()
    while active:
        done,_=cf.wait(active,timeout=5,return_when=cf.FIRST_COMPLETED)
        for fut in done:
            t=active.pop(fut);row=fut.result()
            assert (row['file'],row['scenario'])==t
            accept(row);f.write(json.dumps(row,ensure_ascii=True)+'\n');submit()
        if time.monotonic()-last>=5:
            f.flush();os.fsync(f.fileno());report();last=time.monotonic()
    f.flush();os.fsync(f.fileno())
assert seen==expected
assert v.digest(binary)==meta['binary_sha256'] and v.manifest(root)==meta['suite_sha256']
report(True)
result=dict(reconciled_scenarios=len(seen),all_original_source_hashes_match=True,summary=json.loads((out/'summary.json').read_text()))
(D/'reconciled.json').write_text(json.dumps(result,indent=2))
print('COMPLETE',json.dumps(result),flush=True)
