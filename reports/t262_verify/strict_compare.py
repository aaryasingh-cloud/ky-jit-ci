#!/usr/bin/env python3
"""Reexecute exact strict-harness scenarios; never promote untested results.
Targeted deltas are not an aggregate candidate score. Full mode certifies
the complete immutable scenario ledger using the frozen assessor."""
import argparse, collections, concurrent.futures as cf, hashlib, importlib.util, json, os, pathlib, sys, time
P=pathlib.Path
p=argparse.ArgumentParser()
p.add_argument('--baseline',type=P,required=True)
p.add_argument('--jx',type=P,required=True)
p.add_argument('--out',type=P,required=True)
p.add_argument('--workers',type=int,default=6)
p.add_argument('--full',action='store_true')
p.add_argument('--nonpass-only',action='store_true')
p.add_argument('--prefix',action='append',default=[])
p.add_argument('--reason',action='append',default=[])
p.add_argument('--limit',type=int)
a=p.parse_args()
base=a.baseline.resolve()
out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
tmp=out/'work';tmp.mkdir(exist_ok=True)
root=(base/'suite').resolve();binary=a.jx.resolve()
spec=importlib.util.spec_from_file_location('frozen_trusted_verify',base/'trusted_verify.py')
v=importlib.util.module_from_spec(spec);spec.loader.exec_module(v)
meta=json.loads((base/'full/manifest.json').read_text())
summary=json.loads((base/'full/summary.json').read_text())
assert summary['complete'] and summary['completed']==meta['expected']==104193
assert v.digest(base/'trusted_verify.py')==meta['runner_sha256']
assert v.manifest(root)==meta['suite_sha256']
before={}
with (base/'full/results.jsonl').open() as f:
    for row in map(json.loads,f):
        k=(row['file'],row['scenario'])
        assert k not in before
        before[k]=(row['status'],row['source_sha256'],row['reason'])
assert len(before)==meta['expected']
assert dict(collections.Counter(x[0] for x in before.values()))==summary['counts']
assert a.full or a.nonpass_only or a.prefix or a.reason
assert not a.full or not (a.nonpass_only or a.prefix or a.reason or a.limit)
selected=sorted(k for k,(s,_,r) in before.items() if
    (not a.nonpass_only or s!='pass') and
    (not a.prefix or any(k[0].startswith(x) for x in a.prefix)) and
    (not a.reason or r in a.reason))
if a.limit:selected=selected[:a.limit]
assert selected
assert 1<=a.workers<=10
bh=v.digest(binary)
m=dict(binary=str(binary),binary_sha256=bh,suite_sha256=meta['suite_sha256'],
       runner_sha256=meta['runner_sha256'],timeout=meta['timeout'],expected=len(selected),
       full=a.full,baseline_counts=summary['counts'],workers=a.workers,
       selection_sha256=v.sha(json.dumps(selected).encode()))
mp=out/'manifest.json'
if mp.exists():assert json.loads(mp.read_text())==m
else:mp.write_text(json.dumps(m,indent=2))
selected=set(selected);seen=set();counts=collections.Counter();trans=collections.Counter();gained=[];lost=[]
def accept(r):
    k=(r['file'],r['scenario'])
    assert k in selected and k not in seen and before[k][1]==r['source_sha256']
    assert r['status'] in ('pass','fail','unverified')
    seen.add(k);counts[r['status']]+=1;trans[(before[k][0],r['status'])]+=1
    if before[k][0]!='pass' and r['status']=='pass':gained.append(k)
    if before[k][0]=='pass' and r['status']!='pass':lost.append(k)
ledger=out/'results.jsonl'
if ledger.exists():
    with ledger.open() as f:
        for r in map(json.loads,f):accept(r)
def report(complete=False):
    s=dict(expected=len(selected),completed=len(seen),counts=dict(counts),
           transitions={x+'->'+y:n for (x,y),n in sorted(trans.items())},
           gained=len(gained),lost=len(lost),net=len(gained)-len(lost),complete=complete,
           full=a.full,binary_sha256=bh,suite_sha256=meta['suite_sha256'],runner_sha256=meta['runner_sha256'])
    if a.full and complete:
        s['strict_pass_rate']=counts['pass']/104193
        s['target_pass']=counts['pass']>=98984
    p=out/'summary.tmp';p.write_text(json.dumps(s,indent=2));p.replace(out/'summary.json')
    print(json.dumps(s),flush=True)
report()
it=iter(sorted(selected-seen));active={}
with ledger.open('a',buffering=1) as f,cf.ThreadPoolExecutor(max_workers=a.workers) as pool:
    def submit():
        k=next(it,None)
        if k is not None:active[pool.submit(v.assess,k,root,binary,meta['timeout'],tmp)]=k
    for _ in range(a.workers):submit()
    last=time.monotonic()
    while active:
        done,_=cf.wait(active,timeout=5,return_when=cf.FIRST_COMPLETED)
        for fut in done:
            k=active.pop(fut);r=fut.result();assert k==(r['file'],r['scenario'])
            accept(r);f.write(json.dumps(r,ensure_ascii=True)+'\n');submit()
        if time.monotonic()-last>=5:
            f.flush();os.fsync(f.fileno());report();last=time.monotonic()
    f.flush();os.fsync(f.fileno())
assert seen==selected and v.digest(binary)==bh and v.manifest(root)==meta['suite_sha256']
(out/'gained.json').write_text(json.dumps(sorted(gained),indent=2))
(out/'lost.json').write_text(json.dumps(sorted(lost),indent=2))
report(True)
