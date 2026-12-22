#!/usr/bin/env python3
"""Compare frozen native reference audit records using the current checked assessor.
Targeted mode is a diagnostic delta, never a global conformance score.
"""
import argparse,collections,concurrent.futures as cf,hashlib,json,pathlib,time
import native_supervisor as sup
P=pathlib.Path
def rows(p):
    return [json.loads(l) for l in p.open()]
def key(r):return r['file'],r['scenario']
def main():
    a=argparse.ArgumentParser()
    a.add_argument('--baseline',type=P,required=True);a.add_argument('--root',type=P,required=True)
    a.add_argument('--binary',type=P,required=True);a.add_argument('--out',type=P,required=True)
    a.add_argument('--workers',type=int,default=8);a.add_argument('--full',action='store_true')
    a.add_argument('--prefix',action='append');a.add_argument('--timeout',type=float,default=10)
    args=a.parse_args()
    assert 1<=args.workers<=10
    root=args.root.resolve();binary=args.binary.resolve();out=args.out.resolve()
    old=rows(args.baseline/'results.jsonl')
    manifest=json.loads((args.baseline/'manifest.json').read_text())
    summary=json.loads((args.baseline/'summary.json').read_text())
    ref={key(r):r for r in old}
    assert summary['complete'] and len(old)==len(ref)==manifest['expected']==103352
    assert collections.Counter(r['status'] for r in old)==summary['counts']
    bh=sup.base.digest(binary);sh=sup.base.manifest(root)
    assert sh==manifest['suite_sha256']
    plan=list(sup.plan(root));assert len(plan)==len(set(plan)) and set(plan)==set(ref)
    for r in old:assert sup.base.digest(root/r['file'])==r['source_sha256']
    def corrected(r):
        if 'native' not in r:return r['status']
        return sup.verdict(r['native'],{'flags':r['flags'],'negative':r['negative']},r['scenario'])[0]
    prior={k:corrected(r) for k,r in ref.items()}
    assert collections.Counter(prior.values())=={'pass':98150,'fail':4352,'unverified':850}
    tasks=[k for k in plan if (args.full or prior[k]!='pass' or args.prefix and any(k[0].startswith(p) for p in args.prefix))]
    out.mkdir(parents=True,exist_ok=False);tmp=out/'work';tmp.mkdir()
    info=dict(expected=len(tasks),full=args.full,baseline_total=len(plan),binary_sha256=bh,suite_sha256=sh,
        supervisor_sha256=sup.base.digest(P(sup.__file__)),baseline_ledger_sha256=sup.base.digest(args.baseline/'results.jsonl'),
        baseline_pass=98150)
    (out/'manifest.json').write_text(json.dumps(info,indent=2))
    (out/'scenarios.jsonl').write_text(''.join(json.dumps(dict(file=f,scenario=s))+'\n' for f,s in tasks))
    counts=collections.Counter();trans=collections.Counter();seen=set()
    def report(done=False):
        gained=sum(n for (a,b),n in trans.items() if a!='pass' and b=='pass')
        lost=sum(n for (a,b),n in trans.items() if a=='pass' and b!='pass')
        data=info|dict(completed=len(seen),counts=dict(counts),transitions={a+'->'+b:n for (a,b),n in trans.items()},
            gained=gained,lost=lost,net=gained-lost,complete=done)
        if done and args.full:data['strict_pass_rate']=counts['pass']/len(plan)
        p=out/'summary.tmp';p.write_text(json.dumps(data,indent=2));p.replace(out/'summary.json')
        print(json.dumps(data),flush=True)
    report()
    with (out/'results.jsonl').open('w',buffering=1) as ledger,cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
        it=iter(tasks);active={}
        def submit():
            t=next(it,None)
            if t:active[pool.submit(sup.assess,t,root,binary,args.timeout,tmp)]=t
        for _ in range(args.workers):submit()
        last=time.monotonic()
        while active:
            done,_=cf.wait(active,timeout=5,return_when=cf.FIRST_COMPLETED)
            for f in done:
                k=active.pop(f);r=f.result()
                assert k==key(r) and k not in seen and r['source_sha256']==ref[k]['source_sha256']
                seen.add(k);counts[r['status']]+=1;trans[prior[k],r['status']]+=1
                ledger.write(json.dumps(r,ensure_ascii=True)+'\n');submit()
            if time.monotonic()-last>=5:report();last=time.monotonic()
    assert seen==set(tasks) and sup.base.digest(binary)==bh and sup.base.manifest(root)==sh
    report(True)
if __name__=='__main__':main()
