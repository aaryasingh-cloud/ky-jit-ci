"""Targeted then full parser comparison; preserve independent reference outcomes."""
import argparse,collections,concurrent.futures as cf,json,pathlib,sys,os
import supplemental as sup
a=sup.a;r=a.r;P=pathlib.Path;D=a.D
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=P,required=True);ap.add_argument('--binary',type=P,required=True);ap.add_argument('--workers',type=int,default=2);ap.add_argument('--full',action='store_true');args=ap.parse_args()
 out=args.out;out.mkdir();work=out/'work';work.mkdir()
 assert a.sandbox.available()
 pin=r.sha(args.binary)
 mount=r.B/'tools'/('jx-parser-closure-'+pin[:16])
 if not mount.exists():os.link(args.binary,mount)
 assert r.sha(mount)==pin
 plan=a.read(a.SOURCE/'manifest.jsonl')
 baseline={ (x['suite'],x['file']):x for x in a.read(D/'v7-reconciled-1795701851/ledger.jsonl')}
 refs={ (x['suite'],x['file']):x for x in a.read(D/'v7-parser-oracle/references.jsonl')}
 assert len(plan)==len(baseline)==len(refs)==29600
 issues={k for k,x in baseline.items() if x['classification'] in ('valid_rejected','standard_rejected_parser_accepted')}
 tasks=plan if args.full else [c for c in plan if (c['suite'],c['file']) in issues]
 assert len(tasks)==(29600 if args.full else 84)
 pins={str(p):r.sha(p) for p in (args.binary,mount,P(__file__),P(sup.__file__),a.HERE/'jx-batch-child.py',D/'v7-oracle-placeholder' if False else D/'v7-parser-oracle/references.jsonl',D/'v7-reconciled-1795701851/ledger.jsonl',a.SOURCE/'manifest.jsonl')}
 (out/'pins.json').write_text(json.dumps(pins,indent=2))
 counts=collections.Counter();transitions=collections.Counter();seen=set();by_suite=collections.defaultdict(collections.Counter)
 def report(complete=False):
  q=dict(binary_sha256=pin,expected=len(tasks),completed=len(seen),complete=complete,counts=dict(counts),transitions=dict(transitions),by_suite={k:dict(v) for k,v in by_suite.items()},scope='Parser agreement only, fixed reference grammar goals; vendor and proposal extensions separate.')
  p=out/'summary.tmp';p.write_text(json.dumps(q,indent=2));p.replace(out/'summary.json');print(json.dumps(q),flush=True)
 report()
 with (out/'results.jsonl').open('x',buffering=1) as f,cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
  for fut in cf.as_completed([pool.submit(sup.batch,tasks[i:i+40],mount,work) for i in range(0,len(tasks),40)]):
   for x in fut.result():
    k=x['suite'],x['file'];assert k not in seen;seen.add(k)
    v=refs[k];b=baseline[k];assert v['source_sha256']==x['source_sha256']==b['source_sha256'] and v['goal']==x['goal']
    old=b['classification'];status=x['status'];expected=v['reference']
    if expected=='accepted':new={'parser_accepted':'valid_accepted','parser_rejected':'valid_rejected','inconclusive':'valid_inconclusive'}[status]
    elif old.startswith('vendor_only_'):new='vendor_only_'+status
    elif expected=='rejected':new='standard_rejected_'+status
    else:new='reference_'+expected+'_'+status
    counts[new]+=1;by_suite[k[0]][new]+=1;transitions[old+'->'+new]+=1
    f.write(json.dumps(x|dict(previous=old,classification=new))+'\n')
   if len(seen)%200==0:report()
  f.flush();os.fsync(f.fileno())
 assert len(seen)==len(tasks) and all(r.sha(P(p))==h for p,h in pins.items())
 report(True)
if __name__=='__main__':main()
