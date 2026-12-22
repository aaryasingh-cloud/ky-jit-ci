"""Fill the remainder of the original JX parse campaign using the same binary.
No semantic credit, no mixing releases, reconcile duplicate observations."""
import parser_audit as a
import argparse,collections,json,pathlib,tempfile,concurrent.futures as cf,os,hashlib
P=pathlib.Path;r=a.r;sandbox=a.sandbox
def snap(p):
 raw=p.read_bytes();return [json.loads(l) for l in raw[:raw.rfind(b'\n')+1].splitlines()]
def batch(tasks,bin,work):
 with tempfile.TemporaryDirectory(dir=work) as t:
  wd=P(t);wd.chmod(0o777)
  data=[dict(id=i,path=c['path'],goal=c['parse_goal']) for i,c in enumerate(tasks)]
  for c in tasks:assert r.sha(P(c['path']))==c['source_sha256']
  mf=r.write(wd/'inputs.json',json.dumps(data));drv=r.write(wd/'child.py',(a.HERE/'jx-batch-child.py').read_text())
  q=sandbox.proc(['/usr/bin/python3',drv,bin,mf],wd,120)
  got={}
  if r.clean(q):
   for l in q['stdout'].splitlines():
    x=json.loads(l);assert x['id'] not in got;got[x['id']]=x
   assert set(got)==set(range(len(tasks)))
  return [dict(suite=c['suite'],file=c['file'],source_sha256=c['source_sha256'],goal=c['parse_goal'],status=got.get(i,{}).get('status','inconclusive'),evidence=got.get(i,{}).get('evidence'),batch_exit=q['code'],semantic_pass_credit=0) for i,c in enumerate(tasks)]
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=P,required=True);ap.add_argument('--native',type=P,required=True);ap.add_argument('--workers',type=int,default=3);args=ap.parse_args()
 assert sandbox.available();out=args.out;out.mkdir();work=out/'work';work.mkdir()
 plan=a.read(a.SOURCE/'manifest.jsonl')
 # Read-only mounted binary; same inode or identical SHA, not a rebuild.
 bin=a.r.B/'tools/jx-parser-frozen-20261126';assert bin.is_file() and r.sha(bin)==r.sha(args.native)
 old=snap(a.SOURCE/'parse-results.jsonl');oldkeys={(x['suite'],x['file']) for x in old}
 tasks=[c for c in reversed(plan) if (c['suite'],c['file']) not in oldkeys]
 print('supplemental',len(tasks),flush=True)
 (out/'manifest.jsonl').write_text(''.join(json.dumps(c)+'\n' for c in tasks))
 pins={str(p):r.sha(p) for p in (bin,args.native,a.HERE/'jx-batch-child.py',P(__file__),a.SOURCE/'manifest.jsonl')}
 (out/'pins.json').write_text(json.dumps(pins,indent=2))
 counts=collections.Counter();seen=set()
 with (out/'results.jsonl').open('x',buffering=1) as f,cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
  for future in cf.as_completed([pool.submit(batch,tasks[i:i+60],bin,work) for i in range(0,len(tasks),60)]):
   for x in future.result():
    k=x['suite'],x['file'];assert k not in seen;seen.add(k);counts[x['status']]+=1;f.write(json.dumps(x)+'\n')
   q=out/'summary.tmp';q.write_text(json.dumps(dict(expected=len(tasks),completed=len(seen),counts=dict(counts),complete=False),indent=2));q.replace(out/'summary.json')
  f.flush();os.fsync(f.fileno())
 assert len(seen)==len(tasks) and all(r.sha(P(p))==v for p,v in pins.items())
 (out/'summary.json').write_text(json.dumps(dict(expected=len(tasks),completed=len(seen),counts=dict(counts),complete=True),indent=2))
 print('done',dict(counts),flush=True)
if __name__=='__main__':main()
