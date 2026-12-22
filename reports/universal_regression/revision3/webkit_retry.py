"""Recheck WebKit records with explicit d8-compatible print host semantics."""
import argparse,collections,concurrent.futures as cf,json,os,pathlib,sys,time
P=pathlib.Path;HERE=P(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent));sys.path.insert(0,str(HERE.parent/'revision2'))
import runner as r,adapters as a,sandbox
r.proc=sandbox.proc;r.sandbox_available=sandbox.available
OLD=P('/mnt/temp/jx-universal-matrix-20261126/baseline-full')
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=P,required=True);ap.add_argument('--limit',type=int,default=0);ap.add_argument('--workers',type=int,default=2);ap.add_argument('--timeout',type=float,default=15);arg=ap.parse_args()
 assert sandbox.available() and 1<=arg.workers<=4
 out=arg.out.resolve();out.mkdir(parents=True,exist_ok=False);work=out/'work';work.mkdir()
 prior={}
 for line in (OLD/'results.jsonl').open():
  try:x=json.loads(line)
  except ValueError:continue
  if x['suite']=='v8-webkit':prior[x['file']]=x['jx_reference']['status']
 cases=[]
 for c in a.inventory({'v8-webkit'}):
  if c['status']!='eligible':continue
  c['headers']=[str(HERE/'webkit-print.js'),*c['headers']]
  c['previous_status']=prior.get(c['file'],'not_run')
  cases.append(c)
 if arg.limit:cases=cases[:arg.limit]
 pins={str(p):r.sha(p) for p in (r.FROZEN/'jx',r.FROZEN/'jx-test262',HERE/'webkit-print.js',HERE/'webkit_retry.py',P(sandbox.__file__))}
 (out/'pins.json').write_text(json.dumps(pins,indent=2));(out/'manifest.jsonl').write_text(''.join(json.dumps(c)+'\n' for c in cases))
 counts=collections.Counter();transition=collections.Counter();seen=set()
 def report(done=False):
  d=dict(expected=len(cases),completed=len(seen),complete=done,results=dict(counts),transitions=dict(transition))
  p=out/'summary.tmp';p.write_text(json.dumps(d,indent=2));p.replace(out/'summary.json');print(d,flush=True)
 def run(c):
  x=r.run_case(c,r.FROZEN/'jx',r.FROZEN/'jx-test262',arg.timeout,work)
  return x|dict(previous_status=c['previous_status'],adapter='explicit_d8_print_host')
 report()
 with (out/'results.jsonl').open('x',buffering=1) as f,cf.ThreadPoolExecutor(max_workers=arg.workers) as pool:
  for fut in cf.as_completed([pool.submit(run,c) for c in cases]):
   x=fut.result();assert x['file'] not in seen;seen.add(x['file']);s=x['jx_reference']['status'];counts[s]+=1;transition[x['previous_status']+'->'+s]+=1;f.write(json.dumps(x)+'\n')
   if len(seen)%10==0:report()
  f.flush();os.fsync(f.fileno())
 assert len(seen)==len(cases) and all(r.sha(P(p))==h for p,h in pins.items())
 report(True)
if __name__=='__main__':main()
