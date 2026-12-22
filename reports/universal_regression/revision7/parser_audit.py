"""Full corpus parser oracle. Do not confuse source-file parsing with execution.
All 29,600 records retained; parser match only on three independent agreeing
standard-parser outcomes for the same explicit source goal.
"""
import argparse,collections,concurrent.futures as cf,json,pathlib,sys,tempfile,time,os,re
P=pathlib.Path;HERE=P(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent));sys.path.insert(0,str(HERE.parent/'revision2'))
import runner as r,sandbox
D=P('/mnt/temp/jx-universal-matrix-20261126')
SOURCE=D/'v6-all-corpus'
NODE=P('/mnt/temp/jx-v8-modern-20261126/node-v26.13.1-linux-x64/bin/node')
S=r.B/'engine-home/.jsvu/bin'
def read(p):return [json.loads(l) for l in p.open()]
def batch(tasks,work,timeout):
 with tempfile.TemporaryDirectory(dir=work) as td:
  wd=P(td);wd.chmod(0o777)
  data=[];bad={}
  for i,c in enumerate(tasks):
   p=P(c['path']);assert r.sha(p)==c['source_sha256']
   try:p.read_bytes().decode('utf-8')
   except UnicodeError:bad[i]=True;continue
   data.append(dict(id=i,path=str(p),goal=c['parse_goal']))
  manifest=r.write(wd/'manifest.json',json.dumps(data))
  outcomes={};processes={}
  for engine in ('node','sm','jsc'):
   if engine=='node':
    driver=r.write(wd/'node.cjs',(HERE/'node-parse.cjs').read_text())
    cmd=[NODE,'--experimental-vm-modules','--no-warnings','--max-old-space-size=512',driver,manifest]
   else:
    driver=r.write(wd/(engine+'.js'),(HERE/'shell-parse.js').read_text().replace('@MANIFEST@',str(manifest)).replace('@ENGINE@',engine))
    cmd=[S/engine,driver]
   q=sandbox.proc(cmd,wd,timeout)
   rows={}
   if r.clean(q):
    try:
     for l in q['stdout'].splitlines():
      x=json.loads(l);i=x['id']
      assert type(i) is int and i not in rows and x['status'] in ('accepted','rejected','inconclusive')
      rows[i]=x
     assert set(rows)=={c['id'] for c in data}
    except (ValueError,KeyError,TypeError,AssertionError):rows={}
   outcomes[engine]=rows
   processes[engine]={k:v for k,v in q.items() if k not in ('stdout','stderr')}|dict(stderr=q['stderr'][:1000])
  result=[]
  for i,c in enumerate(tasks):
   obs={k:v.get(i,dict(status='inconclusive',diagnostic='batch_or_encoding_error')) for k,v in outcomes.items()}
   statuses=[x['status'] for x in obs.values()]
   status=statuses[0] if len(set(statuses))==1 and statuses[0]!='inconclusive' else 'disputed'
   if i in bad:status='encoding_error'
   result.append(dict(suite=c['suite'],file=c['file'],source_sha256=c['source_sha256'],goal=c['parse_goal'],reference=status,oracles=obs,batch_processes=processes,acorn_goal=c['ast']['goal'],vendor_flags=c['vendor_flags'],original_reason=c['original_reason']))
  return result
def gate(work):
 root=work/'control-suite';root.mkdir()
 # sandbox mounts control-suite read-only, so exact file syntax can be checked.
 inputs=[('valid','script','print("MUST_NOT_EXECUTE");throw Error("runtime");','accepted'),('syntax','script','var = ;','rejected'),('module','module','import {x} from "./absent.mjs";throw Error("runtime");','accepted'),('script-module','script','import {x} from "./absent.mjs";','rejected'),('strict','script','"use strict"; with({}){}','rejected'),('v8-intrinsic','script','%OptimizeFunctionOnNextCall(function(){});','rejected')]
 cases=[]
 for name,goal,body,want in inputs:
  p=root/(name+'.js');p.write_text(body);cases.append(dict(suite='control',file=p.name,path=str(p),source_sha256=r.sha(p),parse_goal=goal,ast={'goal':goal},vendor_flags=[],original_reason='control'))
 x=batch(cases,work,20)
 for row,(_,_,_,want) in zip(x,inputs):assert row['reference']==want,row
 return x
def reconcile(out,plan,refs):
 # Snapshot only complete records from the active JX parser ledger.
 p=SOURCE/'parse-results.jsonl';raw=p.read_bytes();raw=raw[:raw.rfind(b'\n')+1]
 import hashlib
 jx={}
 for l in raw.splitlines():
  x=json.loads(l);k=x['suite'],x['file'];assert k not in jx;jx[k]=x
 counts=collections.Counter();suites=collections.defaultdict(collections.Counter);failures=[]
 with (out/'comparison.jsonl').open('w') as f:
  for c in plan:
   k=c['suite'],c['file'];v=refs.get(k);j=jx.get(k);kind='reference_pending'
   if v:
    assert v['source_sha256']==c['source_sha256'] and v['goal']==c['parse_goal']
    if not j:kind='jx_pending'
    else:
     assert j['source_sha256']==v['source_sha256'] and j['goal']==v['goal']
     expected=v['reference'];got=j['status']
     if expected not in ('accepted','rejected'):kind='reference_'+expected
     elif got not in ('parser_accepted','parser_rejected'):kind='jx_inconclusive'
     elif expected=='accepted':kind='valid_accepted' if got=='parser_accepted' else 'valid_rejected'
     else:kind='invalid_rejected' if got=='parser_rejected' else 'invalid_accepted'
     if kind in ('valid_rejected','invalid_accepted'):
      failures.append(dict(suite=k[0],file=k[1],path=c['path'],goal=c['parse_goal'],kind=kind,reference=v['oracles'],jx=j['evidence']))
   counts[kind]+=1;suites[k[0]][kind]+=1
   f.write(json.dumps(dict(suite=k[0],file=k[1],source_sha256=c['source_sha256'],goal=c['parse_goal'],classification=kind,reference=v['reference'] if v else None,jx=j['status'] if j else None))+'\n')
 (out/'parser-disagreements.json').write_text(json.dumps(failures,indent=2))
 data=dict(indexed=len(plan),reference_completed=len(refs),jx_completed=len(jx),counts=dict(counts),by_suite={k:dict(v) for k,v in suites.items()},jx_ledger_prefix_sha256=hashlib.sha256(raw).hexdigest(),scope='Same-goal source grammar only. Three-engine agreement is an oracle, not ECMAScript proof. Invalid vendor syntax rejected by standard parsers is not vendor compatibility.')
 (out/'comparison-summary.json').write_text(json.dumps(data,indent=2));print('comparison',json.dumps(data),flush=True)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=P,required=True);ap.add_argument('--workers',type=int,default=2);ap.add_argument('--reconcile',action='store_true');args=ap.parse_args()
 out=args.out.resolve();plan=read(SOURCE/'manifest.jsonl');assert len(plan)==29600
 if args.reconcile:
  refs={(x['suite'],x['file']):x for x in read(out/'references.jsonl')};assert len(refs)==29600
  reconcile(out,plan,refs);return
 assert sandbox.available() and 1<=args.workers<=4
 out.mkdir();work=out/'work';work.mkdir()
 controls=gate(work);(out/'controls.json').write_text(json.dumps(controls,indent=2));print('six parser-only controls passed',flush=True)
 pins={str(p):r.sha(p) for p in [SOURCE/'manifest.jsonl',NODE,S/'sm',S/'jsc',HERE/'shell-parse.js',HERE/'node-parse.cjs',P(__file__),P(sandbox.__file__)]}
 (out/'pins.json').write_text(json.dumps(pins,indent=2))
 batches=[plan[i:i+100] for i in range(0,len(plan),100)];refs={};counts=collections.Counter()
 with (out/'references.jsonl').open('x',buffering=1) as f,cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
  for future in cf.as_completed([pool.submit(batch,b,work,60) for b in batches]):
   for x in future.result():
    k=x['suite'],x['file'];assert k not in refs;refs[k]=x;counts[x['reference']]+=1;f.write(json.dumps(x)+'\n')
   if len(refs)%1000==0:
    print('reference',len(refs),'/',len(plan),dict(counts),flush=True)
   q=out/'progress.tmp';q.write_text(json.dumps(dict(expected=len(plan),completed=len(refs),counts=dict(counts)),indent=2));q.replace(out/'progress.json')
  f.flush();os.fsync(f.fileno())
 assert len(refs)==len(plan) and all(r.sha(P(p))==h for p,h in pins.items())
 reconcile(out,plan,refs)
if __name__=='__main__':main()
