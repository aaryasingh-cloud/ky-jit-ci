"""Actual d8 extension grammar check. No runtime/optimization credit."""
import pathlib,json,collections,concurrent.futures as cf,tempfile,re,argparse,sys
import parser_audit as a
P=pathlib.Path;r=a.r;sandbox=a.sandbox
D=a.D
def run_group(tasks,work):
 with tempfile.TemporaryDirectory(dir=work) as t:
  wd=P(t);wd.chmod(0o777)
  def split(xs):
   q=sandbox.proc([a.S/'v8','--parse-only','--allow-natives-syntax',*[x['path'] for x in xs]],wd,40)
   if r.clean(q):
    return [dict(suite=x['suite'],file=x['file'],source_sha256=x['source_sha256'],status='native_grammar_accepted',flags=['--parse-only','--allow-natives-syntax'],process=dict(code=q['code'],ms=q['ms'],group_size=len(xs))) for x in xs]
   if len(xs)>1:
    m=len(xs)//2;return split(xs[:m])+split(xs[m:])
   x=xs[0]
   st='native_grammar_rejected' if q['code']==1 and not q['timeout'] and 'Failed parsing' in q['stderr'] else 'native_grammar_inconclusive'
   return [dict(suite=x['suite'],file=x['file'],source_sha256=x['source_sha256'],status=st,process=q,flags=['--parse-only','--allow-natives-syntax'])]
  return split(tasks)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=P,required=True);ap.add_argument('--workers',type=int,default=2);args=ap.parse_args()
 assert sandbox.available();out=args.out;out.mkdir();work=out/'work';work.mkdir()
 # Run only exact original script sources declaring the native-syntax flag.
 # A positive here proves the dialect needs testing, not standard grammar.
 tasks=[x for x in a.read(a.SOURCE/'manifest.jsonl') if x['suite']=='v8-mjsunit' and x['parse_goal']=='script' and '--allow-natives-syntax' in x['vendor_flags']]
 print('native syntax candidate files',len(tasks),flush=True)
 assert len({x['file'] for x in tasks})==len(tasks)
 (out/'manifest.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in tasks))
 pins={str(p):r.sha(p) for p in (a.S/'v8',P(__file__),P(a.__file__),P(sandbox.__file__),a.SOURCE/'manifest.jsonl')}
 (out/'pins.json').write_text(json.dumps(pins,indent=2))
 counts=collections.Counter();seen=set()
 with (out/'results.jsonl').open('x',buffering=1) as f,cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
  for fut in cf.as_completed([pool.submit(run_group,tasks[i:i+40],work) for i in range(0,len(tasks),40)]):
   for x in fut.result():
    assert x['file'] not in seen;seen.add(x['file']);counts[x['status']]+=1;f.write(json.dumps(x)+'\n')
   (out/'summary.json').write_text(json.dumps(dict(expected=len(tasks),completed=len(seen),counts=dict(counts),complete=False),indent=2))
 assert len(seen)==len(tasks) and all(r.sha(P(p))==v for p,v in pins.items())
 (out/'summary.json').write_text(json.dumps(dict(expected=len(tasks),completed=len(seen),counts=dict(counts),complete=True),indent=2))
 print('complete',dict(counts),flush=True)
if __name__=='__main__':main()
