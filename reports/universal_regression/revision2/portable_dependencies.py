"""Dependency-aware JX differential lane. Never discard required native flags."""
import argparse,collections,concurrent.futures as cf,json,pathlib,re,sys,tempfile,time,os
P=pathlib.Path;HERE=P(__file__).resolve().parent
import vendor as v
import sandbox
r=v.r;a=v.a
def safe_source(t):
 # Conservatively reject contracts the JX shell cannot provide. Admission
 # scans never edit executed source, including metadata and assertions.
 return not (a.NATIVE.search(t) or a.HOST.search(t) or a.ASYNC.search(t) or re.search(r'\b(?:import|export)\s*(?:[({*\w]|["\'])',t) or re.search(r'\b(?:Date\.now|Math\.random|performance\.now)\s*\(',t))
def plan():
 for p in sorted((a.EXT/'v8/test/mjsunit').rglob('*.js')):
  if not p.is_file() or p.is_symlink():continue
  try:t=p.read_text()
  except UnicodeError:continue
  if not re.search(r'^\s*//\s+Files:',t,re.M):continue
  c=v.plan_v8(p)
  if c['status']!='ready' or c.get('flags') or not safe_source(t):continue
  deps=c['dependencies']
  helper=str(a.EXT/'v8/test/mjsunit/mjsunit.js')
  if not deps or deps[0]!=helper:continue
  if any(not safe_source(P(d).read_text()) for d in deps[1:]):continue
  # Include the actual upstream dependency assertion functions, not a fake
  # result. Capture identities from the official mjsunit helper.
  allcode=t+'\n'+'\n'.join(P(d).read_text() for d in deps[1:])
  if not a.ASSERT.search(allcode):continue
  yield dict(suite='v8-dependencies',file=str(p.relative_to(a.EXT/'v8/test/mjsunit')),path=str(p),kind='mjsunit',source_sha256=r.sha(p),headers=deps,posts=[],checks=[],expected=None,strict=bool(a.DIRECTIVE.search(t)),printing=bool(re.search(r'\bprint\s*\(',allcode)),dependency_sha256={d:r.sha(P(d)) for d in deps})
 # SpiderMonkey's own include metadata and literal dependency paths.
 for p in sorted((a.EXT/'spidermonkey/js/src/jit-test/tests').rglob('*.js')):
  if not p.is_file() or p.is_symlink():continue
  try:t=p.read_text()
  except UnicodeError:continue
  if 'include:' not in t.split('\n',1)[0]:continue
  c=v.plan_sm(p)
  if c['status']!='ready' or c.get('flags') or c.get('skip_condition') or c.get('expected_error') or c.get('expected_exit')!=0 or c.get('module') or len(c['variants'])!=1:continue
  # The upstream native prologue contains shell-specific GC operations;
  # portable JX is permitted only the explicitly supported assertEq contract.
  deps=c['dependencies'][1:]
  if not deps:continue
  scan=t.replace('assertEqArray','assertEq')
  if not safe_source(scan) or not re.search(r'\b(?:assertEq|assertEqArray|assertThrowsInstanceOf)\s*\(',t):continue
  if any(not safe_source(P(d).read_text().replace('assertEqArray','assertEq')) for d in deps):continue
  # Never accept a shell assertion call unless its helper really exists.
  if 'assertEqArray(' in t and not any('function assertEqArray' in P(d).read_text() for d in deps):continue
  if re.search(r'\b(?:libdir|scriptdir|platform)\b',t):continue
  yield dict(suite='sm-dependencies',file=str(p.relative_to(a.EXT/'spidermonkey/js/src/jit-test/tests')),path=str(p),kind='sm',source_sha256=r.sha(p),headers=['@assertEq',*deps],posts=[],checks=[],expected=None,strict=bool(a.DIRECTIVE.search(t)),printing=bool(re.search(r'\bprint\s*\(',t)),dependency_sha256={d:r.sha(P(d)) for d in deps})
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=P,required=True);ap.add_argument('--binary',type=P,default=r.FROZEN/'jx');ap.add_argument('--native',type=P,default=r.FROZEN/'jx-test262');ap.add_argument('--limit',type=int,default=0);ap.add_argument('--workers',type=int,default=2);ap.add_argument('--timeout',type=float,default=20);arg=ap.parse_args()
 assert sandbox.available()
 out=arg.out.resolve();out.mkdir(parents=True,exist_ok=False);work=out/'work';work.mkdir()
 c=r.controls(work,arg.binary.resolve(),arg.native.resolve(),arg.timeout);(out/'controls.json').write_text(json.dumps(c,indent=2))
 cases=list(plan())
 if arg.limit:cases=cases[:arg.limit]
 (out/'manifest.jsonl').write_text(''.join(json.dumps(c)+'\n' for c in cases))
 expected={(c['suite'],c['file']):c for c in cases};assert len(expected)==len(cases)
 counts=collections.defaultdict(collections.Counter);done=set()
 def report(complete=False):
  data=dict(expected=len(cases),completed=len(done),complete=complete,results={k:dict(v) for k,v in counts.items()});p=out/'summary.tmp';p.write_text(json.dumps(data,indent=2));p.replace(out/'summary.json');print(data,flush=True)
 report()
 def execute(c):
  assert all(r.sha(P(d))==h for d,h in c['dependency_sha256'].items())
  x=r.run_case(c,arg.binary.resolve(),arg.native.resolve(),arg.timeout,work)
  assert all(r.sha(P(d))==h for d,h in c['dependency_sha256'].items())
  return x
 with (out/'results.jsonl').open('x',buffering=1) as f,cf.ThreadPoolExecutor(max_workers=arg.workers) as pool:
  for future in cf.as_completed([pool.submit(execute,c) for c in cases]):
   x=future.result();k=(x['suite'],x['file']);assert k in expected and k not in done and x['source_sha256']==expected[k]['source_sha256'];done.add(k)
   for lane in ('jx_reference','jx_vm','jx_compiled'):counts[lane][x[lane]['status']]+=1
   f.write(json.dumps(x)+'\n')
   if len(done)%10==0:report()
  f.flush();os.fsync(f.fileno())
 report(True)
if __name__=='__main__':main()
