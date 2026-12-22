"""Portable semantic lane from genuine Hermes runtime/FileCheck evidence.
Does not certify Hermes bytecode or Static Hermes compiler compatibility."""
import argparse,collections,concurrent.futures as cf,json,pathlib,re,sys,tempfile,os
P=pathlib.Path;HERE=P(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent));sys.path.insert(0,str(HERE.parent/'revision2'))
import runner as r,adapters as a,sandbox,vendor
r.proc=sandbox.proc;r.sandbox_available=sandbox.available
D=P('/mnt/temp/jx-universal-matrix-20261126')
FILECHECK=P('/usr/bin/FileCheck-18')
PRINT=HERE.parent/'revision3/webkit-print.js'
def plan():
 manifest={x['path']:x for x in map(json.loads,(D/'baseline-full/manifest.jsonl').open()) if x['suite'] in ('hermes','static-hermes')}
 for x in map(json.loads,(D/'v2-native-vendor/results.jsonl').open()):
  if x['file'] not in manifest:continue
  m=manifest[x['file']]
  if m['status']!='deferred':continue
  if not x.get('all_declared_variants_executed') or not x['results'] or not all(z['status']=='native_observed_pass' for z in x['results']):continue
  p=P(x['file']);t=p.read_text()
  if r.sha(p)!=m['source_sha256'] or x['source_sha256']!=m['source_sha256']:raise ValueError('source changed')
  if a.ASYNC.search(t) or a.NATIVE.search(t) or a.HOST.search(t):continue
  if re.search(r'\b(?:import|export)\s*(?:[({*\w]|["\'])|\b(?:Date\.now|Math\.random|performance\.now)\s*\(',t):continue
  if not re.search(r'\bprint\s*\(',t):continue
  spec=vendor.plan_hermes(p)
  if spec['status']!='ready' or len(spec['variants'])!=len(x['results']):continue
  if any('-strict' in v.get('cmd',[])+v.get('compile',[]) for v in spec['variants']) and not a.DIRECTIVE.search(t):continue
  outputs={z['process']['stdout'] for z in x['results']}
  if len(outputs)!=1:continue
  stdout=next(iter(outputs))
  if not stdout or any(not r.clean(z['process']) for z in x['results']):continue
  # Strict scripts keep their directive prologues as separate script records.
  yield dict(suite=m['suite'],file=m['file'],path=str(p),kind='hermes-filecheck',source_sha256=m['source_sha256'],headers=[str(PRINT)],posts=[],strict=bool(a.DIRECTIVE.search(t)),printing=True,checks=[],expected=None,exact_output=stdout.splitlines(),native_stdout=stdout,variants=spec['variants'])
def check_output(c,output,wd):
 f=r.write(wd/'actual.txt',output)
 # Use actual LLVM tool, preserving all CHECK-prefixes and directives.
 checks=[]
 for v in c['variants']:
  cmd=[('--input-file='+str(f)) if s=='--input-file=@OUTPUT@' else s for s in v['check']]
  q=sandbox.proc(cmd,wd,10);checks.append(q)
 return checks
def run(c,binary,native,work):
 x=r.run_case(c,binary,native,15,work)
 with tempfile.TemporaryDirectory(dir=work) as d:
  wd=P(d);wd.chmod(0o777)
  orig=check_output(c,c['native_stdout'],wd)
  tested=check_output(c,x['jx_reference']['process']['stdout'],wd)
  x['llvm_filecheck']={'native':orig,'jx':tested,'variants':c['variants']}
  if not all(r.clean(q) for q in orig):
   x['jx_reference']=x['jx_reference']|dict(status='unverified',reason='original_filecheck_not_reproduced')
  elif x['jx_reference']['status'] in ('corroborated_pass','observed_pass') and not all(r.clean(q) for q in tested):
   x['jx_reference']=x['jx_reference']|dict(status='unverified',reason='jx_filecheck_not_reproduced')
  if x['jx_reference']['status']=='unverified':
   for k in ('jx_vm','jx_compiled'):x[k]=x[k]|dict(status='unverified',reason='reference_contract_unresolved')
 return x
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=P,required=True);ap.add_argument('--binary',type=P,required=True);ap.add_argument('--native',type=P,required=True);ap.add_argument('--limit',type=int,default=0);ap.add_argument('--workers',type=int,default=1);arg=ap.parse_args()
 assert sandbox.available() and 1<=arg.workers<=3
 out=arg.out.resolve();out.mkdir();work=out/'work';work.mkdir()
 cases=list(plan())
 if arg.limit:cases=cases[:arg.limit]
 print('admitted',len(cases),flush=True)
 # Reject a missing expected line with real FileCheck, not a substring test.
 with tempfile.TemporaryDirectory(dir=work) as d:
  wd=P(d);wd.chmod(0o777)
  spec=r.write(wd/'check.js','// CHECK: value=42\n// CHECK-NEXT: end\n')
  c=dict(variants=[dict(check=[str(FILECHECK),'--match-full-lines',str(spec),'--input-file=@OUTPUT@'])])
  assert all(r.clean(q) for q in check_output(c,'value=42\nend\n',wd))
  assert not any(r.clean(q) for q in check_output(c,'value=41\nend\n',wd))
  assert not any(r.clean(q) for q in check_output(c,'value=42\n',wd))
 print('three LLVM FileCheck controls passed',flush=True)
 pins={str(p):r.sha(p) for p in [arg.binary,arg.native,PRINT,FILECHECK,P(__file__),P(vendor.__file__),P(r.__file__),P(sandbox.__file__),D/'v2-native-vendor/results.jsonl']}
 (out/'pins.json').write_text(json.dumps(pins,indent=2));(out/'manifest.jsonl').write_text(''.join(json.dumps(c)+'\n' for c in cases))
 counts=collections.Counter();seen=set()
 def report(done=False):
  s=dict(expected=len(cases),completed=len(seen),complete=done,counts=dict(counts))
  p=out/'summary.tmp';p.write_text(json.dumps(s,indent=2));p.replace(out/'summary.json');print(s,flush=True)
 report()
 with (out/'results.jsonl').open('x',buffering=1) as f,cf.ThreadPoolExecutor(max_workers=arg.workers) as pool:
  for fut in cf.as_completed([pool.submit(run,c,arg.binary.resolve(),arg.native.resolve(),work) for c in cases]):
   x=fut.result();k=x['suite'],x['file'];assert k not in seen;seen.add(k);counts[x['jx_reference']['status']]+=1;f.write(json.dumps(x)+'\n')
   if len(seen)%10==0:report()
  f.flush();os.fsync(f.fileno())
 assert len(seen)==len(cases) and all(r.sha(P(p))==h for p,h in pins.items())
 report(True)
if __name__=='__main__':main()
