"""Full 29,600-file JX admission/diagnostic campaign.
Parse evidence is NOT runtime conformance, and vendor contracts never vanish.
"""
import argparse,collections,concurrent.futures as cf,hashlib,json,os,pathlib,re,subprocess,sys,tempfile,time
P=pathlib.Path;HERE=P(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent));sys.path.insert(0,str(HERE.parent/'revision2'))
import runner as r,adapters as a,sandbox
r.proc=sandbox.proc;r.sandbox_available=sandbox.available
D=P('/mnt/temp/jx-universal-matrix-20261126')
BASE=D/'baseline-full/manifest.jsonl'
VENDOR=D/'v2-native-vendor/manifest.jsonl'
VRESULT=D/'v2-native-vendor/results.jsonl'
NODE=P('/mnt/temp/jx-v8-modern-20261126/node-v26.13.1-linux-x64/bin/node')
ACORN=P('/mnt/temp/jx-benchmark-matrix-20261126/tools/node_modules/acorn/dist/acorn.js')
def rows(p):
 with p.open() as f:
  return [json.loads(l) for l in f]
def existing():
 s=set()
 for n in ['v2-portable-dependencies','v5-sm-report','v5-hermes-filecheck']:
  p=D/n/'manifest.jsonl'
  if p.exists():
   for x in rows(p):s.add(str(P(x['path']).resolve()))
 return s
def scan(base,out):
 # Node parses trusted upstream text; no guest execution in this step.
 inp=out/'scan-input.jsonl';inp.write_text(''.join(json.dumps(c['path'])+'\n' for c in base))
 p=out/'ast-scan.jsonl'
 with inp.open() as f,p.open('x') as dst:
  subprocess.run([str(NODE),'--max-old-space-size=768',str(HERE/'scan.cjs')],stdin=f,stdout=dst,check=True,timeout=600)
 result={x['path']:x for x in rows(p)}
 assert len(result)==len(base) and set(result)=={c['path'] for c in base}
 return result
def expand(c,ast,v,positive):
 # The full manifest enters JX parser diagnostics, independently of runtime eligibility.
 if c['status']=='eligible':return None,'existing_portable_contract'
 if str(P(c['path']).resolve()) in positive['existing']:return None,'existing_expanded_contract'
 if c['reason']=='helper_or_fixture':return None,'fixture_or_helper'
 if ast['goal']!='script':return None,'nonportable_or_non_script_goal'
 if ast.get('async') or ast.get('dynamic'):return None,'async_or_dynamic_module_contract'
 if ast.get('nondeterministic') or ast.get('evalCode'):return None,'dynamic_or_environment_sensitive'
 if ast.get('hosts'):return None,'required_host_capabilities'
 if not v or v['status']!='ready' or c['path'] not in positive['native']:return None,'native_contract_not_confirmed'
 if v.get('flags') or v.get('expected_error') or v.get('expected_exit',0)!=0 or v.get('skip_condition') or v.get('module'):return None,'specialized_variant_contract'
 if len(v.get('variants',[]))>1:return None,'multiple_native_variants'
 if not ast.get('asserts') and not ast.get('throwing'):return None,'no_assertion_or_throw_contract'
 p=P(c['path']);t=p.read_text()
 if len(t)>512000 or re.search(r'\b(?:Math\.random|Date\.now|performance\.now)\s*\(',t):return None,'budget_or_nondeterministic'
 headers=[];kind='jsc'
 if c['suite']=='v8-mjsunit':
  headers=v.get('dependencies',[])
  if headers!=[str(a.EXT/'v8/test/mjsunit/mjsunit.js')]:return None,'dependency_contract_requires_review'
  if not ast.get('asserts'):return None,'no_mjsunit_assertions'
  kind='mjsunit'
 elif c['suite']=='sm-jit':
  if set(ast['asserts'])-{'assertEq','assertThrowsInstanceOf'} or 'assertEq' not in ast['asserts']:return None,'specialized_assertions'
  if any(P(x).name!='prologue.js' for x in v.get('dependencies',[])):return None,'dependency_contract_requires_review'
  headers=['@assertEq'];kind='sm'
 elif c['suite']=='jsc-stress':
  # No flag is dropped. Only literal runDefault directives without options.
  ds=re.findall(r'^\s*//@\s*(.*?)\s*$',t,re.M)
  if any(x not in ('runDefault','runDefault()') for x in ds):return None,'jsc_mode_contract'
  if any(n in ast['asserts'] and not re.search(r'function\s+'+n+r'\s*\(',t) for n in ('assertEq','assertSame','shouldBe','shouldThrow')):return None,'jsc_helper_contract'
 else:return None,'suite_contract_requires_adapter'
 return dict(suite=c['suite'],file=c['file'],path=c['path'],kind=kind,source_sha256=c['source_sha256'],headers=headers,posts=[],strict=bool(a.DIRECTIVE.search(t)),printing=ast['printing'],checks=[],expected=None),'new_ast_verified_portable_candidate'
def create_plan(out):
 base=rows(BASE);assert len(base)==29600 and len({(c['suite'],c['file']) for c in base})==29600
 vs={c['file']:c for c in rows(VENDOR)}
 positive={'existing':existing(),'native':{x['file'] for x in rows(VRESULT) if x.get('results') and all(q['status']=='native_observed_pass' for q in x['results'])}}
 asts=scan(base,out);plan=[];new=[];counts=collections.Counter()
 for c in base:
  p=P(c['path']);assert r.sha(p)==c['source_sha256']
  ast=asts[c['path']];v=vs.get(c['path'])
  candidate,why=expand(c,ast,v,positive)
  # Unknown syntax is not guessed to be a module. Preserve declared module
  # mode when present, otherwise a parser-only Script diagnostic.
  goal='module' if (v and v.get('module')) or ast['goal']=='module' else 'script'
  row=dict(suite=c['suite'],file=c['file'],path=c['path'],source_sha256=c['source_sha256'],original_status=c['status'],original_reason=c['reason'],ast=ast,parse_goal=goal,runtime_contract=why,vendor_flags=(v or {}).get('flags',[]),native_contract=(v or {}).get('contract'),native_admission=(v or {}).get('status'))
  counts[why]+=1;plan.append(row)
  if candidate:new.append(candidate)
 (out/'manifest.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in plan))
 (out/'expanded-manifest.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in new))
 report=dict(indexed=len(plan),parse_scheduled=len(plan),new_runtime_candidates=len(new),runtime_contracts=dict(counts),new_by_suite=dict(collections.Counter(x['suite'] for x in new)))
 (out/'plan-summary.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
 return plan,new
def parse(c,native,work,timeout):
 p=P(c['path']);assert r.sha(p)==c['source_sha256']
 with tempfile.TemporaryDirectory(dir=work) as d:
  wd=P(d);wd.chmod(0o777);e=wd/'evidence.json'
  cmd=[native,'--source',p,'--evidence',e,'--parse-only']
  if c['parse_goal']=='module':cmd+=['--module']
  q=sandbox.proc(cmd,wd,timeout);ev=None
  if r.clean(q) and e.is_file():
   try:ev=r.jread(e)
   except (ValueError,OSError):pass
  st='inconclusive'
  if isinstance(ev,dict) and ev.get('protocol')==1 and ev.get('audit_revision')==2 and ev.get('tier')=='reference_interpreter' and ev.get('phase')=='parse':
   if ev.get('outcome')=='success' and ev.get('parse_completed') is True:st='parser_accepted'
   elif ev.get('outcome')=='error' and ev.get('parse_completed') is False:st='parser_rejected'
  assert r.sha(p)==c['source_sha256']
  return dict(suite=c['suite'],file=c['file'],source_sha256=c['source_sha256'],goal=c['parse_goal'],status=st,evidence=ev,process=q,semantic_pass_credit=0)
def campaign(tasks,fn,out,name,workers,status):
 counts=collections.Counter();seen=set()
 def summary(done=False):
  x=dict(expected=len(tasks),completed=len(seen),complete=done,counts=dict(counts))
  p=out/(name+'.tmp');p.write_text(json.dumps(x,indent=2));p.replace(out/(name+'-summary.json'));print(name,x,flush=True)
 summary()
 with (out/(name+'-results.jsonl')).open('x',buffering=1) as f,cf.ThreadPoolExecutor(max_workers=workers) as pool:
  it=iter(tasks);pending={}
  def submit():
   c=next(it,None)
   if c:pending[pool.submit(fn,c)]=c
  for _ in range(workers):submit()
  while pending:
   done,_=cf.wait(pending,timeout=5,return_when=cf.FIRST_COMPLETED)
   for future in done:
    c=pending.pop(future);x=future.result();key=x['suite'],x['file'];assert key==(c['suite'],c['file']) and key not in seen and x['source_sha256']==c['source_sha256'];seen.add(key);counts[status(x)]+=1;f.write(json.dumps(x)+'\n');submit()
    if len(seen)%100==0:summary()
  f.flush();os.fsync(f.fileno())
 assert len(seen)==len(tasks);summary(True)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=P,required=True);ap.add_argument('--native',type=P,required=True);ap.add_argument('--binary',type=P,required=True);ap.add_argument('--workers',type=int,default=2);ap.add_argument('--mode',choices=['plan','parse','runtime','all'],default='all');ap.add_argument('--limit',type=int,default=0);arg=ap.parse_args()
 assert 1<=arg.workers<=4 and sandbox.available()
 out=arg.out.resolve()
 if arg.mode in ('plan','all'):
  out.mkdir(parents=True,exist_ok=False);plan,new=create_plan(out)
 else:
  plan=rows(out/'manifest.jsonl');new=rows(out/'expanded-manifest.jsonl')
 pins={str(p):r.sha(p) for p in (arg.native,arg.binary,HERE/'corpus.py',HERE/'scan.cjs',ACORN,NODE,P(sandbox.__file__),P(r.__file__),BASE,VENDOR,VRESULT)}
 pinfile=out/'pins.json'
 if pinfile.exists():assert json.loads(pinfile.read_text())==pins
 else:pinfile.write_text(json.dumps(pins,indent=2))
 if arg.mode=='plan':return
 work=out/('work-'+arg.mode);work.mkdir()
 if arg.mode in ('parse','all'):campaign(plan[:arg.limit] if arg.limit else plan,lambda c:parse(c,arg.native.resolve(),work,10),out,'parse',arg.workers,lambda x:x['status'])
 if arg.mode in ('runtime','all'):
  # Existing control gate catches false completion and fallback.
  controls=r.controls(work,arg.binary.resolve(),arg.native.resolve(),12)
  (out/'runtime-controls.json').write_text(json.dumps(controls,indent=2))
  campaign(new[:arg.limit] if arg.limit else new,lambda c:r.run_case(c,arg.binary.resolve(),arg.native.resolve(),15,work),out,'runtime',arg.workers,lambda x:x['jx_reference']['status'])
 assert all(r.sha(P(p))==h for p,h in pins.items())
if __name__=='__main__':main()
