"""Portable legacy SpiderMonkey reportCompare/reportMatch contract.
Original tests remain byte-identical. Explicitly adapted harness only;
GC and JIT dependent tests are not admitted.
"""
import pathlib,sys,re,json,collections,concurrent.futures as cf,os,time,tempfile,secrets
P=pathlib.Path;HERE=P(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent));sys.path.insert(0,str(HERE.parent/'revision2'))
import runner as r,adapters as a,sandbox
r.proc=sandbox.proc;r.sandbox_available=sandbox.available
BASE=a.EXT/'spidermonkey/js/src/tests'
ROOT=BASE/'non262'
OLD=P('/mnt/temp/jx-universal-matrix-20261126/baseline-full/manifest.jsonl')
ORIG_EXPECTED=r.expected_ok
REPORT=re.compile(r'\b(?:reportCompare|reportMatch|AddTestCase|TestCase)\s*\(')
ALLOW={'reportCompare','reportMatch','printBugNumber','printStatus','inSection','assertEqArray','assertDeepEq'}
BLOCK=re.compile(r'\b(?:gc\w*|oom\w*|options|version|setJitCompilerOption|inIon|inJit|bailout|enableGeckoProfiling|disassemble|wasm\w*|expectExitCode|reportFailure|getTestCases|testLoopCount|drainJobQueue|assertEventually\w*|getPromiseResult|evaluate|newGlobal|evalcx|compareSource|uneval|toSource|isProxy|isAsmJS\w*|isLazyFunction|setGlobalJitCompilerOption|setInterruptCallback|interruptIf|setGCCallback|setTimeZone|setDefaultLocale|JX_SM_CASES|__jx_sm_verify)\b')
# The root shell has an unconditional gcparam call used to tune SpiderMonkey's
# collector. It is explicitly omitted for all engines in this non-GC lane.
def helper(out):
 src=BASE/'shell.js';t=src.read_text()
 old="    gcparam('parallelMarkingThresholdMB', 0);"
 assert t.count(old)==1
 p=out/'portable-shell.js';p.write_text(t.replace(old,'    // GC tuning omitted in portable non-GC lane.'))
 return p
def expected(c,lines):
 if c.get('kind')!='sm-report':return ORIG_EXPECTED(c,lines)
 if not lines or not re.fullmatch(r'JX_SM_CASES [1-9][0-9]*',lines[-1]):return False
 return sum(x.startswith(' PASSED! ') for x in lines[:-1])>0 and not any(' FAILED! ' in x for x in lines)
r.expected_ok=expected
def plan(shell):
 for line in OLD.open():
  m=json.loads(line)
  if m['suite']!='sm-jstests' or m['status']!='deferred' or m['reason'] not in ('host_specific_or_dependency','only_assertEq_portable_subset','additional_shell_contract'):continue
  p=P(m['path'])
  if p.is_symlink() or not p.is_file():continue
  t=p.read_text()
  if not REPORT.search(t) or a.ASYNC.search(t) or a.NATIVE.search(t) or BLOCK.search(t) or a.DIRECTIVE.search(t):continue
  if re.search(r'\b(?:import|export)\s*(?:[({*\w]|["\'])|\|reftest\||\|jit-test\||\b(?:Date\.now|Math\.random|performance\.now)\s*\(',t):continue
  if any(m.group(0).strip().rstrip('(.[').strip() not in ALLOW for m in a.HOST.finditer(t)):continue
  # Preserve actual nested shell dependencies. Admit only cases without
  # additional directory shell files (which can supply engine-specific APIs).
  nested=[parent/'shell.js' for parent in reversed(p.parents) if parent!=ROOT and parent.is_relative_to(ROOT) and (parent/'shell.js').is_file()]
  if any(q.stat().st_size and (a.HOST.search(q.read_text()) or a.ASYNC.search(q.read_text()) or BLOCK.search(q.read_text()) or a.NATIVE.search(q.read_text())) for q in nested):continue
  if re.search(r'\b(?:print|reportCompare|reportMatch|TestCase|AddTestCase|assertEq|assertDeepEq)\s*=|\b(?:delete|function)\s+(?:print|reportCompare|reportMatch|getTestCases)\b',t):continue
  yield dict(suite=m['suite'],file=m['file'],path=str(p),kind='sm-report',source_sha256=m['source_sha256'],headers=[str(shell),str(ROOT/'shell.js'),*map(str,nested),str(HERE/'report-capture.js')],posts=[str(HERE/'report-post.js')],strict=False,printing=True,checks=[],expected=None)
def run_verified(c,binary,native,timeout,work):
 q=r.run_case(c,binary,native,timeout,work)
 # Compare against original upstream shell on native SpiderMonkey, including
 # its real GC configuration. Any adapter-induced mismatch is unresolved.
 with tempfile.TemporaryDirectory(dir=work) as d:
  wd=P(d);wd.chmod(0o777)
  marker='JX_REGRESSION_END_'+secrets.token_hex(16)
  paths=[BASE/'shell.js',*map(P,c['headers'][1:]),P(c['path']),*map(P,c['posts'])]
  # Stage all scripts in the private sandbox. Preserve separate Script goals.
  staged=[r.write(wd/f'original-{i}.js',p.read_text()) for i,p in enumerate(paths)]
  end=r.write(wd/'completion.js','print('+json.dumps(marker)+');')
  sm=next(p for n,f,p,k in r.ENGINE_SPECS if n=='sm')
  proc=sandbox.proc([sm,*[v for p in staged+[end] for v in ('-f',p)]],wd,timeout)
  verdict=r.classify_shell(proc,c,marker)
  matches=verdict['status']=='observed_pass' and verdict.get('output')==q['oracle']
  q['original_spidermonkey']=dict(process=proc,verdict=verdict,oracle_matches=matches,source_sha256={str(p):r.sha(p) for p in paths})
  if not matches:
   q['adapted_reference']=q['jx_reference'].copy()
   q['jx_reference']=q['jx_reference']|dict(status='unverified',reason='original_vendor_contract_not_corroborated')
   for tier in ('jx_vm','jx_compiled'):
    q[tier]=q[tier]|dict(status='unverified',reason='original_vendor_contract_not_corroborated')
 return q
def main():
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=P,required=True);ap.add_argument('--binary',type=P,required=True);ap.add_argument('--native',type=P,required=True);ap.add_argument('--limit',type=int,default=0);ap.add_argument('--workers',type=int,default=2);arg=ap.parse_args()
 assert sandbox.available() and 1<=arg.workers<=4
 out=arg.out.resolve();out.mkdir();work=out/'work';work.mkdir()
 shell=helper(out)
 cases=list(plan(shell))
 if arg.limit:cases=cases[:arg.limit]
 print('admitted',len(cases),flush=True)
 # Independently verify a positive, a deliberate failure and empty report.
 controls=[]
 for name,src,want in [('valid','reportCompare(42,6*7,"valid");',True),('invalid','reportCompare(42,41,"invalid");',False),('empty','var x=42;',False),('nan','reportCompare(NaN,NaN,"nan");',True)]:
  p=out/(name+'.js');p.write_text(src)
  c=dict(suite='control',file=p.name,path=str(p),kind='sm-report',source_sha256=r.sha(p),headers=[str(shell),str(ROOT/'shell.js'),str(HERE/'report-capture.js')],posts=[str(HERE/'report-post.js')],strict=False,printing=True)
  q=r.run_case(c,arg.binary.resolve(),arg.native.resolve(),10,work)
  accepted=q['jx_reference']['status'] in ('corroborated_pass','observed_pass')
  assert accepted==want,(name,q['jx_reference'],q['oracle'])
  controls.append(dict(name=name,expected=want,result=q))
 (out/'controls.json').write_text(json.dumps(controls,indent=2))
 print('four report controls passed',flush=True)
 pins={str(p):r.sha(p) for p in [arg.binary,arg.native,BASE/'shell.js',ROOT/'shell.js',shell,HERE/'report-capture.js',HERE/'report-post.js',P(__file__),P(r.__file__),P(sandbox.__file__),*[P(q) for c in cases for q in c['headers']]]}
 (out/'pins.json').write_text(json.dumps(pins,indent=2))
 (out/'manifest.jsonl').write_text(''.join(json.dumps(c)+'\n' for c in cases))
 counts=collections.Counter();seen=set()
 def report(done=False):
  d=dict(expected=len(cases),completed=len(seen),complete=done,counts=dict(counts),original_shell_sha256=r.sha(BASE/'shell.js'),adapted_shell_sha256=r.sha(shell))
  p=out/'summary.tmp';p.write_text(json.dumps(d,indent=2));p.replace(out/'summary.json');print(d,flush=True)
 report()
 with (out/'results.jsonl').open('x',buffering=1) as f,cf.ThreadPoolExecutor(max_workers=arg.workers) as pool:
  for fut in cf.as_completed([pool.submit(run_verified,c,arg.binary.resolve(),arg.native.resolve(),15,work) for c in cases]):
   q=fut.result();assert q['file'] not in seen and q['source_sha256']==r.sha(ROOT/q['file']);seen.add(q['file']);counts[q['jx_reference']['status']]+=1;f.write(json.dumps(q)+'\n')
   if len(seen)%10==0:report()
  f.flush();os.fsync(f.fileno())
 assert len(seen)==len(cases) and all(r.sha(P(p))==h for p,h in pins.items())
 report(True)
if __name__=='__main__':main()
