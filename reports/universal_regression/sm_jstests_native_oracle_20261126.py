"""Original SpiderMonkey legacy reftest metadata, native harness oracle, JX reexecution."""
import pathlib,sys,json,collections,concurrent.futures as cf,tempfile,re,contextlib,io
P=pathlib.Path;U=P('/mnt/temp/jx-universal-matrix-20261126');S=U/'revision7-snapshot'
sys.path[:0]=[str(S),str(S/'revision2')]
import runner as r,sandbox,vendor
src=sandbox.EXT/'spidermonkey/js/src';root=src/'tests';sys.path.insert(0,str(root))
from lib import manifest,tests,results
D=P(sys.argv[1]);D.mkdir(exist_ok=False);W=D/'work';W.mkdir()
B=P(sys.argv[2]);SM=vendor.S/'sm';pin=r.sha(B);smpin=r.sha(SM);assert sandbox.available()
env={'TZ':'PST8PDT','LC_ALL':'en_US.UTF-8','LANG':'en_US.UTF-8','XRE_NO_WINDOWS_CRASH_DIALOG':'1'}
with tempfile.TemporaryDirectory(dir=W) as td:
 w=P(td);w.chmod(0o777);q=sandbox.proc([SM,'-e','print(getBuildConfiguration("debug"))'],w,10,env)
 assert r.clean(q) and q['stdout'].strip() in ('true','false'),q
 info=manifest.XULInfo('x86_64-linux','Linux',q['stdout'].strip()=='true')
class Tester:
 def __init__(self):self.cache={}
 def test(self,cond,options=()):
  key=(cond,tuple(options))
  if key not in self.cache:
   if not vendor.valid_flags(options,'sm'):raise ValueError('unsupported predicate options')
   with tempfile.TemporaryDirectory(dir=W) as td:
    w=P(td);w.chmod(0o777);q=sandbox.proc([SM,*options,'--no-baseline','--no-blinterp','-e',info.as_js(),'-e',f'print(!!({cond}))'],w,10,env)
   if not r.clean(q) or q['stdout'].strip() not in ('true','false'):raise ValueError('unresolved predicate '+cond)
   self.cache[key]=q['stdout'].strip()=='true'
  return self.cache[key]
tester=Tester();entries=manifest._parse_external_manifest(str(root/'jstests.list'),'')
m={(x['suite'],x['file']):x for x in map(json.loads,(U/'v6-all-corpus/manifest.jsonl').open())}
old=[x for x in map(json.loads,open('/mnt/temp/jx-full-external-runtime-v2-20261126/results.jsonl')) if x['suite']=='sm-jstests' and x['status']=='unverified']
assert len(old)==1172
gc="    gcparam('parallelMarkingThresholdMB', 0);";shell=(root/'shell.js').read_text();assert shell.count(gc)==1
def report_lines(s):return [x for x in s.splitlines() if x.startswith((' PASSED!',' FAILED!','--- NOTE: IN THIS TESTCASE, WE EXPECT EXIT CODE'))]
def result(t,q):
 if q['code'] is None or q['timeout'] or q['output_limited']:return 'UNVERIFIED',[]
 z=results.TestResult.from_output(results.TestOutput(t,[],q['stdout'],q['stderr'],q['code'],q['ms']/1000,q['timeout']))
 return z.result,z.results
def plan(o):
 c=m[o['suite'],o['file']];p=P(c['path']);assert r.sha(p)==c['source_sha256']==o['source_sha256'];t=tests.RefTestCase(str(root),str(p.relative_to(root)));reason=None;msg=io.StringIO()
 try:
  with contextlib.redirect_stdout(msg):
   manifest._apply_external_manifests(t.path,t,entries,tester);manifest._parse_test_header(str(p),t,tester)
  if msg.getvalue():reason='upstream_metadata_warning'
  elif not t.enable or not t.expect or t.random:reason='upstream_skip_expected_failure_or_random'
  elif not vendor.valid_flags(t.options,'sm'):reason='unsupported_shell_option'
 except Exception as e:reason='unresolved_metadata:'+str(e)
 return o,c,p,t,reason
# Native metadata predicates are evaluated once, serially and inside the sandbox.
plans=[plan(o) for o in old]
def run(item):
 o,c,p,t,reason=item;a=c['ast'];z=dict(suite=o['suite'],file=o['file'],source_sha256=c['source_sha256'],before=o['status'],status='unverified',reason=reason,metadata=dict(terms=t.terms,error=t.error,options=t.options,module=t.is_module,async_test=t.is_async))
 if reason:return z
 with tempfile.TemporaryDirectory(dir=W) as td:
  w=P(td);w.chmod(0o777);cmd=t.get_command([str(SM)],str(w));n=sandbox.proc(cmd,w,25,env);nv,checks=result(t,n);z.update(reference=n,native_result=nv,native_checks=checks)
  if nv!='PASS':z['reason']='native_original_contract_not_passed';return z
  hs=[]
  for h in t.prefix_command()[1::2]:
   f=P(h).resolve();assert f.is_relative_to(root.resolve())
   text=f.read_text()
   if f==root/'shell.js':text=text.replace(gc,'    // Only host GC tuning omitted; all original assertions retained.')
   hs.append(r.write(w/('%02d-shell.js'%len(hs)),text))
  e=w/'evidence.json';q=sandbox.proc([B,'--source',p,'--sm-shell-root',src,'--evidence',e,*[v for f in hs for v in ('--include',f)],*(['--module'] if t.is_module else [])],w,25,env)
  ev=None
  if r.clean(q) and e.is_file():
   try:ev=json.loads(e.read_text())
   except ValueError:pass
  st,rs=r.native_verdict(ev);z.update(process=q,evidence=ev,semantic_projection='original_shell_except_gc_tuning')
  if q['timeout']:z['reason']='resource_budget_timeout';return z
  if t.error or t.path.endswith('-n.js') or n['code']!=0 or t.options or a.get('nondeterministic') or t.is_async:
   z['reason']='specialized_original_contract_requires_separate_verification';return z
  supported={'reportCompare','reportMatch','printBugNumber','printStatus','inSection','assertEqArray','assertDeepEq','assertEq','load','loadRelativeToScript','read','readRelativeToScript','drainJobQueue'}
  if set(a.get('hosts',[]))-supported:z['reason']='vendor_host_contract';return z
  if st=='fail':z.update(status='fail',reason='runtime_error_against_native_pass');return z
  if st!='observed_pass':z['reason']=rs;return z
  actual=report_lines(q['stdout']);expected=report_lines(n['stdout'])
  if not expected or not any(x.startswith(' PASSED!') for x in expected):z['reason']='no_upstream_positive_assertion';return z
  if actual!=expected or q['stdout']!=n['stdout']:z.update(status='fail',reason='original_report_transcript_mismatch');return z
  z.update(status='pass',reason='original_assertion_reports_and_full_native_output_match');return z
counts=collections.Counter();reasons=collections.Counter()
def report(done=False):
 tmp=D/'summary.tmp';tmp.write_text(json.dumps(dict(expected=len(plans),completed=sum(counts.values()),complete=done,counts=dict(counts),reasons=dict(reasons),binary_sha256=pin,native_sha256=smpin),indent=2));tmp.replace(D/'summary.json')
report()
with (D/'results.jsonl').open('x',buffering=1) as f,cf.ThreadPoolExecutor(max_workers=4) as pool:
 for z in pool.map(run,plans):
  counts[z['status']]+=1;reasons[z['reason']]+=1;f.write(json.dumps(z)+'\n')
  if sum(counts.values())%10==0:report()
assert r.sha(B)==pin and r.sha(SM)==smpin
report(True)
