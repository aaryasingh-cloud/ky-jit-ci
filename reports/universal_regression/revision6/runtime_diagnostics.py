"""Every indexed file gets an explicit JX capability record.
Runtime probes of original sources are NOT vendor conformance verdicts."""
import argparse,collections,json,pathlib,re,sys,tempfile,time,os
P=pathlib.Path;HERE=P(__file__).resolve().parent
import corpus
r=corpus.r;a=corpus.a;sandbox=corpus.sandbox
D=corpus.D
def confined(p,root):
 p=p.resolve()
 if not p.is_relative_to(root.resolve()) or not p.is_file():raise ValueError('unavailable dependency: '+str(p))
 return p
def contract(c,vm):
 p=P(c['path']);suite=c['suite'];t=p.read_text();headers=[];notes=[]
 if suite=='v8-mjsunit':
  root=a.EXT/'v8'
  if not re.search(r'^// NO HARNESS$',t,re.M):headers.append(root/'test/mjsunit/mjsunit.js')
  for line in re.findall(r'//\s+Files:(.*)',t):
   for rel in line.split():headers.append(confined(root/rel,root))
 elif suite=='sm-jit':
  # The original prologue deliberately installs dummy GC/OOM functions.
  # Do NOT install those dummies. Use only the genuine portable assertions
  # and any real declared dependencies from the vendor manifest.
  headers=[HERE.parent/'assert_eq.js']
  notes.append('upstream_gc_oom_prologue_not_emulated')
  if vm and vm.get('status')=='ready':
   headers.extend(P(x) for x in vm.get('dependencies',[]) if P(x).name!='prologue.js')
  elif re.search(r'\|jit-test\|.*(?:include|local-include|module)',t.split('\n',1)[0]):
   raise ValueError('vendor dependency or module contract unresolved')
 elif suite=='sm-jstests':
  root=a.EXT/'spidermonkey/js/src/tests'
  headers=[HERE.parent/'assert_eq.js',root/'shell.js']
  for parent in reversed(p.parents):
   if parent!=root and parent.is_relative_to(root) and (parent/'shell.js').is_file():headers.append(parent/'shell.js')
  notes.append('original_shell_includes_real_gc_tuning_not_stubbed')
 elif suite=='v8-webkit':
  headers=[HERE.parent/'revision3/webkit-print.js',a.EXT/'v8/test/webkit/resources/standalone-pre.js']
  notes.append('diagnostic_test_body_only_no_postlude_credit')
 # Original specialized flags are preserved in ledger, not passed to JX as
 # if they were compatible with JX's unrelated execution options.
 if c.get('vendor_flags'):notes.append('vendor_flags_not_emulated')
 if c['ast'].get('async'):notes.append('no_vendor_async_completion_certification')
 if suite in ('hermes','static-hermes'):notes.append('runtime_probe_not_lit_or_bytecode_certification')
 return headers,notes
def probe(c,parse,vm,native,work,timeout):
 common=dict(suite=c['suite'],file=c['file'],source_sha256=c['source_sha256'],parse_goal=c['parse_goal'],parser_status=parse['status'],runtime_contract=c['runtime_contract'],vendor_flags=c['vendor_flags'],semantic_pass_credit=0)
 if c['original_reason']=='helper_or_fixture' or c['runtime_contract']=='fixture_or_helper' or (vm and vm.get('reason')=='helper'):
  return common|dict(status='fixture_or_helper_parse_only')
 if parse['status']!='parser_accepted':
  return common|dict(status='runtime_not_entered_'+parse['status'])
 p=P(c['path']);assert r.sha(p)==c['source_sha256']
 try:headers,notes=contract(c,vm)
 except (ValueError,UnicodeError,OSError) as e:return common|dict(status='dependency_contract_unresolved',diagnostic=str(e))
 with tempfile.TemporaryDirectory(dir=work) as d:
  wd=P(d);wd.chmod(0o777)
  staged=[];hashes={}
  for i,h in enumerate(headers):
   if not h.is_file():return common|dict(status='dependency_contract_unresolved',diagnostic=str(h))
   try:hashes[str(h)]=r.sha(h);staged.append(r.write(wd/f'header-{i}.js',h.read_text()))
   except (UnicodeError,OSError) as e:return common|dict(status='dependency_contract_unresolved',diagnostic=str(e))
  e=wd/'evidence.json'
  cmd=[native,'--source',p,'--evidence',e,*[x for f in staged for x in ('--include',f)]]
  if c['parse_goal']=='module':cmd+=['--module']
  q=sandbox.proc(cmd,wd,timeout);ev=None
  if r.clean(q) and e.is_file():
   try:ev=r.jread(e)
   except (ValueError,OSError):pass
  status='diagnostic_process_inconclusive'
  if isinstance(ev,dict) and ev.get('protocol')==1 and ev.get('audit_revision')==2 and ev.get('tier')=='reference_interpreter':
   st,reason=r.native_verdict(ev)
   if st=='observed_pass':status='diagnostic_normal_completion'
   elif ev.get('phase')=='setup':status='diagnostic_helper_setup_error'
   elif ev.get('phase')=='resolution':status='diagnostic_module_link_error'
   elif ev.get('outcome')=='error':status='diagnostic_native_error'
   else:status='diagnostic_'+reason
  assert r.sha(p)==c['source_sha256'] and all(r.sha(P(h))==v for h,v in hashes.items())
  return common|dict(status=status,evidence=ev,process=q,dependencies=hashes,contract_notes=notes)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=P,required=True);ap.add_argument('--native',type=P,required=True);ap.add_argument('--workers',type=int,default=2);ap.add_argument('--timeout',type=int,default=8);args=ap.parse_args()
 assert sandbox.available() and 1<=args.workers<=4
 src=D/'v6-all-corpus';out=args.out.resolve();out.mkdir();work=out/'work';work.mkdir()
 plan=corpus.rows(src/'manifest.jsonl')
 assert len(plan)==29600
 (out/'manifest.jsonl').write_text(''.join(json.dumps(c)+'\n' for c in plan))
 vm={x['file']:x for x in corpus.rows(corpus.VENDOR)}
 # The completed parser ledger is a prerequisite, not a guessed result.
 deadline=time.monotonic()+14400
 while True:
  s=json.loads((src/'parse-summary.json').read_text())
  if s['complete']:break
  if time.monotonic()>deadline:raise RuntimeError('parser campaign not complete')
  time.sleep(10)
 parsed={(x['suite'],x['file']):x for x in corpus.rows(src/'parse-results.jsonl')}
 assert len(parsed)==len(plan)==29600
 pins={str(p):r.sha(p) for p in (args.native,src/'manifest.jsonl',src/'parse-results.jsonl',corpus.VENDOR,P(__file__),P(sandbox.__file__),HERE.parent/'assert_eq.js',HERE.parent/'revision3/webkit-print.js')}
 (out/'pins.json').write_text(json.dumps(pins,indent=2))
 def run(c):
  p=parsed[(c['suite'],c['file'])];assert p['source_sha256']==c['source_sha256']
  return probe(c,p,vm.get(c['path']),args.native.resolve(),work,args.timeout)
 corpus.campaign(plan,run,out,'runtime-diagnostic',args.workers,lambda x:x['status'])
 assert all(r.sha(P(p))==h for p,h in pins.items())
if __name__=='__main__':main()
