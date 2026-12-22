"""Complete inventory runtime audit with real opt-in shell hosts and upstream FileCheck. Reference-tier only."""
import pathlib,sys,json,collections,concurrent.futures as cf,tempfile,re,hashlib,os
P=pathlib.Path
U=P('/mnt/temp/jx-universal-matrix-20261126'); S=U/'revision7-snapshot'
sys.path[:0]=[str(S),str(S/'revision2')]
import runner as r,sandbox
D=P(sys.argv[1]);D.mkdir();work=D/'work';work.mkdir()
native=P(sys.argv[2]);pin=r.sha(native)
assert sandbox.available()
cases={};old={}
for lane in ['baseline-full','v3-webkit-recheck','v2-portable-dependencies','v5-sm-report','v5-hermes-filecheck','v6-all-corpus']:
 m=U/lane/('expanded-manifest.jsonl' if lane=='v6-all-corpus' else 'manifest.jsonl')
 p=U/lane/('runtime-results.jsonl' if lane=='v6-all-corpus' else 'results.jsonl')
 manifest={(x['suite'],x['file']):x for x in map(json.loads,m.open())}
 for x in map(json.loads,p.open()):
  if 'jx_reference' not in x:continue
  k=x['suite'],x['file'];cases[k]=manifest[k];old[k]=x
assert len(cases)==7461
def execute(k):
 c=cases[k];o=old[k];p=P(c['path']);assert r.sha(p)==c['source_sha256']==o['source_sha256']
 with tempfile.TemporaryDirectory(dir=work) as td:
  w=P(td);w.chmod(0o777)
  b=w/'original.js';b.write_bytes((b'"use strict";\n' if c.get('strict_prefix') else b'')+p.read_bytes())
  hs=[]
  for i,n in enumerate(c.get('headers',[])):
   f=r.write(w/f'header-{i}.js',(S/'assert_eq.js' if n=='@assertEq' else P(n)).read_text());assert r.sha(f)==o['helper_sha256'][n];hs.append(f)
  # Legacy Hermes manifests have no print header: their pinned oracle uses
  # shell-style space-joined ToString, not the reference debug printer.
  # Use the existing real adapter, keeping original test bytes and all pinned
  # historical helper hashes intact. Never substitute an expected transcript.
  if c['kind']=='hermes' and not hs:
   hs.append(r.write(w/'hermes-print.js',(U/'revision5-hermes-snapshot/revision3/webkit-print.js').read_text()))
  alias=None
  if c['kind']=='mjsunit' and not re.search(r'\b(?:assert|compareArray)\b',b.read_text()):
   names=['assertSame','assertEquals','assertTrue','assertFalse','assertThrows','assertArrayEquals','assertNotSame','assertNotEquals','assertNull','assertNotNull','assertInstanceof','assertDoesNotThrow']
   used=[n for n in names if re.search(r'\b'+n+r'\s*\(',b.read_text())]
   if used:
    alias=r.write(w/'assertion-identities.js','var assert = {'+','.join(k+':'+v for k,v in zip(['sameValue','notSameValue','throws','compareArray'],used[:4]))+'};\n'+('var compareArray = '+used[4]+';\n' if len(used)>4 else ''));hs.append(alias)
  assert (r.sha(alias) if alias else None)==o['assertion_alias_sha256']
  posts=[]
  for i,n in enumerate(c.get('posts',[])):
   f=r.write(w/f'post-{i}.js',P(n).read_text());assert r.sha(f)==o['post_sha256'][n];posts.append(f)
  if c.get('expected'):assert r.sha(P(c['expected']))==o['expected_sha256']
  if posts:b=r.write(w/'native-body.js',b.read_text()+'\n;\n'+'\n;\n'.join(x.read_text() for x in posts))
  ev=w/'evidence.json';q=sandbox.proc([native,'--source',b,'--evidence',ev,*[v for f in hs for v in ('--include',f)]],w,15);e=None
  if r.clean(q) and ev.exists():
   try:e=json.loads(ev.read_text());status,reason=r.native_verdict(e)
   except (ValueError,KeyError,TypeError):status,reason='unverified','invalid_native_evidence'
  else:status,reason='unverified',r.fail_reason(q) if not r.clean(q) else 'missing_native_evidence'
  oracle=o['oracle'];lines=q['stdout'].splitlines()
  if status=='observed_pass':
   if c['kind']=='sm-report':
    good=bool(lines and re.fullmatch(r'JX_SM_CASES [1-9][0-9]*',lines[-1]) and any(x.startswith(' PASSED! ') for x in lines[:-1]) and not any(' FAILED! ' in x for x in lines))
   else:good=r.expected_ok(c,lines)
   if not good:status,reason='fail','expected_output_mismatch'
   elif oracle is None:status,reason='unverified','independent_oracle_unavailable'
   elif lines!=oracle:status,reason='fail','differential_output_mismatch'
   elif e['assertions_entered'] or c.get('checks') or c.get('expected') or c.get('exact_output') is not None:status,reason='corroborated_pass','native_evidence_and_pinned_independent_output'
   else:reason='corroborated_completion_assertion_count_unavailable'
  elif status=='fail' and oracle is None:status,reason='unverified','native_failure_without_portable_oracle'
  if c['kind']=='sm-report' and not o.get('original_spidermonkey',{}).get('oracle_matches'):status,reason='unverified','original_vendor_contract_not_corroborated'
  if c['kind']=='hermes-filecheck':
   orig=o.get('llvm_filecheck',{}).get('native',[])
   if not orig or not all(r.clean(z) for z in orig):status,reason='unverified','original_filecheck_not_reproduced'
   elif status in ('observed_pass','corroborated_pass'):
    f=r.write(w/'actual.txt',q['stdout'])
    for v in c['variants']:
     cmd=[('--input-file='+str(f)) if x=='--input-file=@OUTPUT@' else x for x in v['check']]
     if not r.clean(sandbox.proc(cmd,w,10)):status,reason='unverified','jx_filecheck_not_reproduced';break
  return dict(suite=k[0],file=k[1],source_sha256=c['source_sha256'],previous=o['jx_reference']['status'],status=status,reason=reason,evidence=e,process=q)

# All remaining original sources, including parser-negative, module and vendor-specific cases.
inventory={(x['suite'],x['file']):x for x in map(json.loads,(U/'v6-all-corpus/manifest.jsonl').open())}
assert len(inventory)==29600
vendor={x['file']:x for x in map(json.loads,(U/'v2-native-vendor/results.jsonl').open())}
vendor_plan={x['file']:x for x in map(json.loads,(U/'v2-native-vendor/manifest.jsonl').open())}
parser={(x['suite'],x['file']):x for x in map(json.loads,(U/'v7-reconciled-1795701851/ledger.jsonl').open())}
policy={(x['suite'],x['file']):x for x in map(json.loads,(U/'v6-jsc-policy/manifest.jsonl').open())}
policy_old={(x['suite'],x['file']):x for x in map(json.loads,(U/'v6-jsc-policy/runtime-results.jsonl').open())}
path_keys={c['path']:k for k,c in cases.items()}
ext=sandbox.EXT
# Extract ONLY the actual upstream, portable helper; don't install dummy GC/OOM APIs.
prologue=ext/'spidermonkey/js/src/jit-test/lib/prologue.js'
append=re.search(r'var appendToActual = function\(s\) \{\s*actual \+= s \+ \x27,\x27;\s*\}',prologue.read_text()).group(0)
print_helper=U/'revision5-hermes-snapshot/revision3/webkit-print.js'
sm_shell=ext/'spidermonkey/js/src/tests/shell.js'
shell_code=sm_shell.read_text()
gc_line="    gcparam('parallelMarkingThresholdMB', 0);"
assert shell_code.count(gc_line)==1
shell_code=shell_code.replace(gc_line,'    // Omitted host GC tuning in reference semantic projection.')
# No fake host API is introduced. Assertions must execute their real body.
def full(k):
 c=inventory[k];p=P(c['path']);assert r.sha(p)==c['source_sha256']
 v=vendor.get(c['path']);vm=vendor_plan.get(c['path'],{});ast=c['ast'];suite=c['suite']
 # Known portable ledger contracts keep byte-pinned test helpers and independent output.
 oldkey=path_keys.get(c['path'])
 # Re-run missing SM append helper, and known Hermes printing contracts with real shell adapter separately.
 if oldkey is not None and suite not in ('sm-jit','jsc-stress','hermes','static-hermes'):
  z=execute(oldkey);z['suite'],z['file']=k
  z['original_contract']='portable_semantic_projection'
  z['execution_attempted']=True
  if z['status'] in ('corroborated_pass','observed_pass'):return z
 with tempfile.TemporaryDirectory(dir=work) as td:
  w=P(td);w.chmod(0o777);hs=[];notes=[];posts=[]
  def add(name,text):
   f=r.write(w/('%02d-' %len(hs)+name),text);hs.append(f)
  def include(path):
   path=P(path)
   if not path.is_file():notes.append('missing_dependency:'+str(path));return
   try:add(path.name,path.read_text())
   except UnicodeError:notes.append('invalid_dependency_encoding:'+str(path))
  source=p;kind='script';expected=None;explicit=False
  try:t=p.read_text()
  except UnicodeError:t='';notes.append('invalid_source_encoding')
  module=c['parse_goal']=='module' or bool(vm.get('module'))
  if suite=='v8-mjsunit':
   if not re.search(r'^// NO HARNESS$',t,re.M):include(ext/'v8/test/mjsunit/mjsunit.js')
   deps=vm.get('dependencies',[])
   for dep in deps:
    if P(dep).name!='mjsunit.js':include(dep)
   if not deps and re.search(r'^//\s*Files:',t,re.M):notes.append('unresolved_declared_files')
  elif suite=='sm-jit':
   include(S/'assert_eq.js');add('append.js',append+'\n')
   for dep in vm.get('dependencies',[]):
    if P(dep).name!='prologue.js':include(dep)
   if re.search(r'\|jit-test\|.*(?:include|local-include)',t.split('\n',1)[0]) and not vm.get('dependencies'):notes.append('unresolved_declared_files')
   notes.append('gc_oom_prologue_not_emulated')
  elif suite=='sm-jstests':
   include(S/'assert_eq.js');add('shell.js',shell_code)
   root=ext/'spidermonkey/js/src/tests'
   for parent in reversed(p.parents):
    if parent!=root and parent.is_relative_to(root) and (parent/'shell.js').is_file():include(parent/'shell.js')
   notes.append('gc_tuning_omitted_no_gc_api_stub')
  elif suite=='v8-webkit':
   include(print_helper);include(ext/'v8/test/webkit/resources/standalone-pre.js')
   post=ext/'v8/test/webkit/resources/standalone-post.js'
   expected=p.with_name(p.stem+'-expected.txt')
   if expected.is_file() and not module:
    source=r.write(w/'test-with-original-post.js',t+'\n;\n'+post.read_text());explicit=True
   else:notes.append('expected_or_post_contract_unavailable')
  elif suite in ('hermes','static-hermes'):include(print_helper)
  elif suite=='jsc-stress' and k in policy:
   include(U/'revision6-jsc-snapshot/revision6/jsc-reference-policy.js')
   notes.append('nonoptimizing_policy_projection_only')
  # Never add fake newGlobal/GC/JIT/wasm/host APIs.
  e=w/'evidence.json'
  host_args=['--sm-shell-root',ext/'spidermonkey/js/src'] if suite=='sm-jit' else ['--jsc-shell'] if suite=='jsc-stress' else []
  q=sandbox.proc([native,'--source',source,'--evidence',e,*[z for f in hs for z in ('--include',f)],*(['--module'] if module else []),*host_args],w,15)
  ev=None
  if r.clean(q) and e.is_file():
   try:ev=json.loads(e.read_text())
   except ValueError:pass
  ns,nr=r.native_verdict(ev)
  status='unverified';reason='no_validated_runtime_oracle';output=q['stdout'].splitlines()
  original='portable_semantic_projection'
  good_vendor=bool(v and v.get('results') and all(z['status']=='native_observed_pass' for z in v['results']))
  # Native reference outputs are usable only when all completed variants agree.
  # A reference-only semantic projection is not native JIT/GC/bytecode certification.
  oracle=None
  if good_vendor and not any(z['process'].get('output_limited') for z in v['results']):
   outs={z['process']['stdout'] for z in v['results']}
   if len(outs)==1:oracle=next(iter(outs)).splitlines()
  if k in policy_old:
   o=policy_old[k];oracle=o.get('oracle')
  elif oldkey is not None:
   o=old[oldkey]
   if o.get('oracle') is not None:oracle=o['oracle']
  # Only award runtime pass for exercised, checked portable contracts.
  # Unknown flags, host APIs, expected skips/exit policies and compiler tests remain explicit.
  host=set(ast.get('hosts',[]))
  allowed={'console'}
  if suite=='sm-jit':
   allowed|={'load','loadRelativeToScript','read','snarf','readRelativeToScript','drainJobQueue','libdir','scriptdir','platform'}
   allowed|={'assertEqArray','assertDeepEq'} if len(hs)>2 else set()
  if suite=='jsc-stress':allowed.add('drainMicrotasks')
  if suite=='sm-jstests':allowed|={'reportCompare','reportMatch','printBugNumber','printStatus','inSection','assertEqArray','assertDeepEq'}
  if k in policy:allowed|={'noInline','noDFG','noFTL','testLoopCount'};original='nonoptimizing_policy_projection_only'
  blocked=host-allowed
  specialized=bool(vm.get('skip_condition') or vm.get('expected_exit',0) or any(z.get('skip_condition') for z in vm.get('variants',[])))
  if vm.get('flags') and k not in policy:original='vendor_flags_not_certified'
  if c['original_reason']=='helper_or_fixture' or c['runtime_contract']=='fixture_or_helper':
   status,reason='not_applicable','fixture_or_helper_not_independent_test'
  elif q['timeout']:
   status,reason='unverified','runtime_timeout_under_15s_budget'
  elif q['code'] is None or q['output_limited'] or q['code']<0:
   status,reason='unverified','process_'+r.fail_reason(q)
  elif ev and ev.get('outcome')=='error' and ev.get('phase')=='setup':
   status,reason='unverified','helper_setup_error'
  elif parser[k]['classification']=='vendor_only_parser_rejected' and ev and not ev.get('parse_completed'):
   status,reason='unsupported','unsupported_vendor_intrinsic_syntax';original='vendor_intrinsic_contract_unsupported'
  elif good_vendor and vm.get('expected_error') in ('SyntaxError','TypeError','RangeError','ReferenceError','Error','URIError','EvalError') and not specialized and not blocked:
   if ev and ev.get('outcome')=='error' and ev.get('error_type')==vm['expected_error'] and ev.get('phase') in ('runtime','parse','resolution'):
    status,reason='pass','typed_expected_vendor_exception'
   elif ev and ev.get('outcome')=='success':status,reason='fail','missing_expected_exception'
   elif ev and ev.get('error_type'):status,reason='fail','wrong_expected_exception'
   else:status,reason='unverified','exception_type_unresolved'
  elif ev and ev.get('outcome')=='error' and ev.get('phase') in ('runtime','parse','resolution') and good_vendor and not vm.get('expected_error') and not specialized:
   diag=ev.get('diagnostic') or ''
   if any(('ReferenceError: '+h+' is not defined') in diag for h in blocked):
    status,reason='unsupported','vendor_host_or_runtime_feature_missing';original='host_contract_unsupported'
   elif notes and any(n.startswith(('unresolved','missing','invalid')) for n in notes):status,reason='unverified','dependency_contract_unresolved'
   else:status,reason='fail','unexpected_engine_exception_against_vendor_reference'
  elif ns=='observed_pass' and not blocked and not specialized and not vm.get('expected_error') and not ast.get('nondeterministic') and (not ast.get('async') or (suite in ('sm-jit','jsc-stress') and bool(host & {'drainJobQueue','drainMicrotasks'}) and ev.get('queued_jobs')==0 and ev.get('unhandled_rejections')==0)) and not ast.get('dynamic') and not any(n.startswith(('unresolved','missing','invalid')) for n in notes):
   if explicit:
    status,reason=('pass','original_webkit_expected_output') if r.expected_ok({'expected':str(expected)},output) else ('fail','original_webkit_output_mismatch')
   elif suite in ('hermes','static-hermes') and good_vendor and v.get('all_declared_variants_executed'):
    # Actual FileCheck, not merely matching normal completion.
    f=r.write(w/'output.txt',q['stdout']);checks=[]
    for variant in v.get('variants',[]):
     cmd=[('--input-file='+str(f)) if x=='--input-file=@OUTPUT@' else x for x in variant.get('check',[])]
     if cmd:checks.append(sandbox.proc(cmd,w,10))
    if checks and len(checks)==len(v['results']):
     status,reason=('pass','original_runtime_filecheck') if all(r.clean(x) for x in checks) else ('fail','original_runtime_filecheck_mismatch')
   elif oracle and good_vendor and v.get('all_declared_variants_executed') and not any(z['process'].get('output_limited') for z in v['results']) and output==oracle and len({z['process']['stdout'] for z in v['results']})==1 and output==next(iter({z['process']['stdout'] for z in v['results']})).splitlines():
    status,reason='pass','nonempty_independent_native_transcript_match'
   elif oracle is not None and (ev.get('assertions_entered',0)>0 or ast.get('asserts') or ast.get('throwing')):
    status,reason=(('pass','executed_assertions_and_reference_output_match') if ev.get('assertions_entered',0)>0 else ('observed_pass','self_check_completion_without_assertion_counter')) if output==oracle else ('fail','reference_output_mismatch')
  elif ev and ev.get('outcome')=='error' and blocked:
   diag=ev.get('diagnostic') or ''
   if any(('ReferenceError: '+h+' is not defined') in diag for h in blocked):status,reason='unsupported','required_host_api_missing';original='host_contract_unsupported'
  return dict(suite=k[0],file=k[1],source_sha256=c['source_sha256'],status=status,reason=reason,evidence=ev,process=q,original_contract=original,host_dependencies=sorted(blocked),notes=notes,execution_attempted=True)
counts=collections.Counter();reasons=collections.Counter();by=collections.defaultdict(collections.Counter);done=0
def summary(complete=False):
 p=D/'summary.tmp';p.write_text(json.dumps(dict(expected=len(keys),completed=done,complete=complete,binary_sha256=pin,counts=dict(counts),reasons=dict(reasons),by_suite={k:dict(v) for k,v in by.items()}),indent=2));p.replace(D/'summary.json')
# Previously unverified first, then previously excluded, then previously passing.
prior={ (x['suite'],x['file']):x['status'] for x in map(json.loads,open('/mnt/temp/jx-external-semantic-rerun-20261126/results.jsonl'))}
keys=sorted(inventory,key=lambda k:({'unverified':0,'fail':1}.get(prior.get(k),2 if k not in prior else 3),k))
if len(sys.argv)>3:keys=keys[:int(sys.argv[3])]
(D/'manifest.jsonl').write_text(''.join(json.dumps(inventory[k])+'\n' for k in keys))
(D/'pins.json').write_text(json.dumps({str(p):r.sha(p) for p in (native,P(__file__),U/'v6-all-corpus/manifest.jsonl',U/'v2-native-vendor/results.jsonl',U/'v2-native-vendor/manifest.jsonl',P(sandbox.__file__))},indent=2))
summary()
with (D/'results.jsonl').open('x',buffering=1) as f,cf.ThreadPoolExecutor(max_workers=4) as pool:
 for z in pool.map(full,keys):
  done+=1;st=z['status'];counts[st]+=1;reasons[z['reason']]+=1;by[z['suite']][st]+=1;f.write(json.dumps(z)+'\n')
  if done%25==0:summary()
assert r.sha(native)==pin
summary(True)
