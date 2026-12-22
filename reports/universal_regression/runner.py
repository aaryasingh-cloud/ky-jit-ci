#!/usr/bin/env python3
"""Universal regression matrix, conservative portable lane, revision 1."""
import argparse,collections,concurrent.futures as cf,hashlib,json,os,pathlib,re,secrets,shutil,signal,subprocess,sys,tempfile,time
import adapters as a
P=pathlib.Path; HERE=P(__file__).resolve().parent
FROZEN=P('/mnt/temp/jx-release-current-20261126-1115')
B=a.BENCH; JS=B/'engine-home/.jsvu/bin'
ENGINE_SPECS=[
 ('d8','v8',JS/'v8','files'),('node26','v8',P('/mnt/temp/jx-v8-modern-20261126/node-v26.13.1-linux-x64/bin/node'),'node'),
 ('node22','v8',P('/usr/bin/node'),'node'),('jsc','jsc',JS/'jsc','files'),('bun','jsc',B/'tools/bun/package/bin/bun','node'),
 ('sm','sm',JS/'sm','sm'),('quickjs-ng','quickjs',JS/'qjs','qjs'),('quickjs','quickjs',B/'tools/quickjs-original/qjs','qjs'),
 ('hermes','hermes',JS/'hermes','concat')]
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,data):p.write_text(data);p.chmod(0o644);return p
def jread(p):
 def unique(pairs):
  out={}
  for k,v in pairs:
   if k in out:raise ValueError('duplicate key')
   out[k]=v
  return out
 return json.loads(p.read_text(),object_pairs_hook=unique)
def sandbox_available():
 p=subprocess.run(['unshare','--net','--','setpriv','--reuid=65534','--regid=65534','--clear-groups','--no-new-privs','true'],capture_output=True)
 return p.returncode==0
def proc(cmd,wd,timeout,envextra=None):
 # All downloaded code runs as an unprivileged uid in a private network
 # namespace. No inherited credentials, no root, no silent unsafe fallback.
 env={'PATH':'/usr/bin:/bin','HOME':str(wd),'TMPDIR':str(wd),'LANG':'C.UTF-8','TZ':'UTC','LC_ALL':'C.UTF-8'}
 env.update(envextra or {})
 prefix=['unshare','--net','--','setpriv','--reuid=65534','--regid=65534','--clear-groups','--no-new-privs','prlimit','--core=0','--fsize=2097152','--nofile=128',f'--cpu={int(timeout)+2}','--']
 t=time.monotonic()
 with tempfile.TemporaryFile() as o,tempfile.TemporaryFile() as e:
  try:
   p=subprocess.Popen(prefix+list(map(str,cmd)),cwd=wd,env=env,stdin=subprocess.DEVNULL,stdout=o,stderr=e,start_new_session=True)
   try:p.wait(timeout=timeout);to=False
   except subprocess.TimeoutExpired:
    os.killpg(p.pid,signal.SIGKILL);p.wait();to=True
   o.seek(0);e.seek(0);out=o.read(2097152);err=e.read(2097152)
   return dict(code=p.returncode,timeout=to,ms=round((time.monotonic()-t)*1000,3),stdout=out.decode('utf-8','replace'),stderr=err.decode('utf-8','replace'),output_limited=len(out)>=2097152 or len(err)>=2097152)
  except OSError as ex:return dict(code=None,timeout=False,stdout='',stderr=str(ex),output_limited=False)
def clean(r):return r['code']==0 and not r['timeout'] and not r['output_limited']
def fail_reason(r):
 if r['timeout']:return 'timeout'
 if r['output_limited']:return 'output_limit'
 if r['code'] is None:return 'spawn_error'
 if r['code']<0:return 'signal_or_crash'
 return 'nonzero_exit'
def checks_ok(lines,checks):
 pos=-1
 for mode,want in checks:
  if mode=='-NEXT':
   pos+=1
   if pos>=len(lines) or lines[pos]!=want:return False
  else:
   try:pos=lines.index(want,pos+1)
   except ValueError:return False
 return bool(checks)
def expected_ok(case,lines):
 if case.get('checks'):return checks_ok(lines,case['checks'])
 if case.get('expected'):
  want=P(case['expected']).read_text().splitlines()
  want=[x for x in want if not x.startswith('#')]
  while want and not want[0].strip():want.pop(0)
  while want and not want[-1].strip():want.pop()
  got=list(lines)
  while got and not got[0].strip():got.pop(0)
  while got and not got[-1].strip():got.pop()
  return got==want and 'TEST COMPLETE' in got and not any(x.startswith('FAIL') for x in got)
 if case.get('exact_output') is not None:return lines==case['exact_output']
 return True
def classify_shell(r,case,marker):
 if not clean(r):return dict(status='unverified' if r['timeout'] or r['output_limited'] or r['code'] is None or r['code']<0 else 'fail',reason=fail_reason(r))
 lines=r['stdout'].splitlines()
 # A zero exit or a printed PASS line alone is not sufficient.
 if lines.count(marker)!=1 or not lines or lines[-1]!=marker:return dict(status='unverified',reason='missing_or_duplicate_completion')
 lines=lines[:-1]
 if not expected_ok(case,lines):return dict(status='fail',reason='expected_output_mismatch',output=lines)
 return dict(status='observed_pass',reason='normal_completion_and_output_contract',output=lines)
def consensus(results):
 groups=collections.defaultdict(set)
 for e in results:
  if e['verdict']['status']=='observed_pass':
   groups[tuple(e['verdict']['output'])].add(e['family'])
 if len(groups)!=1:return None,sorted([sorted(x) for x in groups.values()])
 if not groups:return None,[]
 out,families=next(iter(groups.items()))
 return (list(out) if len(families)>=2 else None),[sorted(families)]
def native_verdict(ev):
 if not isinstance(ev,dict) or ev.get('protocol')!=1 or ev.get('audit_revision')!=2 or ev.get('tier')!='reference_interpreter':return 'unverified','bad_protocol'
 bools=('parse_completed','setup_completed','evaluation_completed','link_completed','async_helper_captured')
 counters=('assertions_entered','async_success','async_failure','queued_jobs','unhandled_rejections','unsupported_host_calls')
 if any(type(ev.get(x)) is not bool for x in bools) or any(type(ev.get(x)) is not int or ev[x]<0 for x in counters):return 'unverified','bad_evidence'
 if ev['unsupported_host_calls']:return 'unverified','unsupported_host'
 if ev.get('phase')=='setup':return 'unverified','helper_setup_failure'
 if ev['unhandled_rejections'] or ev['async_failure']:return 'fail','unexpected_async_error'
 if ev.get('outcome')=='error':return 'fail','native_error'
 if ev['queued_jobs']:return 'unverified','pending_jobs'
 if ev.get('outcome')!='success' or ev.get('phase')!='runtime' or not all(ev[x] for x in ('parse_completed','setup_completed','evaluation_completed')):return 'unverified','incomplete_native_evidence'
 return 'observed_pass','native_completion'
def compare_tier(r,wanted,expected):
 tiers=re.findall(r'^JX-TIER: (\w+)$',r['stderr'],re.M)
 # Tier trace comes from the frozen CLI, but isn't full function-level
 # execution evidence. A failure without a tier tag cannot be assigned.
 if not clean(r):return dict(status='unverified',reason=fail_reason(r),actual_tiers=tiers)
 if tiers!=[wanted]:return dict(status='unverified',reason='tier_not_executed',actual_tiers=tiers)
 if r['stdout'].splitlines()!=expected:return dict(status='fail',reason='tier_output_mismatch',actual_tiers=tiers)
 return dict(status='observed_pass',reason='tier_trace_and_output_match',actual_tiers=tiers)
def command(engine,kind,headers,body,post,wd,strict):
 files=headers+[body]+post
 if kind=='files':return [engine,*files]
 if kind=='sm':return [engine,*[v for p in files for v in ('-f',p)]]
 if kind=='qjs':return [engine,'--script',*[v for p in files[:-1] for v in ('-I',p)],files[-1]]
 if kind=='node':return [engine,'--unhandled-rejections=strict',wd/'shell_driver.cjs',*files] if 'node' in engine.name else [engine,wd/'shell_driver.cjs',*files]
 if kind=='concat':
  if strict and headers:return None
  return [engine,write(wd/'concat.js','\n;\n'.join(p.read_text() for p in files))]
 raise ValueError(kind)
def run_case(case,binary,native,timeout,work):
 p=P(case['path']);raw=p.read_bytes()
 if hashlib.sha256(raw).hexdigest()!=case['source_sha256']:raise ValueError('source changed: '+str(p))
 with tempfile.TemporaryDirectory(dir=work) as temp:
  wd=P(temp);wd.chmod(0o777)
  write(wd/'shell_driver.cjs',(HERE/'shell_driver.cjs').read_text())
  body=wd/'original.js';body.write_bytes((b'"use strict";\n' if case.get('strict_prefix') else b'')+raw);body.chmod(0o644)
  headers=[]
  for i,n in enumerate(case.get('headers',[])):
   src=HERE/'assert_eq.js' if n=='@assertEq' else P(n)
   headers.append(write(wd/f'header-{i}.js',src.read_text()))
  # Alias actual upstream assertion closures, without wrapping or replacing
  # them. The revision-2 native audit captures these identities from assert.
  # Do not introduce alias names if the original test refers to them.
  alias=None
  if case['kind']=='mjsunit' and not re.search(r'\b(?:assert|compareArray)\b',body.read_text()):
   names=['assertSame','assertEquals','assertTrue','assertFalse','assertThrows','assertArrayEquals','assertNotSame','assertNotEquals','assertNull','assertNotNull','assertInstanceof','assertDoesNotThrow']
   used=[n for n in names if re.search(r'\b'+n+r'\s*\(',body.read_text())]
   if used:
    fields=['sameValue','notSameValue','throws','compareArray']
    alias=write(wd/'assertion-identities.js','var assert = {'+','.join(k+':'+v for k,v in zip(fields,used[:4]))+'};\n'+('var compareArray = '+used[4]+';\n' if len(used)>4 else ''))
    headers.append(alias)
  posts=[write(wd/f'post-{i}.js',P(n).read_text()) for i,n in enumerate(case.get('posts',[]))]
  marker='JX_REGRESSION_END_'+secrets.token_hex(16)
  end=write(wd/'completion.js',f';(typeof print === "function" ? print : console.log)({json.dumps(marker)});\n')
  references=[]
  for name,family,engine,kind in ENGINE_SPECS:
   if not engine.is_file():references.append(dict(engine=name,family=family,verdict=dict(status='unverified',reason='engine_missing')));continue
   cmd=command(engine,kind,headers,body,posts+[end],wd,case.get('strict',False))
   if cmd is None:references.append(dict(engine=name,family=family,verdict=dict(status='unverified',reason='strict_script_boundary_not_preserved')));continue
   r=proc(cmd,wd,timeout);references.append(dict(engine=name,family=family,verdict=classify_shell(r,case,marker),process=r))
  oracle,families=consensus(references)
  # The native audit independently evaluates the exact test source plus its
  # original post script where needed. Headers retain separate Script goals.
  native_body=body if not posts else write(wd/'native-body.js',body.read_text()+'\n;\n'+'\n;\n'.join(x.read_text() for x in posts))
  evidence=wd/'native-evidence.json'
  nr=proc([native,'--source',native_body,'--evidence',evidence,*[x for f in headers for x in ('--include',f)]],wd,timeout)
  ev=None
  if clean(nr) and evidence.is_file():
   try:ev=jread(evidence);st,reason=native_verdict(ev)
   except (ValueError,TypeError,KeyError):st,reason='unverified','invalid_native_evidence'
  else:st,reason='unverified',fail_reason(nr) if not clean(nr) else 'missing_native_evidence'
  output=nr['stdout'].splitlines()
  if st=='observed_pass' and not expected_ok(case,output):st,reason='fail','expected_output_mismatch'
  if st=='observed_pass':
   if oracle is None:st,reason='unverified','independent_oracle_unavailable'
   elif output!=oracle:st,reason='fail','differential_output_mismatch'
   elif not (ev['assertions_entered'] or case.get('checks') or case.get('expected') or case.get('exact_output') is not None):
    st,reason='observed_pass','corroborated_completion_assertion_count_unavailable'
   else:st,reason='corroborated_pass','native_evidence_and_independent_output'
  elif st=='fail' and oracle is None:st,reason='unverified','native_failure_without_portable_oracle'
  ref=dict(status=st,reason=reason,evidence=ev,process=nr)
  tiers={}
  # A combined script changes declaration instantiation relative to separate
  # Script Records. Require fresh independent execution of the exact combined
  # input before attempting the CLI tiers. Never force a strict test's helper
  # scripts into a different strictness context.
  tier_oracle=[];tier_source_sha256=None
  if (case.get('strict') and headers) or oracle is None or ref['status'] not in ('observed_pass','corroborated_pass'):
   for tier in ('vm','compiled'):tiers[tier]=dict(status='unverified',reason='script_boundary_or_oracle_requirement')
  else:
   sentinel=190734863
   printing=bool(case.get('printing') or oracle)
   tail=f'\n;print({sentinel});\n' if printing else f'\n;{sentinel};\n'
   parts=headers+[body]+posts
   candidate=write(wd/'tier.js','\n;\n'.join(f.read_text() for f in parts)+tail)
   tier_source_sha256=sha(candidate)
   expected=oracle+[str(sentinel)]
   # Use independent V8, JSC, SM, QJS families as available. Only count
   # actual successful matching outputs, never multiple aliases as independence.
   for name,family,engine,kind in ENGINE_SPECS:
    if name not in ('d8','jsc','sm','quickjs'):continue
    if not any(x['engine']==name and x['verdict']['status']=='observed_pass' for x in references):continue
    tailcheck=write(wd/'tier-tail.js',f';print({sentinel});\n') if not printing else None
    files=[candidate]+([tailcheck] if tailcheck else [])
    cmd=[engine,*files] if kind=='files' else [engine,*[v for f in files for v in ('-f',f)]] if kind=='sm' else [engine,'--script',*[v for f in files[:-1] for v in ('-I',f)],files[-1]]
    tr=proc(cmd,wd,timeout)
    tier_oracle.append(dict(engine=name,family=family,matches=clean(tr) and tr['stdout'].splitlines()==expected,process=tr))
   if len({x['family'] for x in tier_oracle if x['matches']})<2 or any(not x['matches'] for x in tier_oracle):
    for tier in ('vm','compiled'):tiers[tier]=dict(status='unverified',reason='combined_source_not_independently_validated')
   else:
    for tier in ('vm','compiled'):
     r=proc([binary,candidate],wd,timeout,{'JX_TRACE_TIER':'1',**({'JX_FORCE_VM':'1'} if tier=='vm' else {})})
     tiers[tier]=compare_tier(r,tier,expected)|dict(process=r)
  return dict(suite=case['suite'],file=case['file'],scenario=case.get('scenario','script'),source_sha256=case['source_sha256'],contract=case['kind'],helper_sha256={str(n):sha(f) for n,f in zip(case.get('headers',[]),headers)},post_sha256={str(n):sha(f) for n,f in zip(case.get('posts',[]),posts)},assertion_alias_sha256=sha(alias) if alias else None,expected_sha256=sha(P(case['expected'])) if case.get('expected') else None,reference_families=families,oracle=oracle,completion_marker=marker,tier_source_sha256=tier_source_sha256,tier_oracle=tier_oracle,engines=references,jx_reference=ref,jx_vm=tiers['vm'],jx_compiled=tiers['compiled'])
def controls(work,binary,native,timeout):
 cases=[
  ('positive','function f(x){return x+1;} if(f(41)!==42) throw Error("bad");',True),
  ('wrong-value','if (1+1!==3) throw Error("bad");',False),
  ('printed-pass-then-error','print("PASS"); throw Error("bad");',False),
  ('early-exit','quit(0);',False),
  ('missing-async','Promise.resolve().then(function(){throw Error("late");});',False),
  ('compiled-numeric','var x=3; for(var i=0;i<10;i++) x+=i;',True),
  ('unicode-invariant','if ("\\uD800".charCodeAt(0)!==55296) throw Error("surrogate");',True)]
 # Controls involving async/quit are rejected by the portable admission
 # contract; the shell verifier is separately checked with synthetic records.
 results=[]
 for name,source,expected in cases:
  p=write(work/(name+'.js'),source)
  if name in ('early-exit','missing-async'):
   assert a.HOST.search(source) or a.ASYNC.search(source)
   results.append(dict(name=name,status='correctly_deferred'));continue
  c=dict(suite='controls',file=p.name,path=str(p),kind='control',source_sha256=sha(p),printing='print(' in source,strict=False,exact_output=[] if name!='printed-pass-then-error' else ['PASS'])
  r=run_case(c,binary,native,timeout,work)
  if not expected:
   assert r['jx_reference']['status'] not in ('observed_pass','corroborated_pass'),r
   assert all(x['verdict']['status']!='observed_pass' for x in r['engines']),r
  if name=='positive':
   assert r['jx_reference']['status']=='corroborated_pass' and r['oracle']==[],r
  results.append(dict(name=name,result=r))
 assert classify_shell(dict(code=0,timeout=False,output_limited=False,stdout='PASS\n',stderr=''),{},'MARK')['status']=='unverified'
 assert classify_shell(dict(code=0,timeout=False,output_limited=False,stdout='MARK\nMARK\n',stderr=''),{},'MARK')['status']=='unverified'
 assert compare_tier(dict(code=0,timeout=False,output_limited=False,stdout='42\n',stderr='JX-TIER: interpreter\n'),'compiled',['42'])['status']=='unverified'
 assert compare_tier(dict(code=0,timeout=False,output_limited=False,stdout='1\n',stderr='JX-TIER: compiled\n'),'compiled',['42'])['status']=='fail'
 return results
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=P,required=True);ap.add_argument('--binary',type=P,default=FROZEN/'jx');ap.add_argument('--native',type=P,default=FROZEN/'jx-test262');ap.add_argument('--suite',action='append',choices=list(a.SPECS));ap.add_argument('--limit-per-suite',type=int,default=0);ap.add_argument('--workers',type=int,default=4);ap.add_argument('--timeout',type=float,default=10);ap.add_argument('--controls-only',action='store_true');ap.add_argument('--inventory-only',action='store_true');arg=ap.parse_args()
 assert 1<=arg.workers<=8 and 1<=arg.timeout<=120
 if not arg.inventory_only and not sandbox_available():raise RuntimeError('network-isolated unprivileged runner unavailable; refusing to execute')
 out=arg.out.resolve();out.mkdir(parents=True,exist_ok=False);work=out/'work';work.mkdir();work.chmod(0o755)
 binary=arg.binary.resolve();native=arg.native.resolve()
 pins={str(p):sha(p) for p in [binary,native,HERE/'adapters.py',HERE/'runner.py',HERE/'assert_eq.js',HERE/'shell_driver.cjs']+[p for _,_,p,_ in ENGINE_SPECS if p.is_file()]}
 # Hash actual engine payloads, not just launch wrappers.
 payloads=B/'engine-home/.jsvu/engines'
 for d in payloads.iterdir():
  for p in d.rglob('*'):
   if p.is_file() and not p.is_symlink():pins[str(p)]=sha(p)
 (out/'pins.json').write_text(json.dumps(pins,indent=2))
 if not arg.inventory_only:
  c=controls(work,binary,native,arg.timeout);(out/'controls.json').write_text(json.dumps(c,indent=2));print('CONTROL GATE PASSED',len(c),flush=True)
 if arg.controls_only:return
 inv=collections.defaultdict(collections.Counter);selected=[];sizes=collections.Counter();deferred=collections.defaultdict(collections.Counter)
 with (out/'manifest.jsonl').open('x',buffering=1) as f:
  for r in a.inventory(set(arg.suite) if arg.suite else None):
   inv[r['suite']][r['status']]+=1
   if r['status']=='eligible' and (not arg.limit_per_suite or sizes[r['suite']]<arg.limit_per_suite):selected.append(r);sizes[r['suite']]+=1;r=r|dict(selected=True)
   else:r=r|dict(selected=False);deferred[r['suite']][r['reason'] if r['status']=='deferred' else 'sampling_limit']+=1
   f.write(json.dumps(r)+'\n')
 counts=collections.defaultdict(collections.Counter);by_suite=collections.defaultdict(collections.Counter);seen=set()
 def report(done=False):
  x=dict(expected=len(selected),completed=len(seen),complete=done,inventory={k:dict(v) for k,v in inv.items()},deferred={k:dict(v) for k,v in deferred.items()},selected=dict(sizes),engine_results={k:dict(v) for k,v in counts.items()},suite_results={k:dict(v) for k,v in by_suite.items()},tier_policy='VM/compiled observed only with actual matching CLI trace; no fallback credit')
  p=out/'summary.tmp';p.write_text(json.dumps(x,indent=2));p.replace(out/'summary.json')
  print('progress',len(seen),'/',len(selected),dict(counts['jx_reference']),flush=True)
 report()
 if arg.inventory_only:
  (out/'inventory-only.json').write_text(json.dumps(dict(inventory_complete=True,selected=len(selected),all_files=sum(sum(v.values()) for v in inv.values()),executed=0),indent=2));return
 with (out/'results.jsonl').open('x',buffering=1) as f,cf.ThreadPoolExecutor(max_workers=arg.workers) as pool:
  it=iter(selected);active={}
  def submit():
   r=next(it,None)
   if r is not None:active[pool.submit(run_case,r,binary,native,arg.timeout,work)]=r
  for _ in range(arg.workers):submit()
  last=time.monotonic()
  while active:
   done,_=cf.wait(active,timeout=5,return_when=cf.FIRST_COMPLETED)
   for future in done:
    r=active.pop(future);result=future.result();k=result['suite'],result['file'],result['scenario'];assert k not in seen;seen.add(k)
    for tier in ('jx_reference','jx_vm','jx_compiled'):counts[tier][result[tier]['status']]+=1;by_suite[k[0]][tier+':'+result[tier]['status']]+=1
    for e in result['engines']:counts[e['engine']][e['verdict']['status']]+=1
    f.write(json.dumps(result)+'\n');submit()
   if time.monotonic()-last>5:report();last=time.monotonic()
  f.flush();os.fsync(f.fileno())
 assert len(seen)==len(selected)
 for p,h in pins.items():assert sha(P(p))==h,'pinned input changed: '+p
 report(True)
if __name__=='__main__':main()
