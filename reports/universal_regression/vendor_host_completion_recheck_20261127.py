"""Opt-in d8 and SM host completion verification; original cases and native oracles.
Never credit a missing-feature exception as successful negative-test validation."""
import pathlib,sys,json,collections,concurrent.futures as cf,tempfile,re
P=pathlib.Path;U=P('/mnt/temp/jx-universal-matrix-20261126');S=U/'revision7-snapshot';sys.path[:0]=[str(S),str(S/'revision2')]
import runner as r,sandbox,vendor
D=P(sys.argv[1]);B=P(sys.argv[2]);W=D/'work';W.mkdir();pin=r.sha(B);assert sandbox.available()
sm=sandbox.EXT/'spidermonkey/js/src';v8=sandbox.EXT/'v8';SM=vendor.S/'sm';V8=vendor.S/'v8'
C=D/'control-suite';C.mkdir();(C/'jit-test/lib').mkdir(parents=True);(C/'tests/non262').mkdir(parents=True);(C/'tests/non262/shell.js').write_text('')
(C/'test/mjsunit').mkdir(parents=True);(C/'test/mjsunit/a.js').write_text('var x=1; 99;');(C/'test/mjsunit/b.js').write_text('x+=41; 88;')
(C/'jit-test/payload.bin').write_bytes(bytes([0,255,128,42]))
(C/'outside.js').write_text('throw Error("outside permitted roots executed")')
def jx(p,w,flag,base,headers=(),module=False):
 e=w/'ev.json';q=sandbox.proc([B,'--source',p,'--evidence',e,flag,base,*[v for f in headers for v in ('--include',f)],*(['--module'] if module else [])],w,25)
 ev=None
 if r.clean(q) and e.is_file():
  try:ev=json.loads(e.read_text())
  except ValueError:pass
 st,why=r.native_verdict(ev);return q,ev,st,why
controls=[]
specs=[
 ('d8_multi','d8','var calls=0; var z=d8.file.execute({toString(){calls++;return "test/mjsunit/a.js";}},"test/mjsunit/b.js");if(z!==undefined||x!==42||calls!==1||d8.file.execute()!==undefined)throw Error("bad");print(x,z,calls,d8.file.execute.length);','observed_pass',True),
 ('d8_negative','d8','d8.file.execute("test/mjsunit/a.js","test/mjsunit/b.js");if(x!==43)throw Error("bad");','fail',False),
 ('d8_escape','d8','var denied=false;try{d8.file.execute("outside.js")}catch(e){denied=true}if(!denied)throw Error("escape");print("denied");','observed_pass',False),
 ('binary','sm','var b=readRelativeToScript("payload.bin","binary");if(!(b instanceof Uint8Array)||b.length!==4||b[1]!==255||b[2]!==128)throw Error("bad bytes");b[0]=9;print(b[0],b[1],b[2],b[3],b.buffer.byteLength);','observed_pass',True),
 ('detach','sm','var b=new ArrayBuffer(8);var a=new Uint8Array(b);a[0]=42;print(a[0]);print(detachArrayBuffer(b),b.byteLength,a.length,a[0]);','observed_pass',True),
 ('eval','sm','var x=1;var result=evaluate("var y=40; let z=1; x+y+z;");print(result,evaluate("y+z"),evaluate("y+z",{noScriptRval:true}),evaluate("x",{global:this}),evaluate.length);','observed_pass',True),
 ('eval_throw','sm','var b=false;try{evaluate("throw new TypeError()")}catch(e){b=e instanceof TypeError;}if(!b)throw Error("bad exception");print("ok");','observed_pass',True),
 ('eval_unsupported','sm','try{evaluate("42",{global:{}})}catch(e){}','unverified',False),
 ('eval_invalid','sm','evaluate(1);','fail',False),
 ('binary_escape','sm','var denied=false;try{readRelativeToScript("../outside.js","binary")}catch(e){denied=true}if(!denied)throw Error("escape");print("denied");','observed_pass',False)]
for name,kind,source,want,compare in specs:
 p=C/('test/mjsunit' if kind=='d8' else 'jit-test')/(name+'.js');p.write_text(source)
 with tempfile.TemporaryDirectory(dir=W) as td:
  w=P(td);w.chmod(0o777)
  if kind=='d8':(w/'test').symlink_to(C/'test',target_is_directory=True)
  q,ev,st,why=jx(p,w,'--d8-shell-root' if kind=='d8' else '--sm-shell-root',C)
  n=sandbox.proc([V8 if kind=='d8' else SM,p],w,10) if compare else None
  controls.append(dict(name=name,status=st,reason=why,process=q,evidence=ev,reference=n))
  (D/'controls.json').write_text(json.dumps(controls,indent=2))
  assert st==want,(name,st,ev,q)
  if compare:assert r.clean(n) and q['stdout']==n['stdout'],(name,q,n)
print('Ten controls passed, including five independent native comparisons',flush=True)
m={(x['suite'],x['file']):x for x in map(json.loads,(U/'v6-all-corpus/manifest.jsonl').open())}
v={x['file']:x for x in map(json.loads,(U/'v2-native-vendor/results.jsonl').open())}
plans={x['file']:x for x in map(json.loads,(U/'v2-native-vendor/manifest.jsonl').open())}
base=list(map(json.loads,open('/mnt/temp/jx-full-external-runtime-v2-20261126/results.jsonl')))
cases=[]
for x in base:
 if x['suite'] not in ('sm-jit','sm-jstests') or x['status'] not in ('unsupported','unverified','fail'):continue
 c=m[x['suite'],x['file']];p=P(c['path']);t=p.read_text(errors='replace')
 if 'evaluate' in x['host_dependencies'] or 'detachArrayBuffer' in t or re.search(r'\b(?:read|snarf|readRelativeToScript)\s*\([^\n]*["\x27]binary["\x27]',t):
  cases.append((x,c,t))
append=re.search(r'var appendToActual = function\(s\) \{\s*actual \+= s \+ \x27,\x27;\s*\}',(sm/'jit-test/lib/prologue.js').read_text()).group(0)
legacy={x['file']:x for x in map(json.loads,open('/mnt/temp/jx-sm-jstests-native-oracle-20261126/results.jsonl'))}
gc="    gcparam('parallelMarkingThresholdMB', 0);"
def run(item):
 x,c,t=item;p=P(c['path']);assert r.sha(p)==c['source_sha256']==x['source_sha256']
 a=c['ast'];pl=plans.get(str(p),{});o=v.get(str(p));z=dict(suite=x['suite'],file=x['file'],source_sha256=c['source_sha256'],before=x['status'],status='unverified',reason='unclassified',original_jit_certification=False)
 with tempfile.TemporaryDirectory(dir=W) as td:
  w=P(td);w.chmod(0o777);hs=[];native_out=None;special=False
  if x['suite']=='sm-jit':
   hs=[r.write(w/'assert.js',(S/'assert_eq.js').read_text()),r.write(w/'append.js',append+'\n')]
   for f in pl.get('dependencies',[]):
    f=P(f)
    if f.name!='prologue.js':hs.append(f)
   if o and o.get('results') and all(y['status']=='native_observed_pass' for y in o['results']):
    outs={y['process']['stdout'] for y in o['results']}
    if len(outs)==1:native_out=next(iter(outs))
   special=bool(pl.get('flags') or pl.get('expected_error') or pl.get('expected_exit') or pl.get('skip_condition') or any(y.get('flags') or y.get('skip_condition') for y in pl.get('variants',[])))
  else:
   l=legacy.get(x['file'],{});ref=l.get('reference');md=l.get('metadata',{})
   if l.get('native_result')=='PASS' and ref and ref['code']==0 and not md.get('options') and not md.get('error') and not md.get('async_test'):native_out=ref['stdout']
   root=sm/'tests'
   for parent in reversed(p.parents):
    f=parent/'shell.js'
    if parent.is_relative_to(root) and f.is_file():
     txt=f.read_text()
     if f==root/'shell.js':txt=txt.replace(gc,'    // GC tuning unavailable in the reference tier.')
     hs.append(r.write(w/f'{len(hs)}-shell.js',txt))
  q,ev,st,why=jx(p,w,'--sm-shell-root',sm,hs,c['parse_goal']=='module' or bool(pl.get('module')))
  z.update(process=q,evidence=ev)
  supported={'evaluate','detachArrayBuffer','read','snarf','readRelativeToScript','load','loadRelativeToScript','drainJobQueue','libdir','scriptdir','platform','assertDeepEq','assertEqArray','reportCompare','reportMatch','printStatus','printBugNumber','inSection'}
  other=set(a.get('hosts',[]))-supported
  # Transitive feature and vendor-private stress contracts do not become
  # satisfied when an untyped assertion catches a missing-feature exception.
  if other or re.search(r'\b(?:WebAssembly|wasmEvalText|wasmTextToBinary|newGlobal|gczeal|oomTest|Debugger|gc|setJitCompilerOption|inIon|bailout)\b',t):
   z.update(status='unsupported',reason='remaining_vendor_contract',other_hosts=sorted(other));return z
  if (ev or {}).get('unsupported_host_calls'):z.update(status='unsupported',reason='unsupported_host_option_invoked');return z
  if q['timeout'] or native_out is None or special or a.get('async') or a.get('nondeterministic'):
   z['reason']='native_contract_or_budget_unresolved';return z
  if st=='fail':z.update(status='fail',reason='runtime_failure_against_native_pass');return z
  if st!='observed_pass':z['reason']=why;return z
  if q['stdout']!=native_out:z.update(status='fail',reason='reference_output_mismatch');return z
  if ev['assertions_entered']>0 or (x['suite']=='sm-jstests' and ' PASSED!' in native_out and ' FAILED!' not in native_out):
   z.update(status='pass',reason='actual_assertions_and_native_output_match')
  else:z.update(status='observed_pass',reason='native_completion_only')
  return z
counts=collections.Counter();trans=collections.Counter();reasons=collections.Counter()
def report(done=False):
 p=D/'summary.tmp';p.write_text(json.dumps(dict(expected=len(cases),completed=sum(counts.values()),complete=done,counts=dict(counts),transitions=dict(trans),reasons=dict(reasons),binary_sha256=pin),indent=2));p.replace(D/'summary.json')
report()
with (D/'results.jsonl').open('x',buffering=1) as f,cf.ThreadPoolExecutor(max_workers=3) as pool:
 for z in pool.map(run,cases):
  counts[z['status']]+=1;trans[z['before']+'->'+z['status']]+=1;reasons[z['reason']]+=1;f.write(json.dumps(z)+'\n')
  if sum(counts.values())%10==0:report()
assert r.sha(B)==pin
report(True)
