"""Recover exact standard exception contracts from upstream SpiderMonkey tests.
Never count a missing shell host, wrong error class/phase, or untyped diagnostic.
"""
import pathlib,sys,json,collections,re,tempfile
P=pathlib.Path;M=P('/mnt/temp');U=M/'jx-universal-matrix-20261126';S=U/'revision7-snapshot';sys.path[:0]=[str(S),str(S/'revision2')];import sandbox,runner as r,vendor
D=P(sys.argv[1]);B=P(sys.argv[2]);snap=P(sys.argv[3]);D.mkdir();W=D/'work';W.mkdir();pin=r.sha(B);assert sandbox.available()
original_prefix=sandbox.prefix
def bounded(wd,cmd,timeout):
 a=original_prefix(wd,cmd,timeout)
 if P(str(cmd[0])).name=='jx-test262':a.insert(a.index('/usr/bin/prlimit')+1,'--as=3221225472')
 return a
sandbox.prefix=bounded
src=sandbox.EXT/'spidermonkey/js/src';root=src/'jit-test'
m={(x['suite'],x['file']):x for x in map(json.loads,(U/'v6-all-corpus/manifest.jsonl').open())};v={x['file']:x for x in map(json.loads,(U/'v2-native-vendor/results.jsonl').open())};plans={x['file']:x for x in map(json.loads,(U/'v2-native-vendor/manifest.jsonl').open())};parser={(x['suite'],x['file']):x for x in map(json.loads,(U/'v7-reconciled-1795701851/ledger.jsonl').open())}
host={'console'};types={'SyntaxError','TypeError','ReferenceError','RangeError','Error','URIError','EvalError'}
blocked=re.compile(r'\b(?:newGlobal|createGlobalObject|createIsHTMLDDA|evalcx|evaluate|parseModule|registerModule|moduleLink|moduleEvaluate|Debugger|gc|gczeal|oomTest|oomAfterAllocations|oomAtAllocation|setJitCompilerOption|inIon|bailout|WebAssembly|wasmEvalText|wasmTextToBinary|load|loadRelativeToScript|read|readRelativeToScript|libdir|scriptdir|detachArrayBuffer|drainJobQueue|saveStack|getBuildConfiguration|newString|newRope|isLatin1|serialize|deserialize|getSelfHostedValue|setModuleResolveHook|assertEqArray|assertDeepEq|quit|exit|options|disassemble|offThreadCompileScript|helperThreadCount|isProxy|uneval|toSource)\b')
rows=[];reasons=collections.Counter()
for x in map(json.loads,(snap/'remaining-original-manifest.jsonl').open()):
 if x['suite']!='sm-jit' or x['reason']=='fixture_or_helper':continue
 k=x['suite'],x['file'];c=m[k];a=c['ast'];p=P(x['path']);plan=plans.get(str(p),{});o=v.get(str(p),{});e=plan.get('expected_error');g=parser[k];t=p.read_text(errors='replace')
 if e not in types:continue
 assert r.sha(p)==x['source_sha256']==g['source_sha256']
 phase='parse' if g['expected']=='rejected' else 'runtime'
 if g['classification'] not in ('valid_accepted','valid_rejected','standard_rejected_parser_rejected','standard_rejected_parser_accepted'):why='independent_grammar_disputed'
 elif phase=='parse' and e!='SyntaxError':why='nonstandard_parse_error_type'
 elif phase=='runtime' and a.get('goal') not in ('script','module'):why='runtime_parse_goal_unresolved'
 elif set(a.get('hosts',[]))-host or blocked.search(t) or any(a.get(k) for k in ('async','dynamic','nondeterministic')):why='host_or_environment_dependency'
 elif plan.get('skip_condition') or plan.get('expected_exit') or any(z.get('skip_condition') for z in plan.get('variants',[])):why='special_variant'
 elif any(P(f).name!='prologue.js' for f in plan.get('dependencies',[])):why='nontrivial_negative_dependency'
 elif any(f.startswith(('--setpref','--wasm','--no-wasm')) for z in plan.get('variants',[]) for f in z.get('flags',[])):why='language_feature_variant'
 elif not (o.get('results') and o.get('all_declared_variants_executed') and all(z['status']=='native_observed_pass' for z in o['results'])):why='native_oracle_missing'
 else:rows.append(dict(x,expected_error=e,expected_phase=phase,module=bool(plan.get('module') or c['parse_goal']=='module'),variant_count=len(o['results'])));continue
 reasons[why]+=1
(D/'manifest.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows));(D/'admission.json').write_text(json.dumps(dict(eligible=len(rows),remaining_reasons=dict(reasons),by_type=dict(collections.Counter(x['expected_error'] for x in rows))),indent=2));print((D/'admission.json').read_text(),flush=True)
error_line=re.compile(r'(?:^|\s)(SyntaxError|TypeError|ReferenceError|RangeError|Error|URIError|EvalError):\s*([^\r\n]*)')
def get_error(s):
 z=error_line.search(s);return (z[1],z[2]) if z else (None,None)
def refname(s):
 for pat in (r"\b([A-Za-z_$][\w$]*) is not defined",r"(?:lexical declaration|access) ['\x27\x22]?([A-Za-z_$][\w$]*)['\x27\x22]? before initialization",r"Cannot access ['\x27\x22]([A-Za-z_$][\w$]*)['\x27\x22]"):
  m=re.search(pat,s,re.I)
  if m:return m[1]
 return None
def run(x):
 p=P(x['path']);plan=plans[str(p)];want=x['expected_error'];z=dict(x,binary_sha256=pin,original_jit_certification=False)
 with tempfile.TemporaryDirectory(dir=W) as td:
  w=P(td);w.chmod(0o777);native=[]
  for var in plan['variants']:native.append(sandbox.proc([t.replace('@WORK@',str(w)) for t in var['cmd']],w,20))
  h=r.write(w/'assert_eq.js',(S/'assert_eq.js').read_text());e=w/'ev.json';q=sandbox.proc([B,'--source',p,'--evidence',e,'--include',h,*(['--module'] if x['module'] else [])],w,20);ev=json.loads(e.read_text()) if r.clean(q) and e.exists() else None;z.update(native=native,process=q,evidence=ev)
  errors=[get_error(n['stderr']) for n in native];z['reference_errors']=errors
  if not all(n['code']==3 and not n['timeout'] and not n['output_limited'] and t[0]==want for n,t in zip(native,errors)):reason='native_typed_error_not_reproduced'
  elif len({n['stdout'] for n in native})!=1:reason='native_variant_transcripts_differ'
  elif not ev or ev.get('outcome')!='error' or ev.get('unsupported_host_calls') or ev.get('unhandled_rejections') or ev.get('queued_jobs'):reason='jx_typed_error_unavailable'
  elif ev.get('error_type')!=want or ev.get('phase')!=x['expected_phase']:reason='wrong_error_type_or_phase'
  elif ev.get('error_evidence') not in ('error_object_shape','parser_result'):reason='unstructured_error_evidence'
  elif q['stdout']!=native[0]['stdout']:reason='pre_exception_transcript_mismatch'
  elif want=='ReferenceError':
   j=get_error(ev.get('diagnostic') or '')[1] or '';names=[refname(t[1]) for t in errors];jn=refname(j)
   reason='typed_negative_contract_match' if (jn is not None and all(n==jn for n in names)) or all(t[1]==j for t in errors) else 'reference_error_binding_mismatch'
  elif want=='Error' and not all(t[1]==get_error(ev.get('diagnostic') or '')[1] for t in errors):reason='generic_error_message_mismatch'
  else:reason='typed_negative_contract_match'
  return dict(z,verdict='PASS' if reason=='typed_negative_contract_match' else 'FAIL',reason=reason)
counts=collections.Counter();reasons=collections.Counter()
def report(done=False):
 t=D/'summary.tmp';t.write_text(json.dumps(dict(expected=len(rows),completed=sum(counts.values()),complete=done,counts=dict(counts),reasons=dict(reasons),binary_sha256=pin),indent=2));t.replace(D/'summary.json')
report()
with (D/'results.jsonl').open('x',buffering=1) as f:
 for x in rows:
  z=run(x);f.write(json.dumps(z)+'\n');counts[z['verdict']]+=1;reasons[z['reason']]+=1
  if sum(counts.values())%10==0:report();print(dict(counts),flush=True)
assert r.sha(B)==pin
report(True);print((D/'summary.json').read_text(),flush=True)
