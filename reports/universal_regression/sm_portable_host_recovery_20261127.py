"""Real SpiderMonkey shell dependency recovery; no dummy GC/OOM hosts."""
import pathlib,sys,json,collections,tempfile,re,hashlib
P=pathlib.Path;U=P('/mnt/temp/jx-universal-matrix-20261126');S=U/'revision7-snapshot';sys.path[:0]=[str(S),str(S/'revision2')];import sandbox,runner as r,vendor
D=P(sys.argv[1]);D.mkdir();W=D/'work';W.mkdir();B=P(sys.argv[2]);pin=r.sha(B);old=P('/mnt/temp/jx-executable-corpus-20261127');assert sandbox.available()
orig_prefix=sandbox.prefix
def bounded_prefix(wd,cmd,timeout):
 a=orig_prefix(wd,cmd,timeout)
 if P(str(cmd[0])).name=='jx-test262':a.insert(a.index('/usr/bin/prlimit')+1,'--as=3221225472')
 return a
sandbox.prefix=bounded_prefix
src=sandbox.EXT/'spidermonkey/js/src';root=src/'jit-test';m={(x['suite'],x['file']):x for x in map(json.loads,(U/'v6-all-corpus/manifest.jsonl').open())};v={x['file']:x for x in map(json.loads,(U/'v2-native-vendor/results.jsonl').open())};plans={x['file']:x for x in map(json.loads,(U/'v2-native-vendor/manifest.jsonl').open())};host={'libdir','scriptdir','platform','load','loadRelativeToScript','read','readRelativeToScript','snarf','drainJobQueue','evaluate','detachArrayBuffer','assertEqArray','assertDeepEq'}
rows=[];reasons=collections.Counter()
for x in map(json.loads,(old/'separated-corpus.jsonl').open()):
 if x['suite']!='sm-jit' or x['reason']=='fixture_or_helper':continue
 c=m[x['suite'],x['file']];a=c['ast'];o=v.get(x['path'],{});plan=plans.get(x['path'],{});p=P(x['path']);assert r.sha(p)==x['source_sha256']
 if set(a.get('hosts',[]))-host or a.get('nondeterministic') or a.get('dynamic'):reason='remaining_host_or_dynamic_contract'
 elif a.get('async') and 'drainJobQueue' not in a.get('hosts',[]):reason='async_completion_not_explicit'
 elif not (o.get('results') and o.get('all_declared_variants_executed') and all(t['status']=='native_observed_pass' and r.clean(t['process']) for t in o['results'])):reason='original_vendor_oracle_not_ready'
 elif plan.get('skip_condition') or plan.get('expected_exit') or plan.get('expected_error') or any(t.get('skip_condition') for t in plan.get('variants',[])):reason='specialized_original_contract'
 elif len({t['process']['stdout'] for t in o['results']})!=1:reason='native_variant_output_disagreement'
 elif not (a.get('asserts') or a.get('throwing') or any(t['process']['stdout'] for t in o['results'])):reason='no_observable_assertion_or_output'
 elif any(not P(n).is_file() or r.sha(P(n))!=o['dependency_sha256'].get(n) for n in plan.get('dependencies',[])):reason='dependency_not_pinned'
 else:rows.append(dict(x,hosts=a.get('hosts',[]),module=bool(plan.get('module') or c['parse_goal']=='module'),variants=len(o['results'])));continue
 reasons[reason]+=1
(D/'manifest.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows));(D/'admission.json').write_text(json.dumps(dict(eligible=len(rows),remaining_reasons=dict(reasons)),indent=2));print('Eligible:',len(rows),flush=True)
append=re.search(r"var appendToActual = function\(s\) \{\s*actual \+= s \+ ',';\s*\}",(root/'lib/prologue.js').read_text()).group(0)
# Pin the real shared library and harness tree before and after this campaign.
def treepin():
 h=hashlib.sha256()
 for top in (root/'lib',src/'tests/non262'):
  for p in sorted(top.rglob('*')):
   if p.is_file() and not p.is_symlink():h.update(str(p.relative_to(src)).encode()+b'\0'+bytes.fromhex(r.sha(p)))
 return h.hexdigest()
tree=treepin();(D/'helper-tree.sha256').write_text(tree+'\n')
def jx(p,w,headers,mod=False):
 e=w/'ev.json';e.unlink(missing_ok=True);q=sandbox.proc([B,'--source',p,'--evidence',e,'--sm-shell-root',src,*[z for f in headers for z in ('--include',f)],*(['--module'] if mod else [])],w,20);ev=json.loads(e.read_text()) if e.exists() and r.clean(q) else None;return q,ev
for x in rows:
 pass
# Use native original upstream variants again, and verify their output has
# not changed since the independent ledger was recorded.
def run(x):
 p=P(x['path']);o=v[x['path']];plan=plans[x['path']];z=dict(x,binary_sha256=pin,original_jit_certification=False,helper_tree_sha256=tree)
 with tempfile.TemporaryDirectory(dir=W) as td:
  w=P(td);w.chmod(0o777);hs=[r.write(w/'assert.js',(S/'assert_eq.js').read_text()),r.write(w/'append.js',append+'\n')]+[P(n) for n in plan.get('dependencies',[]) if P(n).name!='prologue.js'];native=[]
  for variant in plan['variants']:
   cmd=[t.replace('@WORK@',str(w)) for t in variant['cmd']];native.append(sandbox.proc(cmd,w,20))
  q,e=jx(p,w,hs,x['module']);z.update(native=native,process=q,evidence=e);outs={t['stdout'] for t in native};original=o['results'][0]['process']['stdout']
  if not all(r.clean(t) for t in native) or outs!={original}:reason='original_native_contract_not_reproduced'
  elif r.native_verdict(e)[0]!='observed_pass' or not r.clean(q):reason='jx_runtime_or_resource_failure'
  elif q['stdout']!=original:reason='native_reference_output_mismatch'
  elif e['assertions_entered']==0 and not original:reason='no_counted_assertion_or_transcript'
  else:reason='executed_assertions_or_independent_transcript_match'
  return dict(z,verdict='PASS' if reason=='executed_assertions_or_independent_transcript_match' else 'FAIL',reason=reason)
counts=collections.Counter();reasons=collections.Counter()
with (D/'results.jsonl').open('x',buffering=1) as f:
 for x in rows:
  z=run(x);f.write(json.dumps(z)+'\n');counts[z['verdict']]+=1;reasons[z['reason']]+=1
  if sum(counts.values())%10==0:print(dict(counts),dict(reasons),flush=True)
assert r.sha(B)==pin and treepin()==tree
(D/'summary.json').write_text(json.dumps(dict(expected=len(rows),executed=sum(counts.values()),counts=dict(counts),reasons=dict(reasons),binary_sha256=pin),indent=2));print((D/'summary.json').read_text(),flush=True)
