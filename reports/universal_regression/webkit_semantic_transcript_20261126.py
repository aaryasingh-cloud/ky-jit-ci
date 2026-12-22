"""WebKit semantic and exact transcript results are distinct.
Re-run original tests with their actual harness and independent d8 reference.
Only normalize the diagnostic suffix of a successful shouldThrow line.
"""
import pathlib,sys,json,collections,concurrent.futures as cf,tempfile,re
P=pathlib.Path;U=P('/mnt/temp/jx-universal-matrix-20261126');S=U/'revision7-snapshot';sys.path[:0]=[str(S),str(S/'revision2')]
import runner as r,sandbox
D=P(sys.argv[1]);D.mkdir();W=D/'work';W.mkdir();B=P(sys.argv[2]);pin=r.sha(B)
root=sandbox.EXT/'v8/test/webkit';V8=sandbox.BENCH/'engine-home/.jsvu/bin/v8'
H=U/'revision5-hermes-snapshot/revision3/webkit-print.js';pre=root/'resources/standalone-pre.js';post=root/'resources/standalone-post.js'
assert sandbox.available()
m={(x['suite'],x['file']):x for x in map(json.loads,(U/'v6-all-corpus/manifest.jsonl').open())}
old=[]
for l in open('/mnt/temp/jx-full-external-runtime-v2-20261126/results.jsonl'):
 try:x=json.loads(l)
 except ValueError:continue
 if x['reason']=='original_webkit_output_mismatch':old.append(x)
def signature(text,expected=False):
 lines=text.splitlines() if isinstance(text,str) else text
 lines=[x for x in lines if not expected or not x.startswith('#')]
 while lines and not lines[0].strip():lines.pop(0)
 while lines and not lines[-1].strip():lines.pop()
 out=[];last=False
 for l in lines:
  # V8's circular JSON diagnostic has these specific continuation lines.
  # Do not ignore arbitrary lines, values, exception type or assertion expression.
  if last and re.match(r"^    (?:--> starting at object with constructor |\\|     property |--- (?:property |index ))",l):continue
  mt=re.match(r'^(PASS .* threw exception )((?:Type|Range|Reference|Syntax|URI|Eval)?Error): .+$',l)
  last=mt is not None
  out.append(mt.group(1)+mt.group(2)+': <diagnostic>' if mt else l)
 return out
def completed(lines):
 return bool(lines and lines[-1]=='TEST COMPLETE' and lines.count('TEST COMPLETE')==1 and any(x.startswith('PASS ') for x in lines) and not any(x.startswith('FAIL') for x in lines))
# Controls: wrong value/exception/missing assertion remain failures.
a=['PASS x is 1','PASS y threw exception TypeError: a.','TEST COMPLETE']
assert signature(a)==signature(['PASS x is 1','PASS y threw exception TypeError: b.','TEST COMPLETE'])
assert signature(a)!=signature(['PASS x is 2','PASS y threw exception TypeError: b.','TEST COMPLETE'])
assert signature(a)!=signature(['PASS x is 1','PASS y threw exception RangeError: b.','TEST COMPLETE'])
assert signature(a)!=signature(['PASS y threw exception TypeError: b.','TEST COMPLETE'])
def run(x):
 c=m[x['suite'],x['file']];p=P(c['path']);assert r.sha(p)==c['source_sha256']==x['source_sha256'];exp=p.with_name(p.stem+'-expected.txt')
 with tempfile.TemporaryDirectory(dir=W) as td:
  w=P(td);w.chmod(0o777);h=r.write(w/'print.js',H.read_text());e=w/'evidence.json';body=r.write(w/'body.js',p.read_text()+'\n;\n'+post.read_text())
  q=sandbox.proc([B,'--source',body,'--include',h,'--include',pre,'--evidence',e],w,20)
  ev=None
  if r.clean(q) and e.is_file():
   try:ev=json.loads(e.read_text())
   except ValueError:pass
  ref=sandbox.proc([V8,pre,p,post],w,20)
  st,reason=r.native_verdict(ev)
  expected=signature(exp.read_text(),True);actual=signature(q['stdout']);oracle=signature(ref['stdout'])
  if st=='observed_pass':
   if not r.clean(ref) or not completed(oracle) or oracle!=expected:st,reason='unverified','native_reference_expected_contract_mismatch'
   elif not completed(actual):st,reason='fail','original_harness_assertion_failed'
   elif actual!=expected:st,reason='fail','semantic_transcript_mismatch'
   elif r.expected_ok({'expected':str(exp)},q['stdout'].splitlines()):st,reason='pass','exact_original_expected_output'
   else:st,reason='semantic_pass','same_original_assertions_and_exception_types'
  return dict(suite=c['suite'],file=c['file'],source_sha256=c['source_sha256'],expected_sha256=r.sha(exp),status=st,reason=reason,evidence=ev,process=q,reference=ref,exact_transcript=r.expected_ok({'expected':str(exp)},q['stdout'].splitlines()))
counts=collections.Counter();reasons=collections.Counter()
def report(done=False):
 p=D/'summary.tmp';p.write_text(json.dumps(dict(expected=len(old),completed=sum(counts.values()),complete=done,counts=dict(counts),reasons=dict(reasons),binary_sha256=pin),indent=2));p.replace(D/'summary.json')
report()
with (D/'results.jsonl').open('x',buffering=1) as f,cf.ThreadPoolExecutor(max_workers=2) as pool:
 for x in pool.map(run,old):
  counts[x['status']]+=1;reasons[x['reason']]+=1;f.write(json.dumps(x)+'\n')
  if sum(counts.values())%10==0:report()
assert r.sha(B)==pin
report(True)
