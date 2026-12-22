"""Original Hermes runtime contracts, not exact transcript comparison where upstream permits differences."""
import pathlib,json,sys,tempfile,collections,concurrent.futures as cf,re
P=pathlib.Path;U=P('/mnt/temp/jx-universal-matrix-20261126');S=U/'revision7-snapshot';sys.path[:0]=[str(S),str(S/'revision2')]
import runner as r,sandbox
D=P(sys.argv[1]);D.mkdir();W=D/'work';W.mkdir();B=P(sys.argv[2]);pin=r.sha(B)
H=U/'revision5-hermes-snapshot/revision3/webkit-print.js';F=P('/usr/bin/FileCheck-18')
assert sandbox.available()
m={x['path']:x for x in map(json.loads,(U/'v6-all-corpus/manifest.jsonl').open()) if x['suite'] in ('hermes','static-hermes')}
prior={}
for l in open('/mnt/temp/jx-full-external-runtime-20261126/results.jsonl'):
 try:x=json.loads(l);prior[x['suite'],x['file']]=x['status']
 except ValueError:pass
cases=[]
for v in map(json.loads,(U/'v2-native-vendor/results.jsonl').open()):
 c=m.get(v['file'])
 if not c or not v.get('all_declared_variants_executed') or not v.get('results') or not all(x['status']=='native_observed_pass' for x in v['results']):continue
 a=c['ast'];p=P(c['path']);t=p.read_text(errors='replace')
 if a.get('goal')!='script' or a.get('hosts') or a.get('async') or a.get('dynamic') or a.get('nondeterministic'):continue
 if not a.get('printing'):continue
 if re.search(r'\b(?:quit|exit)\s*\(',t):continue
 if not v.get('variants') or not all(x.get('check') for x in v['variants']):continue
 if any('-strict' in x.get('cmd',[])+x.get('compile',[]) for x in v['variants']) and not re.search(r'^\s*["\x27]use strict["\x27]',re.sub(r'^\s*(?:(?://[^\n]*\n|/\*[\s\S]*?\*/)\s*)*','',t)):continue
 cases.append((c,v))
# Validate checker with positive/negative controls. Never rewrite CHECK patterns.
with tempfile.TemporaryDirectory(dir=W) as td:
 w=P(td);w.chmod(0o777);f=r.write(w/'contract.js','// CHECK: value=42\n// CHECK-NEXT: TypeError {{.*}}\n')
 for txt,want in [('value=42\nTypeError a\n',True),('value=43\nTypeError a\n',False),('value=42\nRangeError a\n',False),('value=42\n',False)]:
  out=r.write(w/'actual.txt',txt)
  assert r.clean(sandbox.proc([F,'--match-full-lines',f,'--input-file='+str(out)],w,10))==want
def run(item):
 c,v=item;p=P(c['path']);assert r.sha(p)==c['source_sha256']==v['source_sha256']
 with tempfile.TemporaryDirectory(dir=W) as td:
  w=P(td);w.chmod(0o777);h=r.write(w/'print.js',H.read_text());e=w/'evidence.json'
  q=sandbox.proc([B,'--source',p,'--include',h,'--evidence',e],w,15);ev=None
  if r.clean(q) and e.is_file():
   try:ev=json.loads(e.read_text())
   except ValueError:pass
  st,why=r.native_verdict(ev);checks=[];refchecks=[]
  for variant,ref in zip(v['variants'],v['results']):
   def check(text,name):
    f=r.write(w/name,text)
    cmd=[('--input-file='+str(f)) if x=='--input-file=@OUTPUT@' else x for x in variant['check']]
    return sandbox.proc(cmd,w,10)
   refchecks.append(check(ref['process']['stdout'],'ref.txt'))
   checks.append(check(q['stdout'],'actual.txt'))
  if not all(r.clean(z) for z in refchecks):st,why='unverified','original_filecheck_not_reproduced'
  elif q['timeout']:st,why='unverified','resource_budget_timeout'
  elif st=='observed_pass':
   st,why=('pass','upstream_runtime_filecheck_all_variants') if all(r.clean(z) for z in checks) else ('fail','upstream_filecheck_mismatch')
  return dict(suite=c['suite'],file=c['file'],source_sha256=c['source_sha256'],previous=prior.get((c['suite'],c['file']),'not_yet_in_full_run'),status=st,reason=why,evidence=ev,process=q,filecheck=checks,refchecks=refchecks,bytecode_certification=False)
counts=collections.Counter();trans=collections.Counter()
def report(done=False):
 p=D/'summary.tmp';p.write_text(json.dumps(dict(expected=len(cases),completed=sum(counts.values()),complete=done,counts=dict(counts),transitions=dict(trans),binary_sha256=pin),indent=2));p.replace(D/'summary.json')
report()
with (D/'results.jsonl').open('x',buffering=1) as f,cf.ThreadPoolExecutor(max_workers=2) as pool:
 for x in pool.map(run,cases):
  counts[x['status']]+=1;trans[x['previous']+'->'+x['status']]+=1;f.write(json.dumps(x)+'\n')
  if sum(counts.values())%10==0:report()
assert r.sha(B)==pin
report(True)
