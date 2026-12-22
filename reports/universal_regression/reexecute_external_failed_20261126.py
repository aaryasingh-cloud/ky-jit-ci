"""Reexecute every previously admitted external semantic case, with pinned oracle and helper contracts."""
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
keys_selected={k for k in cases if old[k]['jx_reference']['status']=='fail'}
assert len(keys_selected)==668
cases={k:cases[k] for k in keys_selected}
def execute(k):
 c=cases[k];o=old[k];p=P(c['path']);assert r.sha(p)==c['source_sha256']==o['source_sha256']
 with tempfile.TemporaryDirectory(dir=work) as td:
  w=P(td);w.chmod(0o777)
  b=w/'original.js';b.write_bytes((b'"use strict";\n' if c.get('strict_prefix') else b'')+p.read_bytes())
  hs=[]
  for i,n in enumerate(c.get('headers',[])):
   f=r.write(w/f'header-{i}.js',(S/'assert_eq.js' if n=='@assertEq' else P(n)).read_text());assert r.sha(f)==o['helper_sha256'][n];hs.append(f)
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
counts=collections.Counter();trans=collections.Counter();by=collections.defaultdict(collections.Counter);done=0
def summary(complete=False):
 p=D/'summary.tmp';p.write_text(json.dumps(dict(expected=len(cases),completed=done,complete=complete,binary_sha256=pin,counts=dict(counts),transitions=dict(trans),by_suite={k:dict(v) for k,v in by.items()}),indent=2));p.replace(D/'summary.json')
keys=sorted(cases,key=lambda k:({'fail':0,'unverified':1}.get(old[k]['jx_reference']['status'],2),k))
summary()
with (D/'results.jsonl').open('x',buffering=1) as f,cf.ThreadPoolExecutor(max_workers=2) as pool:
 for z in pool.map(execute,keys):
  done+=1;counts[z['status']]+=1;trans[z['previous']+'->'+z['status']]+=1;by[z['suite']][z['status']]+=1;f.write(json.dumps(z)+'\n')
  if done%25==0:summary()
assert r.sha(native)==pin
summary(True)
