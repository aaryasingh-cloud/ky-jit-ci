#!/usr/bin/env python3
"""Measure host-only differences on identical candidate and scenario IDs."""
import json,pathlib as P,subprocess as S,os,re,shlex,argparse
from full_bounded import digest,atomic
ap=argparse.ArgumentParser();ap.add_argument('--comparison',type=P.Path,required=True);ap.add_argument('--out',type=P.Path,required=True);a=ap.parse_args()
root=P.Path('/home/azureuser/dataset/test262').resolve()
old=P.Path('/tmp/jx-test262-official').resolve();new=P.Path('/tmp/jx-test262-native-module-host').resolve()
m=json.loads((a.comparison/'manifest.json').read_text())
s=json.loads((a.comparison/'summary.json').read_text());assert s['complete']
binary=P.Path(m['candidate']);assert digest(binary)==m['candidate_sha256']
assert digest(old/'node_modules/eshost/lib/agents/jx.js')==m['candidate_adapter_sha256']
def rows(p,h):
 for r in json.loads(p.read_text()):
  k=((h/r['file']).resolve().relative_to(root).as_posix(),r['scenario'])
  stderr=r.get('rawResult',{}).get('stderr','') or ''
  yield k,bool(r['result']['pass'] and not re.search(r'JX terminated by|Received unexpected signal|memory allocation of .* failed|out of memory|Cannot allocate memory|JX exited with code',stderr,re.I))
prefixes=('test/language/module-code/','test/language/expressions/dynamic-import/','test/language/import/','test/language/expressions/import.meta/')
before={}
for p in a.comparison.glob('[0-9]*.json'):
 for k,v in rows(p,old):
  if k[0].startswith(prefixes):assert k not in before;before[k]=v
assert before
a.out.mkdir(parents=True,exist_ok=True)
manifest=dict(binary=str(binary),binary_sha256=digest(binary),old_adapter=digest(old/'node_modules/eshost/lib/agents/jx.js'),new_adapter=digest(new/'node_modules/eshost/lib/agents/jx.js'),new_dependencies=digest(new/'node_modules/eshost/lib/dependencies.js'),files=sorted({k[0] for k in before}))
atomic(a.out/'manifest.json',manifest)
w=a.out/'jx-limited';w.write_text('#!/bin/sh\nulimit -c 0\nulimit -v 3000000\nexec '+shlex.quote(str(binary))+' "$@"\n');w.chmod(0o755)
after={}
files=manifest['files']
for i in range(0,len(files),200):
 part=files[i:i+200];partset=set(part)
 p=a.out/f'{i:05}.json';tmp=p.with_suffix('.partial')
 cmd=[str(new/'node_modules/.bin/test262-harness'),'--host-type','jx','--host-path',str(w),'--test262-dir',str(root),'--includes-dir',str(root/'harness'),'--threads','2','--timeout','10000','--reporter','json','--reporter-keys','file,scenario,result,rawResult.stderr,rawResult.timeout',*[str(root/f) for f in part]]
 with tmp.open('w') as f,p.with_suffix('.stderr').open('w') as e:S.run(cmd,cwd=new,stdout=f,stderr=e,env={**os.environ,'NODE_OPTIONS':'--max-old-space-size=768'},check=True)
 actual=dict(rows(tmp,new));assert set(actual)=={k for k in before if k[0] in partset};assert not set(actual)&set(after)
 tmp.replace(p);after.update(actual)
 g=sorted(k for k,v in after.items() if v and not before[k]);r=sorted(k for k,v in after.items() if not v and before[k])
 d=dict(executions=len(after),old_pass=sum(before[k] for k in after),new_pass=sum(after.values()),gained=len(g),regressed=len(r),net=len(g)-len(r),gained_ids=g,regressed_ids=r,complete=len(after)==len(before))
 atomic(a.out/'summary.json',d);print({k:v for k,v in d.items() if not k.endswith('_ids')},flush=True)
assert digest(binary)==manifest['binary_sha256']
